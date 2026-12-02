"""Browser-owned, thirty-day archives, independent of temporary analysis sessions."""

import hashlib
import json
import logging
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime

from integritree.ml.staged_selection import run_lock

LOG = logging.getLogger(__name__)
RETENTION_SECONDS = 30 * 24 * 60 * 60


class HistoryError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@contextmanager
def connect(path):
    db = sqlite3.connect(path, timeout=30)
    try:
        with db:
            yield db
    finally:
        db.close()


class HistoryService:
    def __init__(self, settings):
        self.root = settings.history_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.process_lock = run_lock(self.root)
        self.process_lock.__enter__()
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS owners (hash TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS entries (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL,
                    filename TEXT NOT NULL, completed REAL NOT NULL,
                    expires REAL NOT NULL, revision INTEGER NOT NULL,
                    state TEXT NOT NULL, snapshot TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS history_owner ON entries(owner, completed);
                PRAGMA user_version=1;
            """)
        # A published archive always has a committed index row. Staging directories
        # and orphaned published folders can only be left by an interrupted save.
        with self.db() as db:
            retained = {
                r[0] for r in db.execute("SELECT id FROM entries WHERE state='ready'")
            }
        for path in self.root.iterdir():
            if path.is_dir() and (
                path.name.startswith("staging_")
                or (len(path.name) == 32 and path.name not in retained)
            ):
                self.remove_folder(path)
        self.reap()
        self.stop = threading.Event()
        self.cleaner = threading.Thread(
            target=self._cleanup, daemon=True, name="history-cleanup"
        )
        self.cleaner.start()

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "index.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def close(self):
        self.stop.set()
        self.cleaner.join()
        self.process_lock.__exit__(None, None, None)

    def _cleanup(self):
        while not self.stop.wait(3600):
            try:
                self.reap()
            except (OSError, sqlite3.Error):
                LOG.exception("History cleanup could not finish; it will retry")

    def remove_folder(self, path):
        if path.is_symlink() or path.resolve().parent != self.root.resolve():
            raise ValueError("Refusing cleanup outside history storage")
        if path.exists():
            shutil.rmtree(path)

    def token(self):
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute("INSERT INTO owners VALUES (?)", (self.digest(token),))
        return token

    @staticmethod
    def digest(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def owner(self, token):
        if not isinstance(token, str) or not 32 <= len(token) <= 128:
            raise HistoryError("History access is unavailable in this browser.", 401)
        owner = self.digest(token)
        with self.db() as db:
            if (
                db.execute("SELECT 1 FROM owners WHERE hash=?", (owner,)).fetchone()
                is None
            ):
                raise HistoryError(
                    "History access is unavailable in this browser.", 401
                )
        return owner

    def reap(self, now=None):
        now = time.time() if now is None else now
        with self.lock, self.db() as db:
            db.execute(
                "UPDATE entries SET state='deleted', snapshot='{}', filename='' "
                "WHERE expires<=?",
                (now,),
            )
            rows = db.execute("SELECT id FROM entries WHERE state='deleted'").fetchall()
        for row in rows:
            try:
                with self.lock:
                    self.remove_folder(self.root / row["id"])
            except OSError:
                LOG.warning("History file cleanup will retry for %s", row["id"])

    @staticmethod
    def public(row):
        snapshot = json.loads(row["snapshot"])
        return {
            "id": row["id"],
            "kind": row["kind"],
            "filename": row["filename"],
            "source_id": snapshot.get("id"),
            "revision": row["revision"],
            "completed_at": datetime.fromtimestamp(row["completed"], UTC).isoformat(),
            "expires_at": datetime.fromtimestamp(row["expires"], UTC).isoformat(),
        }

    def listing(self, token, page=1, search="", kind="all"):
        owner = self.owner(token)
        where = "owner=? AND state='ready' AND expires>? AND instr(lower(filename), lower(?))>0"
        args = [owner, time.time(), search]
        if kind != "all":
            where += " AND kind=?"
            args.append(kind)
        with self.db() as db:
            total = db.execute(
                "SELECT count(*) FROM entries WHERE " + where, args
            ).fetchone()[0]
            page = min(page, max(1, (total + 19) // 20))
            rows = db.execute(
                "SELECT * FROM entries WHERE "
                + where
                + " ORDER BY completed DESC, id LIMIT 20 OFFSET ?",
                args + [(page - 1) * 20],
            ).fetchall()
        return {
            "entries": [self.public(row) for row in rows],
            "total": total,
            "page": page,
            "page_size": 20,
        }

    def get(self, token, identifier, kind=None):
        owner = self.owner(token)
        with self.db() as db:
            row = db.execute(
                "SELECT * FROM entries WHERE id=? AND owner=?", (identifier, owner)
            ).fetchone()
        if row is None or (kind and row["kind"] != kind):
            raise HistoryError("History entry not found.", 404)
        if row["state"] != "ready" or row["expires"] <= time.time():
            raise HistoryError("This history entry was deleted or has expired.", 410)
        job = json.loads(row["snapshot"])
        job.update(
            folder=self.root / row["id"],
            explanations={},
            history={"status": "saved", **self.public(row)},
        )
        required = (
            ("input.csv", "records.sqlite") if row["kind"] == "csv" else ("image",)
        )
        if not job["folder"].is_dir() or any(
            not (job["folder"] / name).is_file() for name in required
        ):
            raise HistoryError("The saved files are unavailable.", 410)
        job["export"] = {
            "status": "complete"
            if (job["folder"] / "results.zip").exists()
            else "not_requested"
        }
        return job

    def delete(self, token, identifier):
        with self.lock:
            self.get(token, identifier)
            with self.db() as db:
                db.execute(
                    "UPDATE entries SET state='deleted', snapshot='{}', filename='' WHERE id=?",
                    (identifier,),
                )
            try:
                self.remove_folder(self.root / identifier)
            except OSError:
                # Access is already revoked. Hourly cleanup retries locked files.
                LOG.warning("History file cleanup pending for %s", identifier)

    def archive(self, job, kind):
        """Idempotent save. A tombstone prevents retries from reviving deleted data."""
        if not job.get("history_owner"):
            return
        revision = job.get("revision", 0)
        identifier = uuid.uuid5(
            uuid.NAMESPACE_URL, f"{job['history_owner']}:{kind}:{job['id']}:{revision}"
        ).hex
        with self.lock:
            try:
                with self.db() as db:
                    existing = db.execute(
                        "SELECT * FROM entries WHERE id=?", (identifier,)
                    ).fetchone()
                if existing:
                    if (
                        existing["state"] != "ready"
                        or existing["expires"] <= time.time()
                    ):
                        job["history"] = {"status": "deleted"}
                    else:
                        job["history"] = {"status": "saved", **self.public(existing)}
                        self.sync(job, kind)
                    return
                completed = datetime.fromisoformat(job["completed_at"]).timestamp()
                if completed + RETENTION_SECONDS <= time.time():
                    job["history"] = {"status": "expired"}
                    return
                snapshot = {
                    k: job[k]
                    for k in (
                        "id",
                        "filename",
                        "created_at",
                        "completed_at",
                        "revision",
                        "result",
                        "workflow",
                        "media_type",
                        "rows_processed",
                        "threshold",
                        "model_run_id",
                        "evaluation",
                        "input_format",
                        "source_columns",
                        "upload_sha256",
                        "image_sha256",
                        "provenance",
                    )
                    if k in job
                }
                snapshot.update(status="complete", busy=False)
                stage = self.root / ("staging_" + identifier)
                self.remove_folder(stage)
                stage.mkdir()
                original = "input.csv" if kind == "csv" else "image"
                shutil.copyfile(job["folder"] / original, stage / original)
                if kind == "receipt":
                    revision_folder = stage / f"revision_{revision}"
                    revision_folder.mkdir()
                    for chart in (job["folder"] / f"revision_{revision}").glob("*.svg"):
                        shutil.copyfile(chart, revision_folder / chart.name)
                if kind == "csv":
                    with (
                        connect(job["folder"] / "records.sqlite") as source,
                        connect(stage / "records.sqlite") as target,
                    ):
                        source.backup(target)
                encoded = json.dumps(snapshot, allow_nan=False)
                stage.rename(self.root / identifier)
                with self.db() as db:
                    db.execute(
                        "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            identifier,
                            job["history_owner"],
                            kind,
                            job["filename"],
                            completed,
                            completed + RETENTION_SECONDS,
                            revision,
                            "ready",
                            encoded,
                        ),
                    )
                    row = db.execute(
                        "SELECT * FROM entries WHERE id=?", (identifier,)
                    ).fetchone()
                job["history"] = {"status": "saved", **self.public(row)}
            except Exception:
                LOG.exception("History save failed for analysis %s", job["id"])
                job["history"] = {
                    "status": "failed",
                    "error": "Results could not be saved to History. Retry before leaving this analysis.",
                }
                # An index commit is the publication point; never retain an orphan
                # folder that would prevent the next retry from publishing.
                with self.db() as db:
                    published = db.execute(
                        "SELECT 1 FROM entries WHERE id=?", (identifier,)
                    ).fetchone()
                if not published:
                    for path in (
                        self.root / ("staging_" + identifier),
                        self.root / identifier,
                    ):
                        try:
                            self.remove_folder(path)
                        except OSError:
                            pass

    def sync(self, job, kind):
        """Persist later explanations without resetting expiry or restoring tombstones."""
        info = job.get("history", {})
        if info.get("status") != "saved":
            return
        with self.lock, self.db() as db:
            row = db.execute(
                "SELECT * FROM entries WHERE id=? AND state='ready' AND expires>?",
                (info["id"], time.time()),
            ).fetchone()
            if not row:
                return
            folder = self.root / row["id"]
            if kind == "csv":
                with (
                    connect(job["folder"] / "records.sqlite") as source,
                    connect(folder / "records.sqlite") as target,
                ):
                    for number, explanation in source.execute(
                        "SELECT row_number, explanation FROM records WHERE explanation IS NOT NULL"
                    ):
                        target.execute(
                            "UPDATE records SET explanation=? WHERE row_number=?",
                            (explanation, number),
                        )
            else:
                snapshot = json.loads(row["snapshot"])
                snapshot["result"] = job["result"]
                db.execute(
                    "UPDATE entries SET snapshot=? WHERE id=?",
                    (json.dumps(snapshot, allow_nan=False), row["id"]),
                )
            (folder / "results.zip").unlink(missing_ok=True)

    def save(self, job, kind):
        """Saving must never change a successful prediction into an analysis failure."""
        try:
            self.archive(job, kind)
        except Exception:
            LOG.exception("History storage unavailable")
            job["history"] = {
                "status": "failed",
                "error": "History storage is unavailable. Retry before leaving this analysis.",
            }
