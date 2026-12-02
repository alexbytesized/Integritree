"""Persistent browser history with synthetic inputs; never loads research data."""

import io
import json
import time
import zipfile
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from test_receipt_api import (
    Explainer,
    confirmation,
    extraction,
    png,
    wait,
)
from test_receipt_api import (
    session as receipt_session,
)
from test_receipt_api import (
    upload as receipt_upload,
)
from test_research_api import CSV
from test_research_api import (
    bundle as bundle,  # noqa: PLC0414 - pytest fixture re-export
)
from test_research_api import (
    experiment as experiment,  # noqa: PLC0414 - pytest fixture re-export
)
from test_research_api import session as csv_session
from test_research_api import upload as csv_upload

from integritree.api.main import create_app
from integritree.services.history import RETENTION_SECONDS

BASE = "/api/v1/history"


@pytest.fixture
def client(settings, bundle, experiment, monkeypatch):
    monkeypatch.setattr(
        "integritree.services.experiment_paper.convert_pdf",
        lambda *args: b"%PDF-1.4\nsynthetic\n%%EOF",
    )
    with TestClient(create_app(settings)) as client:
        client.app.state.research.bundle = bundle
        client.app.state.research.experiment = experiment
        client.app.state.receipts.experiment = experiment
        client.app.state.receipts.extractor = lambda _: extraction()
        client.app.state.receipts.explanation_factory = Explainer
        yield client


def browser(client):
    response = client.post(BASE + "/browsers")
    assert response.status_code == 201
    return {"X-History-Token": response.json()["token"]}


def listing(client, headers, **params):
    response = client.get(BASE, headers=headers, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_csv_history_original_isolation_and_snapshot(client, monkeypatch):
    owner, stranger = browser(client), browser(client)
    live = csv_session(client) | owner
    source, status = csv_upload(client, live)
    assert status["history"]["status"] == "saved"
    assert "history_owner" not in status
    entry = listing(client, owner)["entries"][0]
    path = f"{BASE}/{entry['id']}"
    assert (
        datetime.fromisoformat(entry["expires_at"]).timestamp()
        - datetime.fromisoformat(entry["completed_at"]).timestamp()
        == RETENTION_SECONDS
    )
    assert listing(client, stranger)["total"] == 0
    assert client.get(BASE).status_code == 401
    for suffix in (
        "",
        "/original",
        "/download",
        "/research",
        "/research/records",
        "/research/records/1",
        "/research/records/1/waterfall/rf",
    ):
        assert client.get(path + suffix, headers=stranger).status_code == 404
    assert client.delete(path, headers=stranger).status_code == 404
    assert (
        client.post(
            path + "/research/records/1/explanation", headers=stranger
        ).status_code
        == 404
    )
    response = client.get(path + "/original", headers=owner)
    assert response.content == CSV.encode()
    assert response.headers["cache-control"] == "no-store"
    assert (
        client.delete(f"/api/v1/research/analyses/{source}", headers=live).status_code
        == 204
    )

    def forbidden():
        raise AssertionError(
            "History browsing/reporting must not load the current model"
        )

    monkeypatch.setattr(client.app.state.research, "get_bundle", forbidden)
    result = client.get(path + "/research/records/1", headers=owner).json()
    assert result["derived"]["hour_of_day"] == 0
    assert result["rf"]["score"] == 0.43
    assert result["threshold"] == 0.43
    response = client.get(path + "/download", headers=owner)
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["model_run_id"] == "synthetic-frozen"
        assert metadata["threshold"] == 0.43
        assert metadata["retention"] == entry["expires_at"]
    response = client.post(path + "/research/records/1/explanation", headers=owner)
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert "original model" in response.json()["error"]
    assert (
        client.get(path + "/research/records/1", headers=owner).json()["rf"]
        == result["rf"]
    )


def test_restarts_preserve_history(settings, bundle, experiment):
    with TestClient(create_app(settings)) as first:
        first.app.state.research.bundle = bundle
        first.app.state.research.experiment = experiment
        owner = browser(first)
        _, status = csv_upload(first, csv_session(first) | owner)
        identifier = status["history"]["id"]
    with TestClient(create_app(settings)) as second:
        assert listing(second, owner)["total"] == 1
        response = second.get(f"{BASE}/{identifier}/original", headers=owner)
        assert response.content == CSV.encode()
        assert (
            second.get(
                f"{BASE}/{identifier}/research/records/1", headers=owner
            ).status_code
            == 200
        )


def test_receipt_versions_survive_edit_clear_and_download(client):
    owner = browser(client)
    live = receipt_session(client) | owner
    source, _ = receipt_upload(client, live)
    assert listing(client, owner)["total"] == 0  # OCR alone is not an analysis.
    path = f"/api/v1/receipts/{source}"
    client.post(path + "/confirm", headers=live, json=confirmation())
    one = wait(client, live, source)
    assert one["history"]["status"] == "saved"
    client.post(path + "/confirm", headers=live, json=confirmation(1, amount="500.00"))
    two = wait(client, live, source)
    assert two["history"]["id"] != one["history"]["id"]
    assert [entry["revision"] for entry in listing(client, owner)["entries"]] == [2, 1]
    assert (
        client.delete("/api/v1/receipts/sessions/current", headers=live).status_code
        == 204
    )
    for status, amount in ((one, "100.00"), (two, "500.00")):
        archived = f"{BASE}/{status['history']['id']}"
        value = client.get(archived + "/receipt", headers=owner).json()
        assert value["result"]["original"]["amount"] == amount
        assert client.get(archived + "/original", headers=owner).content == png()
        assert client.get(archived + "/receipt/image", headers=owner).content == png()
        assert (
            client.get(
                archived + "/receipt/waterfall/rf?layout=modal", headers=owner
            ).status_code
            == 200
        )
        response = client.get(archived + "/download", headers=owner)
        assert response.status_code == 200, response.text
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert any(name.endswith(".pdf") for name in archive.namelist())


def test_deletion_expiry_and_idempotent_retry(client):
    owner = browser(client)
    live = csv_session(client) | owner
    source, status = csv_upload(client, live)
    identifier = status["history"]["id"]
    retry = f"/api/v1/research/analyses/{source}/history"
    assert client.post(retry, headers=live).json()["history"]["id"] == identifier
    assert listing(client, owner)["total"] == 1
    assert client.delete(f"{BASE}/{identifier}", headers=owner).status_code == 204
    assert client.post(retry, headers=live).json()["history"]["status"] == "deleted"
    assert listing(client, owner)["total"] == 0
    assert not (client.app.state.history.root / identifier).exists()
    _, second = csv_upload(client, live)
    expired = second["history"]["id"]
    history = client.app.state.history
    with history.db() as db:
        db.execute(
            "UPDATE entries SET expires=? WHERE id=?", (time.time() - 1, expired)
        )
    assert listing(client, owner)["total"] == 0
    for suffix in ("", "/original", "/download", "/research/records/1"):
        assert client.get(f"{BASE}/{expired}{suffix}", headers=owner).status_code == 410
    history.reap()
    assert not (history.root / expired).exists()


def test_storage_failure_retry_preserves_results_and_input(client, monkeypatch):
    import integritree.services.history as module

    owner = browser(client)
    live = csv_session(client) | owner
    original = module.shutil.copyfile
    monkeypatch.setattr(
        module.shutil,
        "copyfile",
        lambda *args: (_ for _ in ()).throw(OSError("Disk full")),
    )
    source, status = csv_upload(client, live)
    assert status["status"] == "complete"
    assert status["history"]["status"] == "failed"
    assert listing(client, owner)["total"] == 0
    folder = client.app.state.research.jobs[source]["folder"]
    assert (folder / "input.csv").read_bytes() == CSV.encode()
    monkeypatch.setattr(module.shutil, "copyfile", original)
    response = client.post(f"/api/v1/research/analyses/{source}/history", headers=live)
    assert response.json()["history"]["status"] == "saved"
    assert not (folder / "input.csv").exists()
    assert listing(client, owner)["total"] == 1


def test_failed_uploads_not_saved_and_filters(client):
    owner = browser(client)
    live = csv_session(client) | owner
    _, failed = csv_upload(client, live, content="bad,columns\n1,2\n")
    assert failed["status"] == "failed"
    assert listing(client, owner)["total"] == 0
    csv_upload(client, live, name="First.csv")
    csv_upload(client, live, name="second.csv")
    assert listing(client, owner, search="FIRST")["total"] == 1
    assert listing(client, owner, kind="receipt")["total"] == 0
    assert listing(client, owner, page=999)["page"] == 1


def test_prepared_history_uses_original_preprocessing(client, bundle, monkeypatch):
    from test_prepared_uploads import prepared_frame

    owner = browser(client)
    live = csv_session(client) | owner
    original = prepared_frame(bundle).to_csv(index=False)
    source, status = csv_upload(client, live, content=original)
    active = client.get(
        f"/api/v1/research/analyses/{source}/records/1", headers=live
    ).json()
    monkeypatch.setattr(client.app.state.research, "get_bundle", lambda: None)
    path = f"{BASE}/{status['history']['id']}"
    saved = client.get(path + "/research/records/1", headers=owner).json()
    assert saved["derived"] == active["derived"]
    assert saved["rf_smote"] == active["rf_smote"]
    assert client.get(path + "/original", headers=owner).content == original.encode()


def test_pagination_and_report_failure_recovery(client, monkeypatch):
    from integritree.services import research

    owner = browser(client)
    live = csv_session(client) | owner
    for index in range(21):
        _, status = csv_upload(client, live, name=f"batch-{index:02}.csv")
    first, second = listing(client, owner), listing(client, owner, page=2)
    assert first["total"] == 21
    assert len(first["entries"]) == 20 and len(second["entries"]) == 1
    assert first["entries"][0]["filename"] == "batch-20.csv"
    assert second["entries"][0]["filename"] == "batch-00.csv"
    path = f"{BASE}/{status['history']['id']}"
    generate = research.generate_paper

    def broken(*args):
        raise OSError("Synthetic report failure")

    monkeypatch.setattr(research, "generate_paper", broken)
    assert client.get(path + "/download", headers=owner).status_code == 503
    assert client.get(path + "/original", headers=owner).content == CSV.encode()
    monkeypatch.setattr(research, "generate_paper", generate)
    assert client.get(path + "/download", headers=owner).status_code == 200


def test_startup_recovers_staging_without_touching_saved_entries(settings, bundle):
    with TestClient(create_app(settings)) as client:
        client.app.state.research.bundle = bundle
        client.app.state.research.experiment = bundle.config
        owner = browser(client)
        _, status = csv_upload(client, csv_session(client) | owner)
        root = client.app.state.history.root
    staging = root / ("staging_" + "a" * 32)
    orphan = root / ("b" * 32)
    staging.mkdir()
    orphan.mkdir()
    (staging / "partial.csv").write_text("unfinished", encoding="utf-8")
    with TestClient(create_app(settings)) as client:
        assert not staging.exists() and not orphan.exists()
        assert listing(client, owner)["entries"][0]["id"] == status["history"]["id"]


def test_historical_explanations_are_persistent_and_do_not_revive_deleted_entries(
    client,
):
    from history_browser_app import ResearchExplainer

    owner = browser(client)
    live = csv_session(client) | owner
    source, status = csv_upload(client, live)
    service = client.app.state.research
    service.explanation_factory = ResearchExplainer
    path = f"{BASE}/{status['history']['id']}"
    response = client.post(path + "/research/records/1/explanation", headers=owner)
    assert response.json()["status"] == "computed", response.text
    response = client.get(path + "/research/records/1/waterfall/rf", headers=owner)
    assert response.status_code == 200
    assert (
        client.get(path + "/research/records/1", headers=owner).json()["explanation"][
            "status"
        ]
        == "computed"
    )
    # A later active-session explanation must merge without erasing historical row 1.
    service._explain(service.jobs[source], 2)
    assert (
        client.get(path + "/research/records/1", headers=owner).json()["explanation"][
            "status"
        ]
        == "computed"
    )
    assert (
        client.get(path + "/research/records/2", headers=owner).json()["explanation"][
            "status"
        ]
        == "computed"
    )
    client.delete(path, headers=owner)
    service._explain(service.jobs[source], 1)
    assert listing(client, owner)["total"] == 0
    assert not (client.app.state.history.root / status["history"]["id"]).exists()


@pytest.mark.parametrize(
    "directory",
    [
        "runtime",
        "runtime/receipt_sessions",
        "runtime/research_sessions/archive",
        "data/history",
    ],
)
def test_history_directory_cannot_overlap_temporary_storage(settings, directory):
    from pydantic import ValidationError

    from integritree.settings import Settings

    with pytest.raises(ValidationError, match="history_dir"):
        Settings(backend_root=settings.backend_root, history_dir=directory)
