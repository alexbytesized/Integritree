# Browser history

Successful receipt and researcher CSV analyses are automatically saved for **30 days
from completion**. Each completed receipt revision is a separate read-only entry.
Failed uploads and unconfirmed receipts are not archived. A successful prediction
can still be saved if its explanation or report is unavailable.

Open **History** from the navigation, upload pages, or result screens. Search by
filename, filter by receipt/CSV, reopen the full results, download the original
file or results ZIP, or permanently delete an entry. Dates use Philippine time.
Starting another analysis or leaving the receipt flow clears temporary state, not
its saved entries. Historical results never rerun prediction or OCR.

## Running alongside the unfinished experiment

Git branches share ignored local files when used in the same working folder.
In particular, an experimental `backend/.env` can still contain
`INTEGRITREE_RESEARCH_THRESHOLD`, which the stable `savepoint/tool-defense` settings
do not accept. Preserve that experimental file. To run this branch using the
stable defaults without reading `.env`, run the following from `backend`:

```powershell
& ./.venv/Scripts/python.exe -c "import uvicorn; from integritree.api.main import create_app; from integritree.settings import Settings; uvicorn.run(create_app(Settings()), host='127.0.0.1', port=8000)"
```

This uses the stable default model/prepared paths, OCR tools and PDF converter.
Process environment variables still take precedence over those defaults; use a
fresh terminal without experimental overrides. Start the frontend normally with
`npm.cmd run dev` from `frontend`, then open `/history`. Existing history entries
are not backfilled from deleted temporary sessions. For the usual `create_app`
factory startup, first use a local `.env` compatible with this stable branch.

## Storage and access

`INTEGRITREE_HISTORY_DIR` defaults to `backend/runtime/history/` and contains a
SQLite index plus per-entry files. The configured directory must stay inside
`backend/runtime/` and must not overlap temporary session folders. It is excluded
from Git at its default location. The existing Python SQLite module is
used; no database server or additional runtime dependency is required. Run a
single backend worker. An OS lock prevents two processes sharing this archive.

The frontend creates a cryptographically random browser token and retains it in
`localStorage` as `integritree-history-browser`. Only its SHA-256 hash is stored
on the server. Every list, detail, chart, download, and delete request is checked
against that owner. Responses use `Cache-Control: no-store`. Tokens are sent in
headers, never URLs. Temporary receipt/research tokens remain separate.

Access survives browser closure and backend restarts on the same browser profile
and website origin, provided the same backend archive remains available. People
sharing that profile share history. Clearing browser data loses access; it does
not immediately delete server files. There is no account, recovery, sharing, or
cross-device synchronization in this version. Back up the whole history directory
while the server is stopped if a local backup is needed. Downloaded copies and
external backups are outside automatic retention.

Expired entries are inaccessible immediately. Cleanup runs on startup and hourly;
file deletion that fails because a download holds the file open is retried. A
download already authorized before deletion may finish. Minimal deletion markers
contain identifiers, owner hashes and timestamps, but no uploaded filename or
result contents, so pending saves cannot recreate deleted entries.

## Saved results and failures

Archives preserve the original bytes, checksums, confirmed receipt inputs,
predictions, CSV record database/evaluation, computed SHAP values, model identity,
threshold, preprocessing state, and configuration provenance. Receipt revisions
also preserve their SVGs. Later active CSV explanations are merged into the
archive without extending retention. Historical CSV explanations can be computed
on demand only if the current trusted model, threshold, preprocessing, training
metadata, SHAP policy and recorded implementation fingerprints match the saved
configuration. Otherwise, existing results remain readable and the explanation
shows an explicit unavailability message.

Reports are generated from saved inputs/results and cached separately from live
sessions. They may be generated after a model change without loading that model.
CSV exports require the configured PDF converter, as before; a report-generation
failure leaves the original file and results available for retry. Saved numbers
and configuration are fixed; future presentation changes can affect regenerated
report layout. ZIP metadata records the original configuration and expiration.

A save stages its files before publishing an index entry. Interrupted staging
folders are removed on startup. Retries are idempotent for the same analysis and
receipt revision. A full disk or copy error leaves successful predictions visible
and shows **Retry saving**. Retry before leaving the active analysis: unsaved
temporary inputs remain subject to the existing session cleanup. Reuploading the
same file as a new analysis creates a new entry.

## API additions

- `POST /api/v1/history/browsers`: issue a browser token.
- `GET /api/v1/history?search=&kind=all|csv|receipt&page=1`: newest-first index,
  20 entries per page; only unexpired entries belonging to the browser.
- `GET /api/v1/history/{id}`: saved result and retention information.
- `GET /api/v1/history/{id}/original` and `/download`: original bytes and report ZIP.
- `DELETE /api/v1/history/{id}`: revoke access and delete saved files.
- `/{id}/research`, `/research/records`, `/research/records/{number}`,
  `/research/records/{number}/explanation` (POST), and
  `/research/records/{number}/waterfall/{model}`: archived CSV interfaces.
- `/{id}/receipt`, `/receipt/image`, and `/receipt/waterfall/{model}`:
  archived receipt interfaces. Editing an archived receipt is not supported.

All endpoints except token creation require `X-History-Token`. Uploads receive the
same header to capture ownership before background analysis starts. Existing API
clients without this header retain temporary-only behavior. Active result responses
include `history.status`, entry ID and expiration when saved. `POST` to the existing
analysis/receipt URL plus `/history` retries saving under its temporary-session
authorization. Missing/invalid browser tokens return 401, another owner's entry
returns 404, and deleted/expired entries return 410 without redirecting to Upload.

## Verification

Backend tests in `backend/tests/test_history.py` cover persistence, original-file
parity, isolation, snapshots after model unavailability, separate receipt revisions,
deletion, expiration, failed saves and retry. Existing researcher/receipt tests
continue to exercise temporary-session compatibility.

For the live synthetic browser tests, run `history_browser_app:create_history_app`
with Uvicorn (`--app-dir backend/tests --factory --port 8001`) using the backend
environment. Run Vite on port 5174 with `INTEGRITREE_API_TARGET=http://127.0.0.1:8001`.
Set `HISTORY_LIVE=1` and `PLAYWRIGHT_BASE_URL=http://127.0.0.1:5174`, then run
`npx.cmd playwright test e2e/history.spec.js`. The fixture uses synthetic models,
OCR and a PDF conversion stub; receipt PDFs use the actual renderer. It does not
load private uploads, research datasets, or time sensitivity experiments.
