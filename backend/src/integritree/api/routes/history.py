"""All archive access, including original files and charts, is browser-owned."""

import io
import json
import zipfile
from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import Response, StreamingResponse

from integritree.services import receipt_pdf
from integritree.services.history import HistoryError, connect

router = APIRouter(prefix="/api/v1/history", tags=["history"])
Token = Annotated[str | None, Header(alias="X-History-Token")]


def public_job(job):
    return {
        k: v
        for k, v in job.items()
        if k not in ("folder", "explanations", "provenance")
    }


@router.post("/browsers", status_code=201)
def browser(request: Request):
    return {"token": request.app.state.history.token()}


@router.get("")
def listing(
    request: Request,
    token: Token = None,
    page: int = Query(1, ge=1),
    search: str = Query("", max_length=255),
    kind: Literal["all", "csv", "receipt"] = "all",
):
    return request.app.state.history.listing(token, page, search, kind)


@router.get("/{identifier}")
def details(request: Request, identifier: str, token: Token = None):
    with request.app.state.history.lock:
        return public_job(request.app.state.history.get(token, identifier))


@router.delete("/{identifier}", status_code=204)
def delete(request: Request, identifier: str, token: Token = None):
    request.app.state.history.delete(token, identifier)
    return Response(status_code=204)


@router.get("/{identifier}/original")
def original(request: Request, identifier: str, token: Token = None):
    history = request.app.state.history
    with history.lock:
        job = history.get(token, identifier)
        csv = job["history"]["kind"] == "csv"
        # Open before releasing the lock. Deletion revokes new requests and retries
        # removal after an already-authorized stream releases its file handle.
        stream = (job["folder"] / ("input.csv" if csv else "image")).open("rb")

    def chunks():
        try:
            while data := stream.read(1024 * 1024):
                yield data
        finally:
            stream.close()

    return StreamingResponse(
        chunks(),
        media_type="text/csv" if csv else job["media_type"],
        headers={
            "Content-Disposition": "attachment; filename*=UTF-8''"
            + quote(job["filename"], safe="")
        },
    )


@router.get("/{identifier}/receipt")
def receipt(request: Request, identifier: str, token: Token = None):
    with request.app.state.history.lock:
        return public_job(request.app.state.history.get(token, identifier, "receipt"))


@router.get("/{identifier}/receipt/image")
def receipt_image(request: Request, identifier: str, token: Token = None):
    history = request.app.state.history
    with history.lock:
        job = history.get(token, identifier, "receipt")
        return Response(
            (job["folder"] / "image").read_bytes(), media_type=job["media_type"]
        )


@router.get("/{identifier}/receipt/waterfall/{model}")
def receipt_chart(
    request: Request,
    identifier: str,
    model: Literal["rf", "rf_smote"],
    token: Token = None,
    layout: Literal["modal", "standalone"] = "standalone",
):
    history = request.app.state.history
    with history.lock:
        job = history.get(token, identifier, "receipt")
        return Response(
            request.app.state.receipts._contribution_chart(
                job, model, job["revision"], layout=layout
            ).read_bytes(),
            media_type="image/svg+xml",
        )


@router.get("/{identifier}/research")
def research(request: Request, identifier: str, token: Token = None):
    with request.app.state.history.lock:
        return public_job(request.app.state.history.get(token, identifier, "csv"))


@router.get("/{identifier}/research/records")
def records(
    request: Request,
    identifier: str,
    token: Token = None,
    page: int = Query(1, ge=1),
    search: str = Query("", max_length=200),
    model: Literal["both", "rf", "rf_smote"] = "both",
    outcome: Literal["all", "tp", "fp", "tn", "fn"] = "all",
    search_field: Literal["transaction_id", "row_number"] = "transaction_id",
):
    history = request.app.state.history
    with history.lock:
        job = history.get(token, identifier, "csv")
        return request.app.state.research.records_for(
            job, page, search, model, outcome, search_field
        )


@router.get("/{identifier}/research/records/{number}")
def record(request: Request, identifier: str, number: int, token: Token = None):
    history = request.app.state.history
    with history.lock:
        return request.app.state.research.record_for(
            history.get(token, identifier, "csv"), number
        )


@router.post("/{identifier}/research/records/{number}/explanation")
def explain(request: Request, identifier: str, number: int, token: Token = None):
    history, service = request.app.state.history, request.app.state.research
    with history.lock:
        job = history.get(token, identifier, "csv")
        current = service.record_for(job, number)["explanation"]
        if current["status"] == "computed":
            return current
        try:
            bundle = service.get_bundle()
            matches = (
                bundle.metadata["run_id"] == job["model_run_id"]
                and bundle.config.scoring.threshold == job["threshold"]
                and service.provenance(bundle) == job["provenance"]
            )
        except Exception:  # noqa: BLE001 - unavailable model must not prevent archive access.
            matches = False
        if matches:
            service._explain(job, number)
            current = service.record_for(job, number)["explanation"]
        else:
            current = {
                "status": "failed",
                "error": "The original model and explanation configuration are unavailable. Saved predictions remain unchanged.",
            }
        if current["status"] != "computed":
            with connect(job["folder"] / "records.sqlite") as db:
                db.execute(
                    "UPDATE records SET explanation=? WHERE row_number=?",
                    (json.dumps(current), number),
                )
        (job["folder"] / "results.zip").unlink(missing_ok=True)
        return current


@router.get("/{identifier}/research/records/{number}/waterfall/{model}")
def research_chart(
    request: Request,
    identifier: str,
    number: int,
    model: Literal["rf", "rf_smote"],
    token: Token = None,
    presentation: Literal["original", "row_number"] = "original",
    layout: Literal["modal", "standalone"] = "standalone",
):
    history, service = request.app.state.history, request.app.state.research
    with history.lock:
        job = history.get(token, identifier, "csv")
        explanation = service.record_for(job, number)["explanation"]
        if explanation["status"] != "computed":
            raise HistoryError("The saved explanation is unavailable.", 409)
        path = service.display_waterfall(
            job,
            number,
            model,
            explanation["models"][model],
            presentation=presentation,
            layout=layout,
        )
        return Response(path.read_bytes(), media_type="image/svg+xml")


@router.get("/{identifier}/download")
def download(request: Request, identifier: str, token: Token = None):
    history = request.app.state.history
    with history.lock:
        job = history.get(token, identifier)
        output = job["folder"] / "results.zip"
        if not output.exists():
            if job["history"]["kind"] == "csv":
                request.app.state.research._export(job)
                if job["export"]["status"] != "complete":
                    raise HistoryError(job["export"]["error"], 503)
            else:
                try:
                    pdf = receipt_pdf.generate_pdf(job["result"])
                    data = io.BytesIO()
                    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr(
                            receipt_pdf.pdf_filename(datetime.now(UTC)), pdf
                        )
                        archive.writestr(
                            "metadata.json",
                            json.dumps(
                                {
                                    **public_job(job),
                                    "provenance": job.get("provenance"),
                                },
                                indent=2,
                            ),
                        )
                    partial = job["folder"] / "results.partial.zip"
                    partial.write_bytes(data.getvalue())
                    partial.replace(output)
                except Exception:  # noqa: BLE001 - sanitize PDF/dependency errors at the HTTP boundary.
                    raise HistoryError(
                        "The saved report could not be generated. Please retry.", 503
                    ) from None
        history.get(token, identifier)  # Expiration can occur while rendering.
        # Stream the large CSV export through the same bounded-download helper.
        stream = output.open("rb")

    def chunks():
        try:
            while data := stream.read(1024 * 1024):
                yield data
        finally:
            stream.close()

    return StreamingResponse(
        chunks(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="integritree_results.zip"'
        },
    )
