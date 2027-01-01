"""ASGI web interface for scoring a photographed Kingdomino board."""

from __future__ import annotations

import argparse
import asyncio
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from werkzeug.utils import secure_filename

from detect_squares import PROJECT_DIR
from rectify_kingdom import IMAGE_SUFFIXES
from web_score_kingdom import _analyze_and_score


logger = logging.getLogger(__name__)
HTML_DIR = PROJECT_DIR / "assets" / "html"
templates = Environment(
    loader=FileSystemLoader(HTML_DIR),
    autoescape=select_autoescape(("html", "xml")),
)


@dataclass
class AnalysisJob:
    status: str
    message: str
    image_name: str
    grid_size: int
    squares: list[Any] | None = None
    score: Any = None


jobs: dict[str, AnalysisJob] = {}


def _render_template(name: str, **context: Any) -> HTMLResponse:
    return HTMLResponse(templates.get_template(name).render(**context))


def _input_page(
    error: str | None = None, status_code: int = 200
) -> HTMLResponse:
    response = _render_template("input.html", error=error)
    response.status_code = status_code
    return response


async def input_page(_request: Request) -> Response:
    return _input_page()


async def score_upload(request: Request) -> Response:
    async with request.form() as form:
        grid_value = form.get("grid_size")
        if grid_value not in ("5", "7"):
            return _input_page("Grid size must be 5 or 7.", status_code=400)

        uploaded = form.get("image")
        if not isinstance(uploaded, UploadFile) or not uploaded.filename:
            return _input_page("Please select an image file.", status_code=400)

        filename = secure_filename(uploaded.filename)
        if not filename:
            return _input_page(
                "Please provide a valid image filename.", status_code=400
            )

        if Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
            return _input_page(
                "Please upload a JPG, PNG, BMP, TIFF, or TIF image.",
                status_code=400,
            )

        image_data = await uploaded.read()
        try:
            image = await run_in_threadpool(_decode_image, image_data)
        except (ValueError, cv2.error) as exc:
            return _input_page(
                f"Could not analyze the board: {exc}", status_code=422
            )

        job_id = uuid.uuid4().hex
        job = AnalysisJob(
            status="queued",
            message="Upload received. Analysis is queued.",
            image_name=filename,
            grid_size=int(grid_value),
        )
        jobs[job_id] = job
        task = asyncio.create_task(
            _run_analysis(
                job,
                filename,
                image,
                int(grid_value),
                form.get("harmony_scoring") == "1",
                form.get("middle_scoring") == "1",
            )
        )
        task.add_done_callback(
            lambda completed: _record_unexpected_failure(completed, job)
        )
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)


def _decode_image(image_data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image")
    return image


async def _run_analysis(
    job: AnalysisJob,
    image_name: str,
    image: np.ndarray,
    grid_size: int,
    harmony_scoring: bool,
    middle_scoring: bool,
) -> None:
    job.status = "running"
    job.message = "Analyzing the board. This can take several seconds."
    loop = asyncio.get_running_loop()

    def report_progress(message: str) -> None:
        loop.call_soon_threadsafe(_update_job_message, job, message)

    try:
        job.squares, job.score = await run_in_threadpool(
            _analyze_and_score,
            image_name,
            image,
            grid_size,
            harmony_scoring,
            middle_scoring,
            progress_callback=report_progress,
        )
    except (ValueError, OSError, cv2.error) as exc:
        job.status = "error"
        job.message = f"Could not analyze the board: {exc}"
        return

    job.status = "complete"
    job.message = "Analysis complete."


def _update_job_message(job: AnalysisJob, message: str) -> None:
    if job.status == "running":
        job.message = message


def _get_job(request: Request) -> tuple[str, AnalysisJob] | None:
    job_id = request.path_params["job_id"]
    job = jobs.get(job_id)
    if job is None:
        return None
    return job_id, job


async def job_page(request: Request) -> Response:
    found = _get_job(request)
    if found is None:
        return Response("Analysis job not found.", status_code=404)
    job_id, _ = found
    return _render_template(
        "status.html",
        status_url=f"/jobs/{job_id}/status",
        result_url=f"/jobs/{job_id}/result",
    )


async def job_status(request: Request) -> Response:
    found = _get_job(request)
    if found is None:
        return JSONResponse({"error": "Analysis job not found."}, status_code=404)

    _, job = found
    return JSONResponse({"status": job.status, "message": job.message})


async def job_result(request: Request) -> Response:
    found = _get_job(request)
    if found is None:
        return Response("Analysis job not found.", status_code=404)

    job_id, job = found
    if job.status != "complete":
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)

    squares_by_position = {
        (square.position.row, square.position.column): square
        for square in job.squares or []
    }
    return _render_template(
        "result.html",
        image_name=job.image_name,
        grid_size=job.grid_size,
        squares_by_position=squares_by_position,
        score=job.score,
    )


def _record_unexpected_failure(task: asyncio.Task[None], job: AnalysisJob) -> None:
    if task.cancelled():
        job.status = "error"
        job.message = "Analysis was interrupted. Please try again."
        return

    exception = task.exception()
    if exception is not None:
        logger.error(
            "Unexpected error while analyzing %s",
            job.image_name,
            exc_info=(type(exception), exception, exception.__traceback__),
        )
        job.status = "error"
        job.message = "Analysis failed unexpectedly. Please try again."


routes = [
    Route("/", input_page, methods=["GET"]),
    Route("/", score_upload, methods=["POST"]),
    Route("/jobs/{job_id}", job_page, methods=["GET"]),
    Route("/jobs/{job_id}/status", job_status, methods=["GET"]),
    Route("/jobs/{job_id}/result", job_result, methods=["GET"]),
]
app = Starlette(routes=routes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
