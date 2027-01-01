"""Flask web interface for scoring a photographed Kingdomino board."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from flask import Flask, render_template_string, request
from werkzeug.utils import secure_filename

from bfmatcher_detector import BFMatcherSquareDetector
from rectify_kingdom import KingdomRectifier, IMAGE_SUFFIXES
from score_squares import SquareScorer
from detect_squares import PROJECT_DIR


app = Flask(__name__)

HTML_DIR = PROJECT_DIR / "assets" / "html"
INPUT_TEMPLATE = (HTML_DIR / "input.html").read_text(encoding="utf-8")
RESULT_TEMPLATE = (HTML_DIR / "result.html").read_text(encoding="utf-8")


def _parse_grid_size() -> int | None:
    value = request.form.get("grid_size")
    if value not in ("5", "7"):
        return None
    return int(value)


def _analyze_and_score(image_name: str, image: np.ndarray, grid_size: int,
                       harmony_scoring: bool,
                       middle_scoring: bool,
                       progress_callback: Callable[[str], None] | None = None):
    def report_progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    rectifier = KingdomRectifier(grid_size, image)
    report_progress("Locating the kingdom...")
    rectifier.detect_kingdom(Path(image_name))
    report_progress("Correcting perspective...")
    rectified = rectifier.rectify()

    detector = BFMatcherSquareDetector(grid_size, rectified)
    squares = detector.analyze_image(image_name, report_progress)

    report_progress("Scoring territories...")
    scorer = SquareScorer(harmony_scoring, middle_scoring)
    score = scorer.score_board(image_name, grid_size, squares)
    return squares, score


def _decode_uploaded_image(uploaded) -> np.ndarray:
    uploaded.stream.seek(0)
    data = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image")
    return image


@app.get("/")
def input_page():
    return render_template_string(INPUT_TEMPLATE)


@app.post("/")
def score_upload():
    grid_size = _parse_grid_size()
    if grid_size is None:
        return render_template_string(
            INPUT_TEMPLATE,
            error="Grid size must be 5 or 7.",
        ), 400

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return render_template_string(
            INPUT_TEMPLATE,
            error="Please select an image file.",
        ), 400

    filename = secure_filename(uploaded.filename)
    if not filename:
        return render_template_string(
            INPUT_TEMPLATE,
            error="Please provide a valid image filename.",
        ), 400

    suffix = Path(filename).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        return render_template_string(
            INPUT_TEMPLATE,
            error="Please upload a JPG, PNG, BMP, TIFF, or TIF image.",
        ), 400

    harmony_scoring = request.form.get("harmony_scoring") == "1"
    middle_scoring = request.form.get("middle_scoring") == "1"

    try:
        image = _decode_uploaded_image(uploaded)
        squares, score = _analyze_and_score(
            filename,
            image,
            grid_size,
            harmony_scoring,
            middle_scoring,
        )
    except (ValueError, OSError, cv2.error) as exc:
        return render_template_string(
            INPUT_TEMPLATE,
            error=f"Could not analyze the board: {exc}",
        ), 422

    squares_by_position = {
        (square.position.row, square.position.column): square
        for square in squares
    }
    return render_template_string(
        RESULT_TEMPLATE,
        image_name=filename,
        grid_size=grid_size,
        squares_by_position=squares_by_position,
        score=score,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on")
    parser.add_argument("--debug", action="store_true", help="Run in Flask debug mode")
    args = parser.parse_args()

    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
