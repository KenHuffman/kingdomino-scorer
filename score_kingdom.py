import argparse
from pathlib import Path

import cv2

from detect_squares import SquareDetector
from score_squares import SquareScorer, ScoreResult
from rectify_kingdom import read_image, KingdomRectifier


def score_kingdom(source: Path, grid_size: int,
                  harmony_scoring: bool = False,
                  middle_scoring: bool = False) -> ScoreResult | None:
    """Rectify, detect, and score one Kingdomino image."""
    source = Path(source)
    try:
        if type(grid_size) is not int or grid_size < 2:
            raise ValueError("Grid size must be an integer of at least 2")
        if not source.is_file():
            raise ValueError(f"Input image does not exist: {source}")

        image = read_image(source)
        rectifier = KingdomRectifier(grid_size, image)
        rectifier.detect_kingdom(source)

        pixels_per_square = 240
        rectified = rectifier.rectify(pixels_per_square)

        detector = SquareDetector(grid_size, rectified)
        squares = detector.analyze_image(source.name)

        scorer = SquareScorer(grid_size, harmony_scoring, middle_scoring)
        return scorer.score_board(source.name, squares)

    except (ValueError, OSError, cv2.error) as exc:
        print(f"FAILED scoring {source.name}: {exc}")
        return None

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="An image file")
    parser.add_argument("--grid-size", type=int, default=5,
                        help="Number of squares along each side (default: 5)")
    parser.add_argument("--harmony-scoring", action="store_true",
                        help="Add 5 points for a gap-free full 5x5 or 7x7 kingdom")
    parser.add_argument("--middle-scoring", action="store_true",
                        help="Add 10 points when the castle is at the grid center")
    args = parser.parse_args()

    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")

    result = score_kingdom(args.input, args.grid_size, args.harmony_scoring, args.middle_scoring)
    return 0 if result is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
