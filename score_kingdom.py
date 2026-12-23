import argparse
from pathlib import Path
from time import perf_counter

from colordist_detector import ColorDistSquareDetector
from score_squares import SquareScorer, ScoreResult
from rectify_kingdom import read_image, KingdomRectifier


def score_kingdom(source: Path, grid_size: int, harmony_scoring: bool = False, middle_scoring: bool = False) -> ScoreResult | None:
    timings: dict[str, float] = {}
    started = perf_counter()
    stage_started = started

    image = read_image(source)
    timings["read image"] = perf_counter() - stage_started
    stage_started = perf_counter()

    try:
        rectifier = KingdomRectifier(grid_size, image)
        rectifier.detect_kingdom(source)
        timings["detect kingdom"] = perf_counter() - stage_started
        stage_started = perf_counter()

        rectified = rectifier.rectify()
        timings["rectify"] = perf_counter() - stage_started
        stage_started = perf_counter()

        detector = ColorDistSquareDetector(grid_size, rectified)
        squares = detector.analyze_image(source.name)
        timings["detect squares"] = perf_counter() - stage_started
        stage_started = perf_counter()

        scorer = SquareScorer(harmony_scoring, middle_scoring)
        result = scorer.score_board(source.name, grid_size, squares)
        timings["score kingdom"] = perf_counter() - stage_started

    except ValueError as exc:
        print(f"FAILED scoring {source.name}: {exc}")
        result = None

    timings["total"] = perf_counter() - started
    print(
        f"TIMING {source.name}: "
        + ", ".join(f"{stage}={elapsed:.3f}s" for stage, elapsed in timings.items())
    )
    return result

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
