"""Detect terrain, crowns, and Castle in rectified boards.

This is an initial classical-vision prototype. Terrain is estimated from HSV
colors and texture contrast. It also labels vacant grid positions as Empty.
Crowns are found by rotated, alpha-masked template matching. The unique starting
square is matched against examples.
"""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from rectify_kingdom import IMAGE_SUFFIXES, read_image


PROJECT_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PROJECT_DIR / "assets" / "templates"


class TerrainType(str, Enum):
    """Names of terrains that can appear in detection and scoring results."""

    WATER = "Water"
    FIELD = "Field"
    MEADOW = "Meadow"
    FOREST = "Forest"
    SWAMP = "Swamp"
    MOUNTAIN = "Mountain"
    EMPTY = "Empty"
    CASTLE = "Castle"
    UNKNOWN = "Unknown"

    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)

@dataclass(frozen=True, order=True)
class Position:
    row: int
    column: int

@dataclass
class SquareResult:
    position: Position
    terrain: TerrainType
    crowns: int
    is_start: bool = False
    is_empty: bool = False

@dataclass
class TerrainFeatures:
    palette_shares: np.ndarray
    green_brightness: float | None
    green_saturation: float | None
    gray_stddev: float
    edge_density: float
    edge_orientation_concentration: float
    dark_brown_fraction: float
    median_saturation: float
    median_value: float


def iter_input_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input does not exist: {path}")
    # Default directory also contains the earlier *_outline.jpg diagnostics.
    # Only rectify outputs are treated as boards when a directory is supplied.
    images = [p for p in path.iterdir()
              if p.suffix.lower() in IMAGE_SUFFIXES and p.stem.endswith("_rectified")]
    return sorted(images)


def write_board(output_dir: Path, board: dict) -> None:
    """Write all detections from this run as a versioned JSON document."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / (board.get("image", "(unnamed board)") + "_detection.json")
    with path.open("w", encoding="utf-8") as output_file:
            json.dump(board, output_file, indent=2)
            output_file.write("\n")

class SquareDetector(ABC):
    """Interface for detecting Kingdomino squares in rectified board images."""

    @abstractmethod
    def analyze_image(self, name: str) -> list[SquareResult]:
        """Detect the terrain, crowns, and castle in a board image."""


def detect_from_file(path: Path, grid_size: int) -> list[SquareResult]:
    image = read_image(path)
    from colordist_detector import ColorDistSquareDetector

    detector = ColorDistSquareDetector(grid_size, image)

    return detector.analyze_image(path.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("outputs/rectified"),
                        help="A rectified image or a directory of *_rectified images")
    parser.add_argument("--grid-size", type=int, default=5,
                        help="Number of squares on each side (default: 5)")
    parser.add_argument("--output", type=Path, default=Path("outputs/detected"),
                        help="Directory for detection results (default: outputs)")
    args = parser.parse_args()
    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    try:
        images = iter_input_images(args.input)
        if not images:
            raise ValueError(f"No rectified images found in: {args.input}")
        fail_count = 0
        for path in images:
            try:
                results = detect_from_file(path, args.grid_size)

                # TODO: make this a DetectedBoard dataclass instead of a dict.
                board = {
                    "image": path.name,
                    "grid_size": args.grid_size,
                    "start_detected": any(result.is_start for result in results),
                    "squares": [
                        {
                            "position": {
                                "row": result.position.row,
                                "column": result.position.column,
                            },
                            "terrain": result.terrain,
                            "crowns": result.crowns,
                            "is_start": result.is_start,
                            "is_empty": result.is_empty,
                        }
                        for result in results
                    ],
                }
                write_board(args.output, board)
                print(f"Wrote detection for board {path.name} to {args.output}")
            except (ValueError, cv2.error) as exc:
                print(f"FAILED {path.name}: {exc}")
                fail_count += 1

        if fail_count > 0:
            print(f"Failed to detect squares in {fail_count} out of {len(images)} image(s)")
        else:
            print(f"All images processed successfully in {args.output}")

        return 1 if fail_count > 0 else 0
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
