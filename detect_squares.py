"""Detect terrain, crowns, and starting squares in rectified boards.

This is an initial classical-vision prototype. Terrain is estimated from HSV
colors and texture contrast. It also labels vacant grid positions as Empty.
Crowns are found by rotated template matching with extra edge-region examples
from the sample boards. The unique starting square is matched against examples.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rectify_kingdom import IMAGE_SUFFIXES, read_image


PROJECT_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PROJECT_DIR / "assets" / "templates"
TERRAIN_NAMES = ("Water", "Field", "Meadow", "Forest", "Swamp", "Mountain", "Empty")
START_MATCH_THRESHOLD = 0.12
CROWN_MATCH_THRESHOLD = 0.14
PARTIAL_CROWN_MATCH_THRESHOLD = 0.32
PARTIAL_CROWN_MIN_MATCH_THRESHOLD = 0.14
PARTIAL_CROWN_OUTLINE_RADIUS = 15
PARTIAL_CROWN_MIN_OUTLINE_PIXELS = 15
PARTIAL_CROWN_EDGE_MARGIN = 0.05
PARTIAL_CROWN_CONSENSUS_DISTANCE = 25.0
CROWN_GRID_LINE_TOLERANCE = 10.0


@dataclass(frozen=True, order=True)
class Position:
    row: int
    column: int

@dataclass
class SquareResult:
    position: Position
    terrain: str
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

class SquareDetector:
    def __init__(self, grid_size: int, image: np.ndarray):
        self.grid_size = grid_size
        self.image = image

    def analyze_image(self, name: str) -> list[SquareResult]:
        if self.image.shape[0] != self.image.shape[1]:
            raise ValueError(f"Expected a square rectified image; got {self.image.shape[1]}x{self.image.shape[0]} pixels")
        if self.image.shape[0] < self.grid_size * 40:
            raise ValueError(f"Image is too small for a {self.grid_size}x{self.grid_size} grid")

        features = [self._terrain_features(self._cell_crop(row, column))
                    for row in range(self.grid_size) for column in range(self.grid_size)]
        green_threshold = self._green_split_threshold(features)
        start_index, start_score = self._find_start_square()
        crowns = self._find_crowns()
        results: list[SquareResult] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                index = row * self.grid_size + column
                is_empty = False
                if index == start_index:
                    terrain, evidence, count = "Starting square", start_score, 0
                else:
                    terrain, evidence = self._classify_terrain(features[index], green_threshold)
                    is_empty = terrain == "Unknown"
                    if is_empty:
                        terrain, evidence, count = "Empty", features[index].edge_density, 0
                    else:
                        count = crowns[row][column]

                print(f"Square({row+1}, {column+1}) has terrain {terrain} with evidence {evidence}")

                results.append(SquareResult(Position(row + 1, column + 1),
                                            terrain, count, index == start_index,
                                            is_empty))
        return results

    def _cell_bounds(self, row: int, column: int, size: int) -> tuple[int, int, int, int]:
        x0 = round(column * size / self.grid_size)
        x1 = round((column + 1) * size / self.grid_size)
        y0 = round(row * size / self.grid_size)
        y1 = round((row + 1) * size / self.grid_size)
        return x0, y0, x1, y1

    def _cell_crop(self, row: int, column: int, inset_fraction: float = 0.08) -> np.ndarray:
        size = self.image.shape[0]
        x0, y0, x1, y1 = self._cell_bounds(row, column, size)
        inset_x = round((x1 - x0) * inset_fraction)
        inset_y = round((y1 - y0) * inset_fraction)
        return self.image[y0 + inset_y:y1 - inset_y, x0 + inset_x:x1 - inset_x]

    def _terrain_features(self, cell: np.ndarray) -> TerrainFeatures:
        """Measure palette, contrast, and edge texture in one square."""
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        hue, saturation, value = [hsv[:, :, i] for i in range(3)]

        water = (hue >= 88) & (hue <= 132) & (saturation >= 48)
        field = (hue >= 16) & (hue <= 34) & (saturation >= 112) & (value >= 145)
        green = (hue >= 25) & (hue <= 90) & (saturation >= 35)
        swamp = (hue <= 30) & (saturation < 145) & (value >= 110)
        mountain = (hue <= 30) & (saturation >= 30) & (value < 120)
        shares = np.array([float(mask.mean()) for mask in (water, field, green, swamp, mountain)])
        green_brightness = float(np.median(value[green])) if np.any(green) else None
        green_saturation = float(np.median(saturation[green])) if np.any(green) else None
        brown_color = (hue <= 32) & (saturation >= 20)
        dark_brown_fraction = (float(np.mean(value[brown_color] < 90))
                            if np.any(brown_color) else 0.0)
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        strong_edges = magnitude > 60
        if np.any(strong_edges):
            angles = np.degrees(np.arctan2(grad_y[strong_edges], grad_x[strong_edges])) % 180
            orientation_weights, _ = np.histogram(
                angles, bins=18, range=(0, 180), weights=magnitude[strong_edges]
            )
            orientation_concentration = float(orientation_weights.max() / orientation_weights.sum())
        else:
            orientation_concentration = 0.0
        return TerrainFeatures(
            palette_shares=shares,
            green_brightness=green_brightness,
            green_saturation=green_saturation,
            gray_stddev=float(gray.std()),
            edge_density=float(np.mean(edges > 0)),
            edge_orientation_concentration=orientation_concentration,
            dark_brown_fraction=dark_brown_fraction,
            median_saturation=float(np.median(saturation)),
            median_value=float(np.median(value)),
        )

    def _green_split_threshold(self, features: list[TerrainFeatures]) -> float | None:
        """Find the brightness gap between dark-green Forest and light-green Meadow."""
        values = sorted(feature.green_brightness for feature in features
                        if feature.green_brightness is not None
                        and feature.palette_shares[2] >= 0.12
                        and feature.palette_shares[0] < 0.45)
        if len(values) < 2:
            return None
        gaps = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        index = int(np.argmax(gaps))
        if gaps[index] < 18:
            return None
        return (values[index] + values[index + 1]) / 2.0

    def _classify_terrain(self, features: TerrainFeatures,
                        green_threshold: float | None) -> tuple[str, float]:
        """Estimate terrain from palette, using contrast to split brown terrains."""

        shares = features.palette_shares
        water, field, green, swamp, mountain = [float(x) for x in shares]

        # This Unknown detection code seems really arbitrary with lots of magic numbers.
        textured_neutral_background = (
            features.edge_density >= 0.28
            and features.median_saturation < 70
            and features.median_value < 185
            and features.dark_brown_fraction < 0.05
        )
        bright_background = (
            features.edge_density >= 0.28
            and features.median_saturation < 70
            and features.median_value >= 185
            and features.dark_brown_fraction < 0.05
        )
        directional_wood = (
            features.edge_density >= 0.28
            and features.edge_orientation_concentration >= 0.24
        )
        if textured_neutral_background or bright_background or directional_wood:
            return "Unknown", max(water, field, green, swamp, mountain)

        if water >= 0.16 and water >= field and water >= green:
            return "Water", water
        if field >= 0.16 and field >= green:
            return "Field", field
        if green >= 0.16 and features.green_brightness is not None:
            # Glare can brighten a dark forest while washing out its greens. Keep
            # those low-saturation leaves on the Forest side of the split.
            if features.green_saturation is not None and features.green_saturation < 60:
                return "Forest", green
            threshold = green_threshold if green_threshold is not None else 125.0
            return ("Meadow" if features.green_brightness >= threshold else "Forest"), green
        brown_score = max(swamp, mountain)
        if brown_score >= 0.18:
            # Mountains have a dark base and bright hills, which makes the square
            # much higher-contrast than the more even mid-tone swamp artwork.
            glare_mountain = (features.median_saturation < 42
                            and features.median_value > 180
                            and features.edge_density >= 0.16)
            dark_base_mountain = features.dark_brown_fraction >= 0.55
            textured_mountain = (
                (features.gray_stddev >= 45
                and features.edge_density >= 0.15
                and features.dark_brown_fraction >= 0.40)
                or (features.gray_stddev >= 55
                    and features.edge_density >= 0.18
                    and features.dark_brown_fraction >= 0.35)
            )
            is_mountain = glare_mountain or dark_base_mountain or textured_mountain
            return ("Mountain" if is_mountain else "Swamp"), brown_score
        return "Unknown", max(water, field, green, swamp, mountain)

    def descriptors_for_cell(self, row: int, column: int, grid_size: int,
                            orb: cv2.ORB) -> np.ndarray | None:
        crop = self._cell_crop(row, column, inset_fraction=0.06)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        _, descriptors = orb.detectAndCompute(gray, None)
        return descriptors

    def _load_start_templates(self, orb: cv2.ORB) -> list[np.ndarray]:
        templates = []
        for path in sorted(TEMPLATE_DIR.glob("start_square_*.png")):
            image = read_image(path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
            _, descriptors = orb.detectAndCompute(gray, None)
            if descriptors is not None and len(descriptors) >= 8:
                templates.append(descriptors)
        return templates

    def _find_start_square(self) -> tuple[int | None, float]:
        """Find the single neutral starting tile using ORB feature matches."""
        orb = cv2.ORB_create(nfeatures=400, scaleFactor=1.2, nlevels=6,
                            edgeThreshold=16, patchSize=31, fastThreshold=10)
        templates = self._load_start_templates(orb)
        if not templates:
            return None, 0.0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        scores: list[float] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                query = self.descriptors_for_cell(row, column, self.grid_size, orb)
                best = 0.0
                if query is not None and len(query) >= 8:
                    for template in templates:
                        pairs = matcher.knnMatch(query, template, k=2)
                        good = [m for pair in pairs if len(pair) == 2
                                for m, n in [pair] if m.distance < 0.72 * n.distance]
                        score = len(good) / max(1, min(len(query), len(template)))
                        best = max(best, score)
                scores.append(best)

        best_index = int(np.argmax(scores))
        best_score = scores[best_index]
        if best_score < START_MATCH_THRESHOLD:
            return None, best_score
        return best_index, best_score

    def _crown_templates(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        path = TEMPLATE_DIR / "crown.png"
        if not path.exists():
            return [], []
        crown = read_image(path)
        gray = cv2.cvtColor(crown, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 110)
        full = [np.rot90(edges, k).copy() for k in range(4)]
        partial = []

        # TODO: remove the partial template logic and the crown_edge files.
        # Detecting crowns in images should not be dependent on particular previous
        # image captures. Fix the generic crown detection logic instead.
        # Perhaps crown.png should be cropped better with background transparency.

        # These examples capture crown artwork near tile edges when the generic
        # crown template does not match it reliably. They use a higher threshold.
        for partial_path in sorted(TEMPLATE_DIR.glob("crown_edge_*.png")):
            fragment = read_image(partial_path)
            partial_gray = cv2.cvtColor(fragment, cv2.COLOR_BGR2GRAY)
            partial.append(cv2.Canny(partial_gray, 35, 110))
        return full, partial

    def _find_crowns(self) -> list[list[int]]:
        """Match crown contours at four rotations and assign each hit to a cell."""
        counts: list[list[int]] = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        full_templates, partial_templates = self._crown_templates()
        if not full_templates:
            return counts

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 110)
        height, width = gray.shape
        full_hits: list[tuple[float, float, float]] = []
        for template in full_templates:
            response = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED)
            max_width = template.shape[1]
            max_height = template.shape[0]
            suppression = max(20, round(max(max_width, max_height) * 0.45))
            for _ in range(100):
                _, score, _, location = cv2.minMaxLoc(response)
                if score < CROWN_MATCH_THRESHOLD:
                    break
                x, y = location
                center_x = x + max_width / 2.0
                center_y = y + max_height / 2.0
                full_hits.append((float(score), center_x, center_y))
                cv2.rectangle(response,
                            (max(0, x - suppression), max(0, y - suppression)),
                            (min(response.shape[1] - 1, x + suppression),
                            min(response.shape[0] - 1, y + suppression)),
                            -1, thickness=-1)

        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        crown_outline = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] >= 185)
        partial_hits: list[tuple[float, float, float, int]] = []
        weak_partial_hits: list[tuple[float, float, float, int]] = []
        for template_index, template in enumerate(partial_templates):
            response = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED)
            max_width = template.shape[1]
            max_height = template.shape[0]
            suppression = max(20, round(max(max_width, max_height) * 0.45))
            for _ in range(100):
                _, score, _, location = cv2.minMaxLoc(response)
                if score < PARTIAL_CROWN_MIN_MATCH_THRESHOLD:
                    break
                x, y = location
                center_x = x + max_width / 2.0
                center_y = y + max_height / 2.0
                pixel_x = round(center_x)
                pixel_y = round(center_y)
                outline = crown_outline[
                    max(0, pixel_y - PARTIAL_CROWN_OUTLINE_RADIUS):min(
                        height, pixel_y + PARTIAL_CROWN_OUTLINE_RADIUS
                    ),
                    max(0, pixel_x - PARTIAL_CROWN_OUTLINE_RADIUS):min(
                        width, pixel_x + PARTIAL_CROWN_OUTLINE_RADIUS
                    ),
                ]
                edge_distance = min(center_x, center_y, width - center_x, height - center_y)
                if np.count_nonzero(outline) >= PARTIAL_CROWN_MIN_OUTLINE_PIXELS:
                    hit = (float(score), center_x, center_y, template_index)
                    if score >= PARTIAL_CROWN_MATCH_THRESHOLD:
                        partial_hits.append(hit)
                    elif edge_distance <= min(width, height) * PARTIAL_CROWN_EDGE_MARGIN:
                        weak_partial_hits.append(hit)
                cv2.rectangle(response,
                            (max(0, x - suppression), max(0, y - suppression)),
                            (min(response.shape[1] - 1, x + suppression),
                            min(response.shape[0] - 1, y + suppression)),
                            -1, thickness=-1)

        # Require separate partial templates to agree before accepting weak edge hits.
        for hit in weak_partial_hits:
            if any(
                other[3] != hit[3]
                and (hit[1] - other[1]) ** 2 + (hit[2] - other[2]) ** 2
                <= PARTIAL_CROWN_CONSENSUS_DISTANCE ** 2
                for other in weak_partial_hits
            ):
                partial_hits.append(hit)

        min_distance = max(26.0, min(width, height) / self.grid_size * 0.19)
        full_hits.sort(reverse=True)
        selected_full: list[tuple[float, float, float]] = []
        for hit in full_hits:
            if all((hit[1] - prior[1]) ** 2 + (hit[2] - prior[2]) ** 2 > min_distance ** 2
                for prior in selected_full):
                selected_full.append(hit)

        cell_size = width / self.grid_size
        selected_partial: list[tuple[float, float, float, int]] = []
        for hit in sorted(partial_hits, reverse=True):
            if all((hit[1] - prior[1]) ** 2 + (hit[2] - prior[2]) ** 2 > min_distance ** 2
                for prior in selected_partial):
                selected_partial.append(hit)

        # A partial hit can correct a full hit that straddles the adjacent cell line.
        retained_full: list[tuple[float, float, float]] = []
        for hit in selected_full:
            center_x, center_y = hit[1], hit[2]
            cell_line_distances = (
                [abs(center_x - index * cell_size) for index in range(1, self.grid_size)]
                + [abs(center_y - index * cell_size) for index in range(1, self.grid_size)]
            )
            near_cell_line = (
                bool(cell_line_distances)
                and min(cell_line_distances) <= CROWN_GRID_LINE_TOLERANCE
            )
            replaced_by_partial = near_cell_line and any(
                (partial[1] - center_x) ** 2 + (partial[2] - center_y) ** 2 <= min_distance ** 2
                and (int(partial[1] / cell_size), int(partial[2] / cell_size))
                != (int(center_x / cell_size), int(center_y / cell_size))
                and partial[0] > hit[0]
                for partial in selected_partial
            )
            if not replaced_by_partial:
                retained_full.append(hit)

        for score, x, y in retained_full:
            row = min(self.grid_size - 1, max(0, int(y / cell_size)))
            column = min(self.grid_size - 1, max(0, int(x / cell_size)))
            print(f"pixel({x}, {y}) within square({row}, {column}) has crown score: {score}")

            counts[row][column] = min(3, counts[row][column] + 1)

        for score, x, y, _ in selected_partial:
            row = min(self.grid_size - 1, max(0, int(y / cell_size)))
            column = min(self.grid_size - 1, max(0, int(x / cell_size)))
            duplicate = any(
                int(full_x / cell_size) == column
                and int(full_y / cell_size) == row
                and (x - full_x) ** 2 + (y - full_y) ** 2 <= min_distance ** 2
                for _, full_x, full_y in retained_full
            )
            if duplicate:
                continue
            print(f"pixel({x}, {y}) within square({row}, {column}) has crown score: {score}")
            counts[row][column] = min(3, counts[row][column] + 1)

        return counts


def detect_from_file(path: Path, grid_size: int) -> list[SquareResult]:
    image = read_image(path)
    detector = SquareDetector(grid_size, image)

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
