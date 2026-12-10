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


@dataclass
class SquareResult:
    row: int
    column: int
    terrain: str
    terrain_evidence: float
    crowns: int
    crown_evidence: tuple[float, ...]
    is_start: bool = False
    start_evidence: float = 0.0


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


def cell_bounds(row: int, column: int, size: int, grid_size: int) -> tuple[int, int, int, int]:
    x0 = round(column * size / grid_size)
    x1 = round((column + 1) * size / grid_size)
    y0 = round(row * size / grid_size)
    y1 = round((row + 1) * size / grid_size)
    return x0, y0, x1, y1


def cell_crop(image: np.ndarray, row: int, column: int, grid_size: int,
              inset_fraction: float = 0.08) -> np.ndarray:
    size = image.shape[0]
    x0, y0, x1, y1 = cell_bounds(row, column, size, grid_size)
    inset_x = round((x1 - x0) * inset_fraction)
    inset_y = round((y1 - y0) * inset_fraction)
    return image[y0 + inset_y:y1 - inset_y, x0 + inset_x:x1 - inset_x]


def terrain_features(cell: np.ndarray) -> TerrainFeatures:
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


def green_split_threshold(features: list[TerrainFeatures]) -> float | None:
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


def classify_terrain(features: TerrainFeatures,
                     green_threshold: float | None) -> tuple[str, float]:
    """Estimate terrain from palette, using contrast to split brown terrains."""
    shares = features.palette_shares
    water, field, green, swamp, mountain = [float(x) for x in shares]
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

# TODO: this should not assume the surface a kingdom placed on is wood tabletop
def is_empty_square(features: TerrainFeatures) -> bool:
    """Recognize exposed tabletop: bright glare or strongly directional wood grain."""
    bright_background = (features.edge_density >= 0.28
                         and features.median_saturation < 70
                         and features.median_value >= 185
                         and features.dark_brown_fraction < 0.05)
    directional_wood = (features.edge_density >= 0.28
                        and features.edge_orientation_concentration >= 0.24)
    return bright_background or directional_wood


def descriptors_for_cell(image: np.ndarray, row: int, column: int, grid_size: int,
                         orb: cv2.ORB) -> np.ndarray | None:
    crop = cell_crop(image, row, column, grid_size, inset_fraction=0.06)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    _, descriptors = orb.detectAndCompute(gray, None)
    return descriptors


def load_start_templates(orb: cv2.ORB) -> list[np.ndarray]:
    templates = []
    for path in sorted(TEMPLATE_DIR.glob("start_square_*.png")):
        image = read_image(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        _, descriptors = orb.detectAndCompute(gray, None)
        if descriptors is not None and len(descriptors) >= 8:
            templates.append(descriptors)
    return templates


def find_start_square(image: np.ndarray, grid_size: int) -> tuple[int | None, float]:
    """Find the single neutral starting tile using ORB feature matches."""
    orb = cv2.ORB_create(nfeatures=400, scaleFactor=1.2, nlevels=6,
                         edgeThreshold=16, patchSize=31, fastThreshold=10)
    templates = load_start_templates(orb)
    if not templates:
        return None, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    scores: list[float] = []
    for row in range(grid_size):
        for column in range(grid_size):
            query = descriptors_for_cell(image, row, column, grid_size, orb)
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


def crown_templates() -> tuple[list[np.ndarray], list[np.ndarray]]:
    path = TEMPLATE_DIR / "crown.png"
    if not path.exists():
        return [], []
    crown = read_image(path)
    gray = cv2.cvtColor(crown, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    full = [np.rot90(edges, k).copy() for k in range(4)]
    partial = []

    # TODO: remove this template logic and the crown_edge files. Detecting
    # crowns in images should not be dependent on particular previous image
    # captures. Fix the generic crown detection logic instead.
    # Perhaps crown.png should be cropped better with transparency and
    # rotated to capture different orientations.

    # These examples capture crown artwork near tile edges when the generic
    # crown template does not match it reliably. They use a higher threshold.
    for partial_path in sorted(TEMPLATE_DIR.glob("crown_edge_*.png")):
        fragment = read_image(partial_path)
        partial_gray = cv2.cvtColor(fragment, cv2.COLOR_BGR2GRAY)
        partial.append(cv2.Canny(partial_gray, 35, 110))
    return full, partial


def find_crowns(image: np.ndarray, grid_size: int) -> tuple[np.ndarray, list[list[list[float]]]]:
    """Match crown contours at four rotations and assign each hit to a cell."""
    counts = np.zeros((grid_size, grid_size), dtype=int)
    scores: list[list[list[float]]] = [[[] for _ in range(grid_size)] for _ in range(grid_size)]
    full_templates, partial_templates = crown_templates()
    if not full_templates:
        return counts, scores

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    height, width = gray.shape
    hits: list[tuple[float, float, float, int, int]] = []
    templates = [(template, CROWN_MATCH_THRESHOLD) for template in full_templates]
    templates.extend((template, PARTIAL_CROWN_MATCH_THRESHOLD) for template in partial_templates)
    for template, threshold in templates:
        response = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED)
        max_width = template.shape[1]
        max_height = template.shape[0]
        suppression = max(20, round(max(max_width, max_height) * 0.45))
        for _ in range(100):
            _, score, _, location = cv2.minMaxLoc(response)
            if score < threshold:
                break
            x, y = location
            center_x = x + max_width / 2.0
            center_y = y + max_height / 2.0
            hits.append((float(score), center_x, center_y, max_width, max_height))
            cv2.rectangle(response,
                          (max(0, x - suppression), max(0, y - suppression)),
                          (min(response.shape[1] - 1, x + suppression),
                           min(response.shape[0] - 1, y + suppression)),
                          -1, thickness=-1)

    # Suppress duplicate matches from the four rotated templates.
    hits.sort(reverse=True)
    selected: list[tuple[float, float, float, int, int]] = []
    min_distance = max(26.0, min(width, height) / grid_size * 0.19)
    for hit in hits:
        if all((hit[1] - prior[1]) ** 2 + (hit[2] - prior[2]) ** 2 > min_distance ** 2
               for prior in selected):
            selected.append(hit)

    cell_size = width / grid_size
    for score, x, y, _, _ in selected:
        row = min(grid_size - 1, max(0, int(y / cell_size)))
        column = min(grid_size - 1, max(0, int(x / cell_size)))
        scores[row][column].append(score)
    for row in range(grid_size):
        for column in range(grid_size):
            # A Kingdomino square has at most three crowns.
            scores[row][column] = sorted(scores[row][column], reverse=True)[:3]
            counts[row, column] = len(scores[row][column])
    return counts, scores

# TODO: make this return type a real Class not just a tuple of a list
def analyze_image(image: np.ndarray, grid_size: int) -> tuple[list[SquareResult], float]:
    if image.shape[0] != image.shape[1]:
        raise ValueError(f"Expected a square rectified image; got {image.shape[1]}x{image.shape[0]} pixels")
    if image.shape[0] < grid_size * 40:
        raise ValueError(f"Image is too small for a {grid_size}x{grid_size} grid")

    features = [terrain_features(cell_crop(image, row, column, grid_size))
                for row in range(grid_size) for column in range(grid_size)]
    green_threshold = green_split_threshold(features)
    start_index, start_score = find_start_square(image, grid_size)
    crowns, crown_scores = find_crowns(image, grid_size)
    results: list[SquareResult] = []
    for row in range(grid_size):
        for column in range(grid_size):
            index = row * grid_size + column
            if index == start_index:
                terrain, evidence, count = "Starting square", start_score, 0
            elif is_empty_square(features[index]):
                terrain, evidence, count = "Empty", features[index].edge_density, 0
            else:
                terrain, evidence = classify_terrain(features[index], green_threshold)
                count = int(crowns[row, column])
            results.append(SquareResult(row + 1, column + 1, terrain, evidence,
                                        count, tuple(crown_scores[row][column]),
                                        index == start_index, start_score if index == start_index else 0.0))
    return results, start_score


def write_results(path: Path, boards: list[dict], grid_size: int,
                  errors: list[dict]) -> None:
    """Write all detections from this run as a versioned JSON document."""
    document = {
        "schema_version": 1,
        "grid_size": grid_size,
        "boards": boards,
        "errors": errors,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(document, output_file, indent=2)
        output_file.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("outputs/rectified"),
                        help="A rectified image or a directory of *_rectified images")
    parser.add_argument("--grid-size", type=int, default=5,
                        help="Number of squares on each side (default: 5)")
    parser.add_argument("--output", type=Path, default=Path("outputs/detections.json"),
                        help="JSON file for detection results (default: outputs/detections.json)")
    args = parser.parse_args()
    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    try:
        images = iter_input_images(args.input)
        if not images:
            raise ValueError(f"No rectified images found in: {args.input}")
        failed = False
        boards: list[dict] = []
        errors: list[dict] = []
        for path in images:
            try:
                image = read_image(path)
                # TODO: move this logic to inside a "Detector" class
                results, start_score = analyze_image(image, args.grid_size)
                boards.append({
                    "image": path.name,
                    "start_detected": any(result.is_start for result in results),
                    "start_evidence": start_score,
                    "squares": [
                        {
                            "row": result.row,
                            "column": result.column,
                            "terrain": result.terrain,
                            "crowns": result.crowns,
                            "terrain_evidence": result.terrain_evidence,
                            "crown_evidence": list(result.crown_evidence),
                            "is_start": result.is_start,
                            "start_evidence": result.start_evidence,
                        }
                        for result in results
                    ],
                })
            except (ValueError, cv2.error) as exc:
                errors.append({"image": path.name, "error": str(exc)})
                print(f"FAILED {path.name}: {exc}")
                failed = True

       # TODO: Make this saving of the boards as JSON optional via command line
        write_results(args.output, boards, args.grid_size, errors)
        print(f"Wrote detections for {len(boards)} board(s) to {args.output}")

        return 1 if failed else 0
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
