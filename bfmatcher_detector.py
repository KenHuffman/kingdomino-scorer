from __future__ import annotations

import re
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from detect_squares import (
    Position,
    SquareResult,
    TerrainType,
)
from rectify_kingdom import read_image
from square_detector import SquareDetector, TEMPLATE_DIR


MATCH_SCORE_THRESHOLD = 0.05


class BFMatcherSquareTemplateLibrary:
    """Prepare and cache square templates and descriptors for BFMatcher."""

    _lock = RLock()
    _prepared: dict[tuple[Path, int], tuple[tuple[str, int, np.ndarray, np.ndarray], ...]] = {}

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._prepared.clear()

    @classmethod
    def prepared_templates(
        cls,
        template_dir: Path,
        orb: cv2.ORB,
        pixel_size: int | float = 240,
    ) -> tuple[tuple[str, int, np.ndarray, np.ndarray], ...]:
        pixel_size = int(pixel_size)
        key = (template_dir, pixel_size)
        with cls._lock:
            prepared = cls._prepared.get(key)
            if prepared is not None:
                return prepared

            paths = sorted(template_dir.glob("square*.png"))
            if not paths:
                raise ValueError(f"Square templates not found: {template_dir}")

            records: list[tuple[str, int, np.ndarray, np.ndarray]] = []
            pattern = re.compile(
                r"^square\d+[ab]-(field|forest|water|meadow|swamp|mountain)"
                r"(?:-(\d+))?$",
                re.IGNORECASE,
            )
            for path in paths:
                match = pattern.match(path.stem)
                if match is None:
                    raise ValueError(f"Invalid square template filename: {path.name}")

                image = read_image(path)
                if image.shape[:2] != (pixel_size, pixel_size):
                    image = cv2.resize(
                        image,
                        (pixel_size, pixel_size),
                        interpolation=cv2.INTER_AREA,
                    )

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                gray = cv2.createCLAHE(
                    clipLimit=2.0,
                    tileGridSize=(4, 4),
                ).apply(gray)

                descriptors_by_rotation: list[np.ndarray] = []
                for rotation in range(4):
                    rotated = np.rot90(gray, rotation).copy()
                    _, descriptors = orb.detectAndCompute(rotated, None)
                    if descriptors is not None and len(descriptors) >= 8:
                        descriptors_by_rotation.append(descriptors)

                if not descriptors_by_rotation:
                    raise ValueError(
                        f"Square template has too few descriptors: {path.name}"
                    )

                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                histogram = cv2.calcHist(
                    [hsv],
                    [0, 1],
                    None,
                    [18, 8],
                    [0, 180, 0, 256],
                )
                cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)

                terrain = match.group(1).upper()
                crowns = int(match.group(2) or 0)
                records.append((
                    terrain,
                    crowns,
                    descriptors_by_rotation,
                    histogram,
                ))

            prepared = tuple(records)
            cls._prepared[key] = prepared
            return prepared


class BFMatcherSquareDetector(SquareDetector):
    """Match rectified board squares against prepared game templates."""

    def __init__(self, grid_size: int, image: np.ndarray):
        super().__init__(grid_size, image)
        self.orb = cv2.ORB_create(
            nfeatures=400,
            scaleFactor=1.2,
            nlevels=6,
            edgeThreshold=16,
            patchSize=31,
            fastThreshold=10,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _color_histogram(self, cell: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [18, 8],
            [0, 180, 0, 256],
        )
        cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
        return histogram

    def _match_cell(
        self,
        row: int,
        column: int,
        templates: tuple[tuple[str, int, np.ndarray, np.ndarray], ...],
    ) -> tuple[TerrainType | None, int, float, float]:
        crop = self._cell_crop(row, column, inset_fraction=0.0)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(4, 4),
        ).apply(gray)
        _, query = self.orb.detectAndCompute(gray, None)
        if query is None or len(query) < 8:
            return None, 0, 0.0, 0.0

        query_histogram = self._color_histogram(crop)
        candidates: dict[tuple[str, int], list[float]] = {}
        color_scores: dict[tuple[str, int], float] = {}

        for terrain, crowns, descriptors_by_rotation, template_histogram in templates:
            key = (terrain, crowns)
            color_score = float(
                cv2.compareHist(query_histogram, template_histogram, cv2.HISTCMP_BHATTACHARYYA)
            )
            color_scores[key] = min(color_scores.get(key, 1.0), color_score)

            for template_descriptors in descriptors_by_rotation:
                pairs = self.matcher.knnMatch(query, template_descriptors, k=2)
                good = sum(
                    1
                    for pair in pairs
                    if len(pair) == 2
                    and pair[0].distance < 0.72 * pair[1].distance
                )
                score = good / max(
                    1,
                    min(len(query), len(template_descriptors)),
                )
                candidates.setdefault(key, []).append(score)

        if not candidates:
            return None, 0, 0.0, 0.0

        ranked = sorted(
            (
                (max(scores), key, color_scores[key])
                for key, scores in candidates.items()
            ),
            key=lambda item: (-item[0], item[2], item[1]),
        )
        best_score, best_key, best_color_distance = ranked[0]

        if len(ranked) > 1:
            runner_up_score = ranked[1][0]
            if abs(best_score - runner_up_score) < 1e-6:
                best_key = min(
                    (ranked_item[1] for ranked_item in ranked[:2]
                     if abs(ranked_item[0] - best_score) < 1e-6),
                    key=lambda key: color_scores[key],
                )
                best_score = ranked[0][0]

        terrain_name, crowns = best_key
        terrain = TerrainType(terrain_name.title())
        return terrain, crowns, best_score, best_color_distance

    def analyze_image(self, name: str) -> list[SquareResult]:
        self._validate_image()

        templates = BFMatcherSquareTemplateLibrary.prepared_templates(
            TEMPLATE_DIR,
            self.orb,
            int(self.image.shape[0] / self.grid_size),
        )

        start_index, start_score = self._find_castle()
        results: list[SquareResult] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                index = row * self.grid_size + column
                if index == start_index:
                    terrain = TerrainType.CASTLE
                    crowns = 0
                    evidence = start_score
                    is_empty = False
                else:
                    terrain, crowns, evidence, color_distance = self._match_cell(
                        row,
                        column,
                        templates,
                    )
                    if terrain is None or evidence < MATCH_SCORE_THRESHOLD:
                        terrain = TerrainType.EMPTY
                        crowns = 0
                        is_empty = True
                    else:
                        is_empty = False

                print(
                    f"Square({row + 1}, {column + 1}) has terrain "
                    f"{terrain} with evidence {evidence}"
                )
                results.append(
                    SquareResult(
                        Position(row + 1, column + 1),
                        terrain,
                        crowns,
                        index == start_index,
                        is_empty,
                    )
                )
        return results
