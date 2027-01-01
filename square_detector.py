from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from rectify_kingdom import read_image


if TYPE_CHECKING:
    from detect_squares import SquareResult


TEMPLATE_DIR = Path(__file__).resolve().parent / "assets" / "templates"
START_MATCH_THRESHOLD = 0.12


class SquareDetector(ABC):
    """Interface and shared behavior for rectified Kingdomino square detectors."""

    def __init__(self, grid_size: int, image: np.ndarray):
        self.grid_size = grid_size
        self.image = image

    def _validate_image(self) -> None:
        if self.image.shape[0] != self.image.shape[1]:
            raise ValueError(
                f"Expected a square rectified image; got "
                f"{self.image.shape[1]}x{self.image.shape[0]} pixels"
            )
        if self.image.shape[0] < self.grid_size * 40:
            raise ValueError(
                f"Image is too small for a {self.grid_size}x{self.grid_size} grid"
            )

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

    def _descriptors_for_cell(
        self,
        row: int,
        column: int,
        orb: cv2.ORB,
        inset_fraction: float = 0.06,
    ) -> np.ndarray | None:
        crop = self._cell_crop(row, column, inset_fraction=inset_fraction)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(4, 4),
        ).apply(gray)
        _, descriptors = orb.detectAndCompute(gray, None)
        return descriptors

    def _load_castle_templates(self, orb: cv2.ORB) -> list[np.ndarray]:
        templates = []
        for path in sorted(TEMPLATE_DIR.glob("castle_*.png")):
            image = read_image(path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(4, 4),
            ).apply(gray)
            _, descriptors = orb.detectAndCompute(gray, None)
            if descriptors is not None and len(descriptors) >= 8:
                templates.append(descriptors)
        return templates

    def _find_castle(self) -> tuple[int | None, float]:
        orb = cv2.ORB_create(
            nfeatures=400,
            scaleFactor=1.2,
            nlevels=6,
            edgeThreshold=16,
            patchSize=31,
            fastThreshold=10,
        )
        templates = self._load_castle_templates(orb)
        if not templates:
            return None, 0.0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        scores: list[float] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                query = self._descriptors_for_cell(row, column, orb)
                best = 0.0
                if query is not None and len(query) >= 8:
                    for template in templates:
                        pairs = matcher.knnMatch(query, template, k=2)
                        good = [
                            m
                            for pair in pairs
                            if len(pair) == 2
                            for m, n in [pair]
                            if m.distance < 0.72 * n.distance
                        ]
                        score = len(good) / max(1, min(len(query), len(template)))
                        best = max(best, score)
                scores.append(best)

        best_index = int(np.argmax(scores))
        best_score = scores[best_index]
        if best_score < START_MATCH_THRESHOLD:
            return None, best_score
        return best_index, best_score

    @abstractmethod
    def analyze_image(self, name: str, progress_callback: Callable[[str], None] | None = None) -> list[SquareResult]:
        """Detect the terrain, crowns, and castle in a board image."""
