from __future__ import annotations

from collections.abc import Callable
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from detect_squares import Position, SquareResult, TerrainType
from square_detector import SquareDetector, TEMPLATE_DIR
from terrain_templatelibrary import TemplateMatch


MIN_MATCH_SCORE = 0.75
MIN_MATCH_MARGIN = 0.0
MATCH_TEMPLATE_SIZE = 80
HOG_WEIGHT = 0.72
PIXEL_WEIGHT = 0.18
CHROMA_WEIGHT = 0.10
CHROMA_DISTANCE_SCALE = 40.0
HOG_DESCRIPTOR = cv2.HOGDescriptor(
    (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE),
    (16, 16),
    (8, 8),
    (8, 8),
    9,
)


@dataclass(frozen=True)
class PreparedMatchTemplate:
    filename: str
    terrain: TerrainType
    crowns: int


@dataclass(frozen=True)
class PreparedMatchCatalog:
    templates: tuple[PreparedMatchTemplate, ...]
    pixel_vectors: np.ndarray
    hog_vectors: np.ndarray
    chroma_vectors: np.ndarray
    references: tuple[tuple[int, int], ...]


class MatchTemplateSquareDetector(SquareDetector):
    """Classify squares using color correlation and HOG template evidence."""

    _lock = RLock()
    _prepared: dict[Path, PreparedMatchCatalog] = {}

    def __init__(self, grid_size: int, image: np.ndarray):
        super().__init__(grid_size, image)
        self.template_matches: dict[Position, TemplateMatch] = {}

    @classmethod
    def clear_template_cache(cls) -> None:
        with cls._lock:
            cls._prepared.clear()

    @classmethod
    def _prepared_templates(
        cls,
        template_dir: Path,
    ) -> PreparedMatchCatalog:
        with cls._lock:
            prepared = cls._prepared.get(template_dir)
            if prepared is not None:
                return prepared

            paths = sorted(template_dir.glob("square*.png"))
            if not paths:
                raise ValueError(f"Square templates not found: {template_dir}")

            filename_pattern = re.compile(
                r"^square\d+[ab]-(field|forest|water|meadow|swamp|mountain)"
                r"(?:-(\d+))?$",
                re.IGNORECASE,
            )
            records: list[PreparedMatchTemplate] = []
            vectors: list[np.ndarray] = []
            hog_vectors: list[np.ndarray] = []
            chroma_vectors: list[np.ndarray] = []
            references: list[tuple[int, int]] = []
            for path in paths:
                match = filename_pattern.match(path.stem)
                if match is None:
                    raise ValueError(f"Invalid square template filename: {path.name}")

                template = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if template is None:
                    raise ValueError(f"Could not read square template: {path}")
                template = cv2.resize(
                    template,
                    (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE),
                    interpolation=cv2.INTER_AREA,
                )
                for rotation in range(4):
                    rotated = np.rot90(template, rotation).copy()
                    lab = cv2.cvtColor(rotated, cv2.COLOR_BGR2LAB).astype(
                        np.float32
                    )
                    lab -= lab.mean(axis=(0, 1), keepdims=True)
                    vector = lab.reshape(-1)
                    norm = float(np.linalg.norm(vector))
                    if norm <= 1e-8:
                        raise ValueError(f"Square template has no image contrast: {path.name}")
                    vectors.append(vector / norm)
                    grayscale = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
                    hog_vector = HOG_DESCRIPTOR.compute(grayscale).reshape(-1)
                    hog_norm = float(np.linalg.norm(hog_vector))
                    if hog_norm <= 1e-8:
                        hog_vectors.append(np.zeros_like(hog_vector))
                    else:
                        hog_vectors.append(hog_vector / hog_norm)
                    chroma_vectors.append(
                        cv2.cvtColor(rotated, cv2.COLOR_BGR2LAB)[:, :, 1:3]
                        .mean(axis=(0, 1))
                        .astype(np.float32)
                    )
                    references.append((len(records), rotation))
                records.append(
                    PreparedMatchTemplate(
                        filename=path.name,
                        terrain=TerrainType(match.group(1).title()),
                        crowns=int(match.group(2) or 0),
                    )
                )

            prepared = PreparedMatchCatalog(
                tuple(records),
                np.asarray(vectors, dtype=np.float32),
                np.asarray(hog_vectors, dtype=np.float32),
                np.asarray(chroma_vectors, dtype=np.float32),
                tuple(references),
            )
            cls._prepared[template_dir] = prepared
            return prepared

    def _match_cell(
        self,
        row: int,
        column: int,
        catalog: PreparedMatchCatalog,
    ) -> tuple[TerrainType | None, int, float, TemplateMatch | None]:
        crop = self._cell_crop(row, column, inset_fraction=0)
        query = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        query = cv2.resize(
            query,
            (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        query -= query.mean(axis=(0, 1), keepdims=True)
        query_vector = query.reshape(-1)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm <= 1e-8:
            return None, 0, 0.0, None
        pixel_scores = catalog.pixel_vectors @ (query_vector / query_norm)

        grayscale = cv2.cvtColor(
            cv2.resize(
                crop,
                (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE),
                interpolation=cv2.INTER_AREA,
            ),
            cv2.COLOR_BGR2GRAY,
        )
        hog_vector = HOG_DESCRIPTOR.compute(grayscale).reshape(-1)
        hog_norm = float(np.linalg.norm(hog_vector))
        if hog_norm > 1e-8:
            hog_vector /= hog_norm
        hog_scores = catalog.hog_vectors @ hog_vector
        query_bgr = cv2.resize(
            crop,
            (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        query_chroma = cv2.cvtColor(
            query_bgr,
            cv2.COLOR_BGR2LAB,
        )[:, :, 1:3].mean(axis=(0, 1))
        chroma_distances = np.linalg.norm(
            catalog.chroma_vectors - query_chroma,
            axis=1,
        )
        chroma_scores = np.exp(
            -chroma_distances / CHROMA_DISTANCE_SCALE
        )
        scores = (
            PIXEL_WEIGHT * ((pixel_scores + 1.0) / 2.0)
            + HOG_WEIGHT * hog_scores
            + CHROMA_WEIGHT * chroma_scores
        )

        best_by_label: dict[
            tuple[TerrainType, int],
            tuple[float, TemplateMatch],
        ] = {}
        for score, (template_index, rotation) in zip(scores, catalog.references):
            template = catalog.templates[template_index]
            label = (template.terrain, template.crowns)
            current = best_by_label.get(label)
            if current is None or score > current[0]:
                best_by_label[label] = (
                    float(score),
                    TemplateMatch(template.filename, rotation * 90),
                )

        ranked = sorted(
            best_by_label.items(),
            key=lambda item: item[1][0],
            reverse=True,
        )
        if not ranked:
            return None, 0, 0.0, None

        (terrain, crowns), (score, template_match) = ranked[0]
        runner_up_score = ranked[1][1][0] if len(ranked) > 1 else -1.0
        if (
            score < MIN_MATCH_SCORE
            or score - runner_up_score <= MIN_MATCH_MARGIN
        ):
            return None, 0, score, None

        return terrain, crowns, score, template_match

    def analyze_image(self, name: str, progress_callback: Callable[[str], None] | None = None):
        self._validate_image()
        catalog = self._prepared_templates(TEMPLATE_DIR)
        start_index, _ = self._find_castle()

        self.template_matches.clear()
        results: list[SquareResult] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                index = row * self.grid_size + column
                position = Position(row + 1, column + 1)
                is_start = index == start_index
                if is_start:
                    terrain = TerrainType.CASTLE
                    crowns = 0
                    is_empty = False
                else:
                    terrain, crowns, _score, template_match = self._match_cell(
                        row,
                        column,
                        catalog,
                    )
                    is_empty = terrain is None
                    if is_empty:
                        terrain = TerrainType.EMPTY
                        crowns = 0
                    elif template_match is not None:
                        self.template_matches[position] = template_match

                results.append(
                    SquareResult(
                        position,
                        terrain,
                        crowns,
                        is_start,
                        is_empty,
                    )
                )
        return results
