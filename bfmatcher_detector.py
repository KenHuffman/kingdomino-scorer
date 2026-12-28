from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from detect_squares import (
    Position,
    SquareResult,
    TerrainType,
)
from rectify_kingdom import PIXELS_PER_SQUARE, read_image
from square_detector import SquareDetector, TEMPLATE_DIR


MATCH_SCORE_THRESHOLD = 0.01
DOMINANT_COLOR_SCORE_WEIGHT = 0.2
DOMINANT_HSV_BINS = (18, 4, 8)
HUE_SATURATION_BINS = (18, 8)
MIN_COLOR_HISTOGRAM_SIMILARITY = 0.6

@dataclass(frozen=True)
class RotatedOrbDescriptors:
    rotation_degrees: int
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray


@dataclass(frozen=True)
class PreparedSquareTemplate:
    template_filename: str
    terrain_name: str
    crown_count: int
    orb_descriptors_by_rotation: list[RotatedOrbDescriptors]
    dominant_hsv_color: np.ndarray
    hue_saturation_histogram: np.ndarray


@dataclass(frozen=True)
class TemplateMatch:
    template_filename: str
    rotation_degrees: int


@dataclass(frozen=True)
class TemplateCandidate:
    terrain_name: str
    crown_count: int
    template_match: TemplateMatch
    orb_score: float
    color_histogram_similarity: float
    rotated_descriptors: RotatedOrbDescriptors
    good_matches: list[cv2.DMatch]


def _dominant_hsv_color(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        list(DOMINANT_HSV_BINS),
        [0, 180, 0, 256, 0, 256],
    )
    index = np.unravel_index(int(np.argmax(histogram)), histogram.shape)
    return np.array(
        [
            (index[0] + 0.5) * 180 / DOMINANT_HSV_BINS[0],
            (index[1] + 0.5) * 256 / DOMINANT_HSV_BINS[1],
            (index[2] + 0.5) * 256 / DOMINANT_HSV_BINS[2],
        ],
        dtype=np.float32,
    )


def _hue_saturation_histogram(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        list(HUE_SATURATION_BINS),
        [0, 180, 0, 256],
    )
    cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram


class BFMatcherSquareTemplateLibrary:
    """Prepare and cache square templates and descriptors for BFMatcher."""

    _lock = RLock()
    _prepared: dict[tuple[Path, int], tuple[PreparedSquareTemplate, ...]] = {}

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._prepared.clear()

    @classmethod
    def prepared_templates(
        cls,
        template_dir: Path,
        orb: cv2.ORB,
        pixel_size: int | float = int(PIXELS_PER_SQUARE),
    ) -> tuple[PreparedSquareTemplate, ...]:
        pixel_size = int(pixel_size)
        key = (template_dir, pixel_size)
        with cls._lock:
            prepared = cls._prepared.get(key)
            if prepared is not None:
                return prepared

            paths = sorted(template_dir.glob("square*.png"))
            if not paths:
                raise ValueError(f"Square templates not found: {template_dir}")

            records: list[PreparedSquareTemplate] = []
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

                descriptors_by_rotation: list[RotatedOrbDescriptors] = []
                for rotation in range(4):
                    rotated = np.rot90(gray, rotation).copy()
                    keypoints, descriptors = orb.detectAndCompute(rotated, None)
                    if (
                        keypoints is not None
                        and descriptors is not None
                        and len(descriptors) >= 8
                    ):
                        descriptors_by_rotation.append(
                            RotatedOrbDescriptors(
                                rotation_degrees=rotation * 90,
                                keypoints=keypoints,
                                descriptors=descriptors,
                            )
                        )

                if not descriptors_by_rotation:
                    raise ValueError(
                        f"Square template has too few descriptors: {path.name}"
                    )

                inset = round(pixel_size * 0.08)
                interior = image[inset:pixel_size - inset, inset:pixel_size - inset]
                dominant_color = _dominant_hsv_color(interior)
                hue_saturation_histogram = _hue_saturation_histogram(interior)
                terrain = match.group(1).upper()
                crowns = int(match.group(2) or 0)
                records.append(
                    PreparedSquareTemplate(
                        template_filename=path.name,
                        terrain_name=terrain,
                        crown_count=crowns,
                        orb_descriptors_by_rotation=descriptors_by_rotation,
                        dominant_hsv_color=dominant_color,
                        hue_saturation_histogram=hue_saturation_histogram,
                    )
                )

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
        self.template_matches: dict[Position, TemplateMatch] = {}

    def _dominant_color_similarity(
        self,
        query_color: np.ndarray,
        template_color: np.ndarray,
    ) -> float:
        hue_distance = abs(float(query_color[0] - template_color[0]))
        hue_distance = min(hue_distance, 180.0 - hue_distance) / 90.0
        saturation_distance = abs(float(query_color[1] - template_color[1])) / 256.0
        value_distance = abs(float(query_color[2] - template_color[2])) / 256.0
        distance = float(
            np.linalg.norm(
                [hue_distance, saturation_distance, value_distance]
            )
        )
        return max(0.0, 1.0 - distance / 1.5)

    def _match_cell(
        self,
        row: int,
        column: int,
        templates: tuple[PreparedSquareTemplate, ...],
    ) -> tuple[TerrainType | None, int, float, float, TemplateMatch | None]:
        crop = self._cell_crop(row, column)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(4, 4),
        ).apply(gray)
        query_keypoints, query = self.orb.detectAndCompute(gray, None)
        if query is None or query_keypoints is None or len(query) < 8:
            return None, 0, 0.0, 0.0, None

        candidates: dict[tuple[str, int], float] = {}
        template_candidates: list[TemplateCandidate] = []
        dominant_color_scores: dict[str, float] = {}

        query_dominant_color = _dominant_hsv_color(crop)
        query_hue_saturation_histogram = _hue_saturation_histogram(crop)
        for template in templates:
            key = (template.terrain_name, template.crown_count)
            dominant_color_score = self._dominant_color_similarity(
                query_dominant_color,
                template.dominant_hsv_color,
            )
            dominant_color_scores[template.terrain_name] = max(
                dominant_color_scores.get(template.terrain_name, 0.0),
                dominant_color_score,
            )

            best_template_score = -1.0
            best_template_rotation = 0
            best_rotated_descriptors: RotatedOrbDescriptors | None = None
            best_good_matches: list[cv2.DMatch] = []
            for rotated_descriptors in template.orb_descriptors_by_rotation:
                pairs = self.matcher.knnMatch(
                    query,
                    rotated_descriptors.descriptors,
                    k=2,
                )
                good_matches = [
                    pair[0]
                    for pair in pairs
                    if len(pair) == 2
                    and pair[0].distance < 0.72 * pair[1].distance
                ]
                score = len(good_matches) / max(
                    1,
                    min(len(query), len(rotated_descriptors.descriptors)),
                )
                if score > best_template_score:
                    best_template_score = score
                    best_template_rotation = rotated_descriptors.rotation_degrees
                    best_rotated_descriptors = rotated_descriptors
                    best_good_matches = good_matches
            if best_template_score > candidates.get(key, -1.0):
                candidates[key] = best_template_score
            if best_rotated_descriptors is None:
                raise ValueError(
                    f"Square template has no usable descriptors: "
                    f"{template.template_filename}"
                )
            color_histogram_similarity = 1.0 - cv2.compareHist(
                query_hue_saturation_histogram,
                template.hue_saturation_histogram,
                cv2.HISTCMP_BHATTACHARYYA,
            )
            template_candidates.append(
                TemplateCandidate(
                    terrain_name=template.terrain_name,
                    crown_count=template.crown_count,
                    template_match=TemplateMatch(
                        template_filename=template.template_filename,
                        rotation_degrees=best_template_rotation,
                    ),
                    orb_score=best_template_score,
                    color_histogram_similarity=color_histogram_similarity,
                    rotated_descriptors=best_rotated_descriptors,
                    good_matches=best_good_matches,
                )
            )

        if not candidates:
            return None, 0, 0.0, 0.0, None

        terrain_orb_scores = {
            terrain: max(
                score
                for (candidate_terrain, _), score in candidates.items()
                if candidate_terrain == terrain
            )
            for terrain in dominant_color_scores
        }
        ranked_terrains = sorted(
            terrain_orb_scores,
            key=lambda terrain: (
                -(
                    terrain_orb_scores[terrain]
                    + DOMINANT_COLOR_SCORE_WEIGHT
                    * dominant_color_scores[terrain]
                ),
                -terrain_orb_scores[terrain],
                terrain,
            ),
        )
        best_terrain = ranked_terrains[0]
        terrain_candidates = [
            candidate
            for candidate in template_candidates
            if candidate.terrain_name == best_terrain
        ]
        use_color_histogram = max(
            candidate.color_histogram_similarity
            for candidate in terrain_candidates
        ) >= MIN_COLOR_HISTOGRAM_SIMILARITY
        ranked_candidates: list[
            tuple[tuple[int, float, int, float, float, int], TemplateCandidate]
        ] = []
        for candidate in terrain_candidates:
            forward_matches = {
                (match.queryIdx, match.trainIdx): match
                for match in candidate.good_matches
            }
            reverse_pairs = self.matcher.knnMatch(
                candidate.rotated_descriptors.descriptors,
                query,
                k=2,
            )
            reverse_matches = {
                (pair[0].trainIdx, pair[0].queryIdx)
                for pair in reverse_pairs
                if len(pair) == 2
                and pair[0].distance < 0.72 * pair[1].distance
            }
            mutual_matches = [
                forward_matches[pair]
                for pair in sorted(forward_matches.keys() & reverse_matches)
            ]

            inlier_count = 0
            if len(mutual_matches) >= 3:
                query_points = np.float32(
                    [query_keypoints[match.queryIdx].pt for match in mutual_matches]
                ).reshape(-1, 1, 2)
                template_points = np.float32(
                    [
                        candidate.rotated_descriptors.keypoints[match.trainIdx].pt
                        for match in mutual_matches
                    ]
                ).reshape(-1, 1, 2)
                _, inliers = cv2.estimateAffinePartial2D(
                    query_points,
                    template_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=8.0,
                    maxIters=1000,
                    confidence=0.99,
                )
                if inliers is not None:
                    inlier_count = int(np.count_nonzero(inliers))

            mean_distance = (
                sum(match.distance for match in mutual_matches)
                / len(mutual_matches)
                if mutual_matches
                else float("inf")
            )
            rank = (
                inlier_count,
                (
                    candidate.color_histogram_similarity
                    if use_color_histogram
                    else 0.0
                ),
                len(mutual_matches),
                -mean_distance,
                candidate.orb_score,
                -candidate.crown_count,
            )
            ranked_candidates.append((rank, candidate))

        if any(rank[1] > 0 for rank, _ in ranked_candidates):
            best_candidate = max(ranked_candidates, key=lambda item: item[0])[1]
        else:
            best_candidate = max(
                terrain_candidates,
                key=lambda candidate: (
                    candidate.orb_score,
                    -candidate.crown_count,
                ),
            )
        best_score = max(candidates.values())
        best_color_distance = 1.0 - dominant_color_scores[best_terrain]

        terrain_name = best_terrain
        crowns = best_candidate.crown_count
        terrain = TerrainType(terrain_name.title())
        return (
            terrain,
            crowns,
            best_score,
            best_color_distance,
            best_candidate.template_match,
        )

    def analyze_image(self, name: str) -> list[SquareResult]:
        self._validate_image()

        templates = BFMatcherSquareTemplateLibrary.prepared_templates(
            TEMPLATE_DIR,
            self.orb,
            int(self.image.shape[0] / self.grid_size),
        )

        start_index, start_score = self._find_castle()
        self.template_matches.clear()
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
                    (
                        terrain,
                        crowns,
                        evidence,
                        color_distance,
                        template_match,
                    ) = self._match_cell(row, column, templates)
                    if template_match is not None:
                        self.template_matches[Position(row + 1, column + 1)] = (
                            template_match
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
