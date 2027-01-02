from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging

import cv2
import numpy as np
from detect_squares import (
    Position,
    SquareResult,
    TerrainType,
)
from square_detector import SquareDetector, TEMPLATE_DIR
import template_validation
from terrain_templatelibrary import (
    PreparedSquareTemplate,
    RotatedOrbDescriptors,
    TemplateCandidate,
    TemplateMatch,
    TerrainTemplateLibrary,
    dominant_hsv_color,
    hue_saturation_histogram,
)


MATCH_SCORE_THRESHOLD = 0.01
MAX_ORB_SCORE_FOR_EMPTY_REJECTION = 0.013
MIN_BACKGROUND_EDGE_DENSITY = 0.20
DOMINANT_COLOR_SCORE_WEIGHT = 0.2
MIN_COLOR_HISTOGRAM_SIMILARITY = 0.6
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CellMatchResult:
    terrain: TerrainType | None
    crowns: int
    evidence: float
    color_distance: float
    template_match: TemplateMatch | None


@dataclass(frozen=True, order=True)
class MatchRank:
    inlier_count: int
    color_histogram_similarity: float
    mutual_match_count: int
    negative_mean_distance: float
    orb_score: float
    negative_crown_count: int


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
        self.templates = TerrainTemplateLibrary.prepared_templates(
            TEMPLATE_DIR,
            self.orb,
            int(self.image.shape[0] / self.grid_size),
        )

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

    def _create_template_candidate(
        self,
        template: PreparedSquareTemplate,
        query: np.ndarray,
        query_dominant_color: np.ndarray,
        query_hue_saturation_histogram: np.ndarray,
    ) -> tuple[TemplateCandidate, float]:
        dominant_color_score = self._dominant_color_similarity(
            query_dominant_color,
            template.dominant_hsv_color,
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
        return (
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
            ),
            dominant_color_score,
        )

    def _create_match_rank(
        self,
        candidate: TemplateCandidate,
        query: np.ndarray,
        query_keypoints: list[cv2.KeyPoint],
        use_color_histogram: bool,
    ) -> MatchRank:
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
        return MatchRank(
            inlier_count=inlier_count,
            color_histogram_similarity=(
                candidate.color_histogram_similarity
                if use_color_histogram
                else 0.0
            ),
            mutual_match_count=len(mutual_matches),
            negative_mean_distance=-mean_distance,
            orb_score=candidate.orb_score,
            negative_crown_count=-candidate.crown_count,
        )

    def _match_cell(self, row: int, column: int) -> CellMatchResult:
        crop = self._cell_crop(row, column)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edge_density = float(np.mean(cv2.Canny(gray, 40, 120) > 0))
        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(4, 4),
        ).apply(gray)
        query_keypoints, query = self.orb.detectAndCompute(gray, None)
        if query is None or query_keypoints is None or len(query) < 8:
            return CellMatchResult(None, 0, 0.0, 0.0, None)

        candidates: dict[tuple[str, int], float] = {}
        template_candidates: list[TemplateCandidate] = []
        dominant_color_scores: dict[str, float] = {}

        query_dominant_color = dominant_hsv_color(crop)
        query_hue_saturation_histogram = hue_saturation_histogram(crop)
        for template in self.templates:
            key = (template.terrain_name, template.crown_count)
            candidate, dominant_color_score = self._create_template_candidate(
                template,
                query,
                query_dominant_color,
                query_hue_saturation_histogram,
            )
            dominant_color_scores[template.terrain_name] = max(
                dominant_color_scores.get(template.terrain_name, 0.0),
                dominant_color_score,
            )

            if candidate.orb_score > candidates.get(key, -1.0):
                candidates[key] = candidate.orb_score
            template_candidates.append(candidate)

        if not candidates:
            return CellMatchResult(None, 0, 0.0, 0.0, None)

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
        ranked_candidates: list[tuple[MatchRank, TemplateCandidate]] = []
        for candidate in terrain_candidates:
            rank = self._create_match_rank(
                candidate,
                query,
                query_keypoints,
                use_color_histogram,
            )
            ranked_candidates.append((rank, candidate))

        if any(
            rank.color_histogram_similarity > 0
            for rank, _ in ranked_candidates
        ):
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
        if (
            best_score < MAX_ORB_SCORE_FOR_EMPTY_REJECTION
            and edge_density >= MIN_BACKGROUND_EDGE_DENSITY
        ):
            return CellMatchResult(
                None,
                0,
                best_score,
                best_color_distance,
                None,
            )

        terrain_name = best_terrain
        crowns = best_candidate.crown_count
        terrain = TerrainType(terrain_name.title())
        return CellMatchResult(
            terrain,
            crowns,
            best_score,
            best_color_distance,
            best_candidate.template_match,
        )

    def analyze_image(self, name: str, progress_callback: Callable[[str], None] | None = None) -> list[SquareResult]:
        def report_progress(message: str) -> None:
            if progress_callback is not None:
                progress_callback(message)

        report_progress("Validating image...")
        self._validate_image()

        start_index, start_score = self._find_castle()
        self.template_matches.clear()
        results: list[SquareResult] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                index = row * self.grid_size + column
                report_progress(f"Analyzing squares{'.'*index}")
                if index == start_index:
                    terrain = TerrainType.CASTLE
                    crowns = 0
                    evidence = start_score
                    is_empty = False
                else:
                    match = self._match_cell(row, column)
                    terrain = match.terrain
                    crowns = match.crowns
                    evidence = match.evidence
                    if match.template_match is not None:
                        self.template_matches[Position(row + 1, column + 1)] = (
                            match.template_match
                        )
                    if terrain is None or evidence < MATCH_SCORE_THRESHOLD:
                        terrain = TerrainType.EMPTY
                        crowns = 0
                        is_empty = True
                    else:
                        is_empty = False

                # print(
                #     f"Square({row + 1}, {column + 1}) has terrain "
                #     f"{terrain} with evidence {evidence}"
                # )
                results.append(
                    SquareResult(
                        Position(row + 1, column + 1),
                        terrain,
                        crowns,
                        index == start_index,
                        is_empty,
                    )
                )
        report_progress("Validating domino templates...")
        invalid_positions = template_validation.get_invalid_domino_positions(
            self.template_matches,
            self.grid_size,
        )
        for position in sorted(invalid_positions):
            template_match = self.template_matches[position]
            message = (
                f"Invalid domino template square at "
                f"({position.row},{position.column}): "
                f"{template_match.template_filename}, "
                f"rotation={template_match.rotation_degrees}; "
                f"{invalid_positions[position]}"
            )
            LOGGER.warning(message)
            report_progress(message)
        return results
