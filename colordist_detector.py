"""Color-distance and template-based square detection."""

from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import numpy as np

from detect_squares import (
    TEMPLATE_DIR,
    Position,
    SquareDetector,
    SquareResult,
    TerrainFeatures,
    TerrainType,
)
from rectify_kingdom import PIXELS_PER_SQUARE, read_alpha_image, read_image


START_MATCH_THRESHOLD = 0.12
CROWN_MATCH_THRESHOLD = 0.55
CROWN_MIN_VISIBLE_FRACTION = 0.85
CROWN_TEMPLATE_SCALE_FACTORS = (0.30, 0.32)


class CrownTemplateLibrary:
    """Prepare and reuse scaled, rotated crown templates across detectors."""

    _lock = RLock()
    _source: dict[Path, np.ndarray] = {}
    _prepared: dict[
        tuple[Path, tuple[float, ...], float],
        tuple[tuple[float, np.ndarray, np.ndarray], ...],
    ] = {}

    @classmethod
    def load_crown_template(cls, template_dir: Path) -> np.ndarray:
        with cls._lock:
            if template_dir not in cls._source:
                path = template_dir / "crown_with_alpha.png"
                if not path.exists():
                    raise ValueError(f"Crown template not found: {path}")
                crown = read_alpha_image(path)
                if not np.any(crown[:, :, 3]):
                    raise ValueError("Crown template has no visible pixels")
                cls._source[template_dir] = crown
            return cls._source[template_dir]

    @classmethod
    def prepared_templates(
        cls,
        template_dir: Path,
        scale_factors: tuple[float, ...],
        cell_size: float,
    ) -> tuple[tuple[float, np.ndarray, np.ndarray], ...]:
        key = (template_dir, scale_factors, cell_size)
        with cls._lock:
            prepared = cls._prepared.get(key)
            if prepared is not None:
                return prepared

            crown = cls.load_crown_template(template_dir)
            source_bgr = crown[:, :, :3].astype(np.float32)
            source_alpha = crown[:, :, 3].astype(np.float32) / 255.0
            premultiplied = source_bgr * source_alpha[:, :, None]
            templates: list[tuple[float, np.ndarray, np.ndarray]] = []

            for scale_factor in scale_factors:
                scale = scale_factor * cell_size / PIXELS_PER_SQUARE
                scaled_width = max(1, round(source_bgr.shape[1] * scale))
                scaled_height = max(1, round(source_bgr.shape[0] * scale))
                scaled_size = (scaled_width, scaled_height)
                interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                alpha = cv2.resize(source_alpha, scaled_size, interpolation=interpolation)
                scaled_premultiplied = cv2.resize(
                    premultiplied,
                    scaled_size,
                    interpolation=interpolation,
                )
                scaled_bgr = np.zeros_like(scaled_premultiplied)
                np.divide(
                    scaled_premultiplied,
                    alpha[:, :, None],
                    out=scaled_bgr,
                    where=alpha[:, :, None] > 1e-8,
                )
                template = (
                    cv2.cvtColor(
                        np.clip(scaled_bgr, 0, 255).astype(np.uint8),
                        cv2.COLOR_BGR2GRAY,
                    ).astype(np.float32)
                    / 255.0
                )

                for rotation in range(4):
                    templates.append((
                        scale_factor,
                        np.rot90(template, rotation).copy(),
                        np.rot90(alpha, rotation).copy(),
                    ))

            prepared = tuple(templates)
            cls._prepared[key] = prepared
            return prepared

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._source.clear()
            cls._prepared.clear()


class ColorDistSquareDetector(SquareDetector):
    def __init__(self, grid_size: int, image: np.ndarray):
        self.grid_size = grid_size
        self.image = image

    def analyze_image(self, name: str) -> list[SquareResult]:
        if self.image.shape[0] != self.image.shape[1]:
            raise ValueError(
                f"Expected a square rectified image; got "
                f"{self.image.shape[1]}x{self.image.shape[0]} pixels"
            )
        if self.image.shape[0] < self.grid_size * 40:
            raise ValueError(f"Image is too small for a {self.grid_size}x{self.grid_size} grid")

        features = [
            self._terrain_features(self._cell_crop(row, column))
            for row in range(self.grid_size)
            for column in range(self.grid_size)
        ]
        green_threshold = self._green_split_threshold(features)
        start_index, start_score = self._find_castle()
        crowns = self._find_crowns()
        results: list[SquareResult] = []
        for row in range(self.grid_size):
            for column in range(self.grid_size):
                index = row * self.grid_size + column
                if index == start_index:
                    terrain, evidence, count = TerrainType.CASTLE, start_score, 0
                    is_empty = False
                else:
                    terrain, evidence = self._classify_terrain(features[index], green_threshold)
                    is_empty = terrain == TerrainType.UNKNOWN
                    if is_empty:
                        terrain = TerrainType.EMPTY
                        evidence = features[index].edge_density
                        count = 0
                    else:
                        count = crowns[row][column]

                print(
                    f"Square({row + 1}, {column + 1}) has terrain "
                    f"{terrain} with evidence {evidence}"
                )
                results.append(
                    SquareResult(
                        Position(row + 1, column + 1),
                        terrain,
                        count,
                        index == start_index,
                        is_empty,
                    )
                )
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
        dark_brown_fraction = (
            float(np.mean(value[brown_color] < 90))
            if np.any(brown_color)
            else 0.0
        )
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        strong_edges = magnitude > 60
        if np.any(strong_edges):
            angles = np.degrees(np.arctan2(grad_y[strong_edges], grad_x[strong_edges])) % 180
            orientation_weights, _ = np.histogram(
                angles,
                bins=18,
                range=(0, 180),
                weights=magnitude[strong_edges],
            )
            orientation_concentration = float(
                orientation_weights.max() / orientation_weights.sum()
            )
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
        values = sorted(
            feature.green_brightness
            for feature in features
            if feature.green_brightness is not None
            and feature.palette_shares[2] >= 0.12
            and feature.palette_shares[0] < 0.45
        )
        if len(values) < 2:
            return None
        gaps = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        index = int(np.argmax(gaps))
        if gaps[index] < 18:
            return None
        return (values[index] + values[index + 1]) / 2.0

    def _classify_terrain(
        self,
        features: TerrainFeatures,
        green_threshold: float | None,
    ) -> tuple[str, float]:
        shares = features.palette_shares
        water, field, green, swamp, mountain = [float(x) for x in shares]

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
            return TerrainType.UNKNOWN, max(water, field, green, swamp, mountain)

        if water >= 0.16 and water >= field and water >= green:
            return TerrainType.WATER, water
        threshold = green_threshold if green_threshold is not None else 125.0
        muted_dark_green = (
            features.green_brightness is not None
            and green <= 0.16
            and features.gray_stddev < 38
            and features.median_value < 120
            and (
                features.green_brightness < threshold
                or (
                    features.green_brightness < 135
                    and features.green_saturation is not None
                    and features.green_saturation < 100
                )
            )
        )
        if muted_dark_green:
            return TerrainType.FOREST, green
        if (
            green >= 0.16
            and features.green_brightness is not None
            and features.green_saturation is not None
            and features.green_saturation < 60
        ):
            return TerrainType.FOREST, green
        bright_green = (
            features.green_brightness is not None
            and features.green_brightness >= threshold
            and green >= 0.05
        )
        if bright_green and (0.25 <= field < 0.45 or green >= 0.50):
            return TerrainType.MEADOW, green
        if field >= 0.16 and field >= green:
            return TerrainType.FIELD, field
        if green >= 0.16 and features.green_brightness is not None:
            return (
                TerrainType.MEADOW
                if features.green_brightness >= threshold
                else TerrainType.FOREST
            ), green

        brown_score = max(swamp, mountain)
        if brown_score >= 0.18:
            glare_mountain = (
                features.median_saturation < 42
                and features.median_value > 180
                and features.edge_density >= 0.16
            )
            dark_base_mountain = (
                features.dark_brown_fraction >= 0.55
                and features.gray_stddev >= 38
            ) or (
                features.dark_brown_fraction >= 0.50
                and mountain >= swamp
                and features.gray_stddev >= 38
            )
            textured_mountain = (
                (
                    features.gray_stddev >= 45
                    and features.edge_density >= 0.15
                    and features.dark_brown_fraction >= 0.40
                )
                or (
                    features.gray_stddev >= 55
                    and features.edge_density >= 0.18
                    and features.dark_brown_fraction >= 0.35
                )
                or (
                    features.gray_stddev >= 55
                    and features.edge_density >= 0.16
                    and mountain >= 0.10
                    and features.median_saturation < 70
                )
                or (
                    features.gray_stddev >= 45
                    and features.edge_density >= 0.28
                    and mountain >= swamp
                )
            )
            is_mountain = glare_mountain or dark_base_mountain or textured_mountain
            return (
                TerrainType.MOUNTAIN if is_mountain else TerrainType.SWAMP
            ), brown_score
        return TerrainType.UNKNOWN, max(water, field, green, swamp, mountain)

    def descriptors_for_cell(
        self,
        row: int,
        column: int,
        grid_size: int,
        orb: cv2.ORB,
    ) -> np.ndarray | None:
        crop = self._cell_crop(row, column, inset_fraction=0.06)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        _, descriptors = orb.detectAndCompute(gray, None)
        return descriptors

    def _load_castle_templates(self, orb: cv2.ORB) -> list[np.ndarray]:
        templates = []
        for path in sorted(TEMPLATE_DIR.glob("castle_*.png")):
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
                query = self.descriptors_for_cell(row, column, self.grid_size, orb)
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

    def _find_crowns(self) -> list[list[int]]:
        counts: list[list[int]] = [
            [0 for _ in range(self.grid_size)]
            for _ in range(self.grid_size)
        ]
        height, width = self.image.shape[:2]
        cell_size = width / self.grid_size
        target = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        min_distance = max(26.0, min(width, height) / self.grid_size * 0.19)
        peak_kernel_size = max(3, round(min_distance / 2) | 1)
        peak_kernel = np.ones((peak_kernel_size, peak_kernel_size), dtype=np.uint8)
        hits: list[tuple[float, float, float, float]] = []

        preparation_started = perf_counter()
        prepared_templates = CrownTemplateLibrary.prepared_templates(
            TEMPLATE_DIR,
            CROWN_TEMPLATE_SCALE_FACTORS,
            cell_size,
        )
        preparation_elapsed = perf_counter() - preparation_started

        matching_started = perf_counter()
        for scale_factor, rotated_template, rotated_mask in prepared_templates:
            scores = self._masked_template_match_scores(
                target,
                rotated_template,
                rotated_mask,
            )
            local_maxima = cv2.dilate(scores, peak_kernel)
            peak_rows, peak_columns = np.where(
                (scores >= CROWN_MATCH_THRESHOLD)
                & (scores >= local_maxima - 1e-6)
            )
            template_height, template_width = rotated_template.shape
            alpha_x, alpha_y, alpha_width, alpha_height = cv2.boundingRect(
                (rotated_mask > 0).astype(np.uint8)
            )
            for peak_row, peak_column in zip(peak_rows, peak_columns):
                template_x = peak_column - (template_width - 1)
                template_y = peak_row - (template_height - 1)
                center_x = template_x + alpha_x + alpha_width / 2.0
                center_y = template_y + alpha_y + alpha_height / 2.0
                hits.append(
                    (
                        float(scores[peak_row, peak_column]),
                        center_x,
                        center_y,
                        scale_factor,
                    )
                )
        matching_elapsed = perf_counter() - matching_started

        selected: list[tuple[float, float, float, float]] = []
        for hit in sorted(hits, reverse=True):
            if all(
                (hit[1] - prior[1]) ** 2 + (hit[2] - prior[2]) ** 2
                > min_distance ** 2
                for prior in selected
            ):
                selected.append(hit)

        selected_by_scale = {
            scale_factor: sum(hit[3] == scale_factor for hit in selected)
            for scale_factor in CROWN_TEMPLATE_SCALE_FACTORS
        }
        self.last_crown_scale_matches = selected_by_scale
        print(
            "CROWN SCALE MATCHES: "
            + ", ".join(
                f"{scale_factor:.2f}={count}"
                for scale_factor, count in selected_by_scale.items()
            )
        )
        print(
            f"CROWN TIMING: prepare={preparation_elapsed:.3f}s "
            f"match={matching_elapsed:.3f}s"
        )

        for score, x, y, _scale_factor in selected:
            row = min(self.grid_size - 1, max(0, int(y / cell_size)))
            column = min(self.grid_size - 1, max(0, int(x / cell_size)))
            print(
                f"pixel({x}, {y}) within square({row}, {column}) "
                f"has crown score: {score}"
            )
            counts[row][column] = min(3, counts[row][column] + 1)

        return counts

    def _masked_template_match_scores(
        self,
        image: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        template_height, template_width = template.shape
        pad = (
            (template_height - 1, template_height - 1),
            (template_width - 1, template_width - 1),
        )
        padded_image = np.pad(image, pad)
        visible = np.pad(np.ones_like(image), pad)

        pixel_count = cv2.matchTemplate(visible, mask, cv2.TM_CCORR)
        visible_fraction = pixel_count / mask.sum()
        image_sum = cv2.matchTemplate(padded_image, mask, cv2.TM_CCORR)
        image_square_sum = cv2.matchTemplate(
            padded_image * padded_image,
            mask,
            cv2.TM_CCORR,
        )
        template_sum = cv2.matchTemplate(
            visible,
            template * mask,
            cv2.TM_CCORR,
        )
        template_square_sum = cv2.matchTemplate(
            visible,
            template * template * mask,
            cv2.TM_CCORR,
        )
        product_sum = cv2.matchTemplate(
            padded_image,
            template * mask,
            cv2.TM_CCORR,
        )

        safe_pixel_count = np.maximum(pixel_count, 1e-8)
        covariance = product_sum - image_sum * template_sum / safe_pixel_count
        image_variance = np.maximum(
            image_square_sum - image_sum * image_sum / safe_pixel_count,
            0,
        )
        template_variance = np.maximum(
            template_square_sum - template_sum * template_sum / safe_pixel_count,
            0,
        )
        denominator = np.sqrt(image_variance * template_variance)
        scores = np.full(denominator.shape, -1.0, dtype=np.float32)
        valid_scores = (
            (visible_fraction >= CROWN_MIN_VISIBLE_FRACTION)
            & (denominator > 1e-6)
        )
        np.divide(covariance, denominator, out=scores, where=valid_scores)
        np.clip(scores, -1.0, 1.0, out=scores)
        return scores
