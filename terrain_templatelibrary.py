import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from rectify_kingdom import PIXELS_PER_SQUARE, read_image


DOMINANT_HSV_BINS = (18, 4, 8)
HUE_SATURATION_BINS = (18, 8)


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


def dominant_hsv_color(image: np.ndarray) -> np.ndarray:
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


def hue_saturation_histogram(image: np.ndarray) -> np.ndarray:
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


class TerrainTemplateLibrary:
    """Prepare and cache square templates and descriptors for terrain matching."""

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
                dominant_color = dominant_hsv_color(interior)
                histogram = hue_saturation_histogram(interior)
                terrain = match.group(1).upper()
                crowns = int(match.group(2) or 0)
                records.append(
                    PreparedSquareTemplate(
                        template_filename=path.name,
                        terrain_name=terrain,
                        crown_count=crowns,
                        orb_descriptors_by_rotation=descriptors_by_rotation,
                        dominant_hsv_color=dominant_color,
                        hue_saturation_histogram=histogram,
                    )
                )

            prepared = tuple(records)
            cls._prepared[key] = prepared
            return prepared
