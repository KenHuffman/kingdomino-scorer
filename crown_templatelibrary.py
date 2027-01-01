from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from rectify_kingdom import PIXELS_PER_SQUARE, read_alpha_image


class CrownTemplateLibrary:
    """Prepare and reuse scaled, rotated crown templates across detectors."""

    _lock = RLock()
    _source: dict[Path, np.ndarray] = {}
    _prepared: dict[
        tuple[Path, tuple[float, ...], float],
        tuple[tuple[float, np.ndarray, np.ndarray], ...],
    ] = {}

    @classmethod
    def _load_crown_template(cls, template_dir: Path) -> np.ndarray:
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

            crown = cls._load_crown_template(template_dir)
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
