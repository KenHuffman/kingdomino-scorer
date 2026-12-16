"""Detect a square Kingdomino kingdom, rectify its perspective, and save previews.

This first pass uses OpenCV edge/contour detection. It does not classify terrain
or crowns. It uses grid-line evidence to extend a detected boundary when empty
grid positions make the kingdom outline concave. Review the *_outline.jpg and
*_rectified.jpg outputs to see where detection succeeds and where it needs adjustment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CROWN_REFERENCE_CELL_SIZE = 240.0


def read_image(path: Path) -> np.ndarray:
    """Read an image path, including paths containing non-ASCII characters."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def read_alpha_image(path: Path) -> np.ndarray:
    """Read a BGRA image path, requiring an alpha channel."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Expected an image with an alpha channel: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"Could not encode output image: {path}")
    encoded.tofile(path)


class KingdomRectifier:
    def __init__(self, grid_size: int, image: np.ndarray):
        self.grid_size = grid_size
        self.image = image
        self.quad: np.ndarray | None = None

    def detect_kingdom(self, source: Path) -> None:
        """Detect the kingdom in the image and store its quadrilateral."""
        h, w = self.image.shape[:2]
        # GrabCut's foreground/background estimate is more stable on these photos
        # at a modest working resolution; the final warp still uses the full image.
        scale = min(1.0, 600.0 / max(h, w))
        small = cv2.resize(self.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else self.image
        sh, sw = small.shape[:2]

        # GrabCut provides a coarse foreground estimate. Grid-line evidence below
        # refines its boundary, including corners where an empty square blends into
        # a patterned background.
        mask = np.zeros((sh, sw), np.uint8)
        background_model = np.zeros((1, 65), np.float64)
        foreground_model = np.zeros((1, 65), np.float64)
        margin = max(1, round(min(sh, sw) * 0.015))
        rectangle = (margin, margin, sw - 2 * margin, sh - 2 * margin)
        # Fix GrabCut's random rectangle initialization so contour choice is repeatable.
        cv2.setRNGSeed(0)
        cv2.grabCut(small, mask, rectangle, background_model, foreground_model, 2,
                    cv2.GC_INIT_WITH_RECT)
        foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

        # Join small breaks in the detected board outline, then retain its largest
        # connected component. Internal artwork and seams are handled separately.
        kernel_size = max(3, round(min(sh, sw) / 250) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("Could not separate the kingdom from its background.")
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < sh * sw * 0.035:
            raise ValueError("Detected region is too small to be the whole kingdom.")

        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.bilateralFilter(gray, 7, 45, 45)
        edges = cv2.Canny(gray, 45, 135, L2gradient=True)

        candidates = []
        for fraction in (0.008, 0.012, 0.018, 0.025, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, fraction * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = self._order_corners(approx.reshape(4, 2))
                area_ratio = abs(cv2.contourArea(quad)) / (sh * sw)
                if 0.035 <= area_ratio <= 0.9:
                    candidates.append(quad)
        if not candidates:
            raise ValueError("Could not fit four kingdom corners. Try a clearer photo with more background margin.")

        best_quad = max(candidates, key=lambda q: self._grid_alignment_score(edges, q, self.grid_size))
        confidence = self._grid_alignment_score(edges, best_quad, self.grid_size)

        # TODO: It would be fine if an exception were raised here if
        # one or more of the four corners are missing. No need to fudge the
        # cropped image.

        # When occupied squares are missing at an outer corner, the convex hull can
        # end one cell before the actual N x N grid boundary. Try extrapolating one
        # grid step from each corner and keep an extension only when the projected
        # grid lines align substantially better with image edges.
        if self.grid_size > 2:
            p0, p1, p2, p3 = best_quad
            extension_candidates = []
            # The coarse contour can span either N or N-1 cell intervals.
            for step in (float(self.grid_size - 1), float(self.grid_size)):
                extension_candidates.extend((
                    np.array([p0 - (p3 - p0) / step, p1, p2, p3]),
                    np.array([p0 - (p1 - p0) / step, p1, p2, p3]),
                    np.array([p0, p1 - (p2 - p1) / step, p2, p3]),
                    np.array([p0, p1 + (p1 - p0) / step, p2, p3]),
                    np.array([p0, p1, p2 + (p2 - p1) / step, p3]),
                    np.array([p0, p1, p2 + (p2 - p3) / step, p3]),
                    np.array([p0, p1, p2, p3 + (p3 - p0) / step]),
                    np.array([p0, p1, p2, p3 - (p2 - p3) / step]),
                ))

            scored_extensions = []
            for extended_quad in extension_candidates:
                if (np.any(extended_quad[:, 0] < 0) or np.any(extended_quad[:, 0] >= sw)
                        or np.any(extended_quad[:, 1] < 0) or np.any(extended_quad[:, 1] >= sh)
                        or not cv2.isContourConvex(np.round(extended_quad).astype(np.int32))):
                    continue
                score = self._grid_alignment_score(edges, extended_quad, self.grid_size)
                scored_extensions.append((score, extended_quad))

            if scored_extensions:
                extension_score, extension_quad = max(scored_extensions, key=lambda item: item[0])
                if extension_score >= confidence + 0.12:
                    best_quad = extension_quad
                    confidence = extension_score

        print(f"OK {source.name}: grid evidence {confidence:.4f}")
        self.quad = best_quad / scale

    def _order_corners(self, points: np.ndarray) -> np.ndarray:
        """Return four points ordered top-left, top-right, bottom-right, bottom-left."""
        points = np.asarray(points, dtype=np.float32).reshape(4, 2)
        sums = points.sum(axis=1)
        diffs = np.diff(points, axis=1).ravel()
        return np.array(
            [points[np.argmin(sums)], points[np.argmin(diffs)],
            points[np.argmax(sums)], points[np.argmax(diffs)]],
            dtype=np.float32,
        )

    def _grid_alignment_score(self, edges: np.ndarray, quad: np.ndarray, grid_size: int) -> float:
        """Score how strongly candidate-rectified edges follow an evenly spaced grid."""
        side = 500
        target = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], np.float32)
        transform = cv2.getPerspectiveTransform(quad, target)
        warped = cv2.warpPerspective(edges, transform, (side, side))

        # Count edge pixels in a narrow band around each expected grid line. Looking
        # at every line makes unrelated background rectangles score less well.
        bands = max(3, side // 120)
        supports: list[float] = []
        for i in range(grid_size + 1):
            pos = round(i * (side - 1) / grid_size)
            lo, hi = max(0, pos - bands), min(side, pos + bands + 1)
            supports.append(float(np.count_nonzero(warped[:, lo:hi])) / (side * (hi - lo)))
            supports.append(float(np.count_nonzero(warped[lo:hi, :])) / (side * (hi - lo)))

        # Favor candidates with evidence across both axes and across most lines.
        return float(np.mean(supports) + 0.35 * np.percentile(supports, 25))

    def rectify(self, pixels_per_square: int = int(CROWN_REFERENCE_CELL_SIZE)) -> np.ndarray:
        n = pixels_per_square * self.grid_size
        target = np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], np.float32)
        transform = cv2.getPerspectiveTransform(self.quad.astype(np.float32), target)
        return cv2.warpPerspective(self.image, transform, (n, n), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)

    def save_quad_overlay(self, path: Path) -> None:
        overlay = self.image.copy()
        cv2.polylines(overlay, [np.round(self.quad).astype(np.int32)], True, (0, 0, 255),
                      max(3, round(min(self.image.shape[:2]) / 700)), cv2.LINE_AA)
        save_image(path, overlay)


def rectify_to_file(source: Path, output_dir: Path, grid_size: int, pixels_per_square: int) -> bool:
    image = read_image(source)

    rectifier = KingdomRectifier(grid_size, image)
    try:
        rectifier.detect_kingdom(source)
    except ValueError as exc:
        print(f"FAILED {source.name}: {exc}")
        return False

    rectifier.save_quad_overlay(output_dir / f"{source.stem}_outline.jpg")

    rectified = rectifier.rectify(pixels_per_square)
    save_image(output_dir / f"{source.stem}_rectified.jpg", rectified)

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("data/samples/boards/5x5"),
                        help="An image file or a directory of images (default: sample 5x5 directory)")
    parser.add_argument("--output", type=Path, default=Path("outputs/rectified"),
                        help="Directory for outline and rectified images")
    parser.add_argument("--grid-size", type=int, default=5,
                        help="Number of squares along each side (default: 5)")
    parser.add_argument("--pixels-per-square", type=int, default=int(CROWN_REFERENCE_CELL_SIZE),
                        help="Output resolution per square (default: 240)")
    args = parser.parse_args()

    if args.grid_size < 2 or args.pixels_per_square < 32:
        parser.error("--grid-size must be at least 2 and --pixels-per-square at least 32")
    if args.input.is_file():
        sources = [args.input]
    elif args.input.is_dir():
        sources = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        parser.error(f"Input does not exist: {args.input}")
    if not sources:
        parser.error(f"No supported images found in: {args.input}")

    successes = sum(rectify_to_file(path, args.output, args.grid_size, args.pixels_per_square) for path in sources)
    print(f"Processed {len(sources)} image(s); {successes} succeeded. Output: {args.output}")
    return 0 if successes == len(sources) else 1


if __name__ == "__main__":
    raise SystemExit(main())
