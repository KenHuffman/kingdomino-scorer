import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from detect_squares import Position, SquareDetector, TerrainFeatures
from rectify_kingdom import KingdomRectifier, read_image


EXPECTED_UNKNOWN_CELLS = {
    "IMG_1422.JPG": set(),
    "IMG_1423.JPG": set(),
    "IMG_1433.JPG": {(1, 5), (5, 5)},
    "IMG_1441.JPG": set(),
    "IMG_1442.JPG": set(),
    "IMG_1445.JPG": set(),
    "IMG_1453.JPG": {(1, 1), (5, 4)},
    "IMG_1454.JPG": {(5, 1), (5, 3)},
}

EXPECTED_CROWN_COUNTS = {
    "IMG_1420.JPG": [
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 1, 2, 0],
        [2, 0, 0, 0, 0],
    ],
    "IMG_1421.JPG": [
        [1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
    ],
    "IMG_1422.JPG": [
        [0, 0, 0, 0, 1],
        [1, 0, 2, 0, 0],
        [2, 0, 0, 0, 2],
        [1, 0, 1, 0, 2],
        [0, 0, 1, 0, 0],
    ],
    "IMG_1423.JPG": [
        [0, 0, 3, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 2],
        [1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ],
    "IMG_1433.JPG": [
        [0, 0, 0, 2, 0],
        [1, 0, 0, 1, 0],
        [0, 0, 0, 2, 2],
        [1, 0, 0, 0, 2],
        [0, 1, 0, 1, 0],
    ],
    "IMG_1441.JPG": [
        [0, 1, 0, 2, 0],
        [0, 0, 2, 0, 2],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 2],
        [0, 0, 1, 0, 0],
    ],
    "IMG_1442.JPG": [
        [0, 1, 0, 1, 0],
        [0, 0, 0, 2, 0],
        [1, 0, 0, 3, 0],
        [0, 1, 0, 2, 0],
        [0, 0, 2, 0, 1],
    ],
    "IMG_1443.JPG": [
        [0, 0, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1],
    ],
    "IMG_1445.JPG": [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ],
    "IMG_1453.JPG": [
        [0, 0, 1, 0, 2],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 2, 0, 0, 1],
    ],
    "IMG_1454.JPG": [
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 2, 0],
        [0, 1, 0, 0, 1],
    ],
}


class TerrainClassificationTests(unittest.TestCase):
    def setUp(self):
        self.detector = SquareDetector(5, np.zeros((500, 500, 3), dtype=np.uint8))

    def test_muted_tablecloth_cells_are_unknown(self):
        tablecloth_cells = (
            TerrainFeatures(
                np.array([0.0, 0.001, 0.448, 0.653, 0.137]),
                136.0, 52.0, 33.1, 0.303, 0.231, 0.027, 56.0, 139.0,
            ),
            TerrainFeatures(
                np.array([0.0, 0.032, 0.0, 0.971, 0.011]),
                None, None, 24.5, 0.356, 0.122, 0.0, 56.0, 178.0,
            ),
        )

        for features in tablecloth_cells:
            with self.subTest(features=features):
                self.assertEqual(self.detector._classify_terrain(features, None)[0], "Unknown")

    def test_valid_low_saturation_forest_is_not_unknown(self):
        forest = TerrainFeatures(
            np.array([0.02, 0.0, 0.94, 0.08, 0.02]),
            115.0, 61.0, 29.9, 0.167, 0.089, 0.04, 60.0, 113.0,
        )

        self.assertEqual(self.detector._classify_terrain(forest, None)[0], "Forest")

    def test_bright_wood_table_background_is_classified_unknown(self):
        wood_background = TerrainFeatures(
            np.array([0.0, 0.002, 0.0, 0.995, 0.009]),
            255.0, 35.0, 36.0, 0.365, 0.063, 0.002, 45.0, 220.0,
        )

        self.assertEqual(self.detector._classify_terrain(wood_background, None)[0], "Unknown")

    def test_directional_wood_is_classified_unknown(self):
        wood_background = TerrainFeatures(
            np.array([0.0, 0.214, 0.0, 0.544, 0.268]),
            None, None, 40.0, 0.309, 0.283, 0.155, 142.0, 162.0,
        )

        self.assertEqual(self.detector._classify_terrain(wood_background, None)[0], "Unknown")

    @patch.object(SquareDetector, "_find_start_square", return_value=(0, 1.0))
    @patch.object(SquareDetector, "_find_crowns", return_value=[[0] * 5 for _ in range(5)])
    def test_analyze_image_classifies_each_non_start_cell_once(self, *_):
        with patch.object(
            self.detector,
            "_classify_terrain",
            wraps=self.detector._classify_terrain,
        ) as classify:
            results = self.detector.analyze_image("test")

        self.assertEqual(classify.call_count, 24)
        self.assertEqual(results[0].position, Position(1, 1))
        self.assertTrue(results[0].is_start)
        self.assertFalse(results[0].is_empty)
        self.assertTrue(all(result.is_empty for result in results[1:]))

    def test_sample_images_have_expected_unknown_cells(self):
        samples_dir = Path(__file__).parent.parent / "data" / "samples" / "boards" / "5x5"

        for filename, expected in EXPECTED_UNKNOWN_CELLS.items():
            with self.subTest(image=filename):
                source = samples_dir / filename
                rectifier = KingdomRectifier(5, read_image(source))
                rectifier.detect_kingdom(source)
                detector = SquareDetector(5, rectifier.rectify())
                features = [
                    detector._terrain_features(detector._cell_crop(row, column))
                    for row in range(5)
                    for column in range(5)
                ]
                green_threshold = detector._green_split_threshold(features)
                actual = {
                    (index // 5 + 1, index % 5 + 1)
                    for index, feature in enumerate(features)
                    if detector._classify_terrain(feature, green_threshold)[0] == "Unknown"
                }

                self.assertEqual(actual, expected)


class CrownCountTests(unittest.TestCase):
    def setUp(self):
        self.detector = SquareDetector(5, np.zeros((1000, 1000, 3), dtype=np.uint8))

    @patch.object(SquareDetector, "_crown_templates", return_value=([], []))
    def test_find_crowns_returns_zero_grid_without_templates(self, *_):
        np.testing.assert_array_equal(
            self.detector._find_crowns(),
            np.zeros((5, 5), dtype=int),
        )

    def test_sample_images_have_expected_crown_counts(self):
        samples_dir = Path(__file__).parent.parent / "data" / "samples" / "boards" / "5x5"

        for filename, expected in EXPECTED_CROWN_COUNTS.items():
            with self.subTest(image=filename):
                source = samples_dir / filename
                rectifier = KingdomRectifier(5, read_image(source))
                rectifier.detect_kingdom(source)
                detector = SquareDetector(5, rectifier.rectify())

                np.testing.assert_array_equal(
                    detector._find_crowns(),
                    np.asarray(expected, dtype=int),
                )


if __name__ == "__main__":
    unittest.main()
