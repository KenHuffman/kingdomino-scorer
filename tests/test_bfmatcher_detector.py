import unittest
from unittest.mock import patch

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from square_detector import SquareDetector
from bfmatcher_detector import BFMatcherSquareDetector, CellMatchResult
from detect_squares import Position, SquareResult, TerrainType
from terrain_templatelibrary import TerrainTemplateLibrary
from terrain_templatelibrary import TemplateMatch
from template_validation import (
    apply_template_validation,
    get_invalid_domino_positions,
    validate_template_matches,
)
from tests.test_expected_results import EXPECTED_UNKNOWN_CELLS, EXPECTED_TERRAINS, EXPECTED_CROWN_COUNTS
from rectify_kingdom import PIXELS_PER_SQUARE, KingdomRectifier, read_alpha_image, read_image

class BFMatcherTemplateTests(unittest.TestCase):
    def setUp(self):
        TerrainTemplateLibrary.clear()

    def test_valid_domino_template_pair_is_accepted(self):
        matches = {
            Position(1, 1): TemplateMatch("square7a-field.png", 0),
            Position(1, 2): TemplateMatch("square7b-meadow.png", 0),
        }

        self.assertTrue(validate_template_matches(matches, 5))

    def test_domino_template_validation_requires_adjacent_matching_rotation(self):
        matches = {
            Position(2, 1): TemplateMatch("square7a-field.png", 90),
            Position(1, 1): TemplateMatch("square7b-meadow.png", 90),
        }

        self.assertTrue(validate_template_matches(matches, 5))

        mismatched = {
            Position(1, 1): TemplateMatch("square7a-field.png", 0),
            Position(2, 2): TemplateMatch("square7b-meadow.png", 0),
        }
        self.assertFalse(validate_template_matches(mismatched, 5))
        reasons = get_invalid_domino_positions(mismatched, 5)
        self.assertEqual(
            reasons,
            {
                Position(1, 1): (
                    "Domino 7 halves are not adjacent for rotation 0; "
                    "expected b at (1,2), found (2,2)"
                ),
                Position(2, 2): (
                    "Domino 7 halves are not adjacent for rotation 0; "
                    "expected b at (1,2), found (2,2)"
                ),
            },
        )

    def test_domino_validation_rejects_duplicate_or_unpaired_squares(self):
        unpaired = {
            Position(1, 1): TemplateMatch("square8a-field.png", 0),
        }
        self.assertFalse(validate_template_matches(unpaired, 5))

        duplicate = {
            Position(1, 1): TemplateMatch("square8a-field.png", 0),
            Position(1, 2): TemplateMatch("square8b-meadow.png", 0),
            Position(2, 2): TemplateMatch("square8a-forest.png", 0),
        }
        self.assertFalse(validate_template_matches(duplicate, 5))

    def test_apply_domino_validation_marks_invalid_squares_empty(self):
        matches = {
            Position(1, 1): TemplateMatch("square9a-field.png", 0),
        }
        results = [
            SquareResult(
                Position(1, 1),
                TerrainType.FIELD,
                1,
                False,
                False,
            ),
        ]

        apply_template_validation(matches, results, 5)

        self.assertNotIn(Position(1, 1), matches)
        self.assertTrue(results[0].is_empty)
        self.assertEqual(results[0].terrain, TerrainType.EMPTY)
        self.assertEqual(results[0].crowns, 0)

    def test_analyze_image_logs_invalid_domino_squares(self):
        detector = BFMatcherSquareDetector(
            2,
            np.zeros((240, 240, 3), dtype=np.uint8),
        )
        match = CellMatchResult(
            TerrainType.FIELD,
            0,
            0.5,
            0.5,
            TemplateMatch("square9a-field.png", 0),
        )

        with (
            patch.object(detector, "_find_castle", return_value=(None, 0.0)),
            patch.object(detector, "_match_cell", return_value=match),
            self.assertLogs("bfmatcher_detector", level="WARNING") as logs,
        ):
            detector.analyze_image("test")

        self.assertTrue(
            any(
                "Invalid domino template square at (1,1)" in message
                for message in logs.output
            )
        )

    def test_bfmatcher_classifies_sample_terrain_crowns_and_empty_cells_exactly(
        self,
    ):
        samples_dir = Path(__file__).parent.parent / "data" / "samples" / "boards" / "5x5"

        sample_images = set(EXPECTED_TERRAINS)
        self.assertEqual(sample_images, set(EXPECTED_CROWN_COUNTS))
        self.assertEqual(sample_images, set(EXPECTED_UNKNOWN_CELLS))

        crown_regression_positions = {
            "IMG_1420.JPG": Position(3, 2),
            "IMG_1454.JPG": Position(3, 5),
        }
        expected_template_matches = {
            "IMG_1420.JPG": (
                Position(2, 5),
                "square9a-water.png",
            ),
        }

        for filename, expected in EXPECTED_TERRAINS.items():
            with self.subTest(image=filename):
                source = samples_dir / filename
                rectifier = KingdomRectifier(5, read_image(source))
                rectifier.detect_kingdom(source)
                detector = BFMatcherSquareDetector(5, rectifier.rectify())
                results = detector.analyze_image(filename)
                expected_crowns = EXPECTED_CROWN_COUNTS[filename]
                expected_empty = EXPECTED_UNKNOWN_CELLS[filename]

                self.assertEqual(len(results), 25)

                if filename in crown_regression_positions:
                    position = crown_regression_positions[filename]
                    self.assertIn(position, detector.template_matches)
                    result = results[
                        (position.row - 1) * 5 + position.column - 1
                    ]
                    self.assertEqual(
                        result.crowns,
                        expected_crowns[position.row - 1][position.column - 1],
                    )

                if filename in expected_template_matches:
                    position, template_filename = expected_template_matches[filename]
                    self.assertEqual(
                        detector.template_matches[position].template_filename,
                        template_filename,
                    )
                    result = results[
                        (position.row - 1) * 5 + position.column - 1
                    ]
                    self.assertEqual(
                        result.crowns,
                        expected_crowns[position.row - 1][position.column - 1],
                    )

                for row in range(5):
                    for column in range(5):
                        result = results[row * 5 + column]
                        self.assertEqual(
                            str(result.terrain),
                            expected[row][column],
                            (
                                f"Wrong terrain at ({row + 1},{column + 1}) "
                                f"in {filename}"
                            ),
                        )
                        self.assertEqual(
                            result.crowns,
                            expected_crowns[row][column],
                            (
                                f"Wrong crown count at ({row + 1},{column + 1}) "
                                f"in {filename}"
                            ),
                        )

                predicted_empty = {
                    (result.position.row, result.position.column)
                    for result in results
                    if result.is_empty
                }
                self.assertEqual(
                    predicted_empty,
                    expected_empty,
                    f"Incorrect empty-cell coordinates in {filename}",
                )

    def test_bfmatcher_directly_implements_square_detector_interface(self):
        self.assertIn(SquareDetector, BFMatcherSquareDetector.__bases__)
        self.assertEqual(SquareDetector.__module__, "square_detector")

    def test_template_library_caches_prepared_templates(self):
        orb = cv2.ORB_create()
        first = TerrainTemplateLibrary.prepared_templates(
            Path("assets/templates"),
            orb,
            PIXELS_PER_SQUARE,
        )
        second = TerrainTemplateLibrary.prepared_templates(
            Path("assets/templates"),
            orb,
            PIXELS_PER_SQUARE,
        )

        self.assertIs(first, second)
        self.assertEqual(len(first), 96)
        self.assertTrue(first[0].template_filename.endswith(".png"))
        self.assertIsInstance(first[0].terrain_name, str)
        self.assertIsInstance(first[0].crown_count, int)
        self.assertTrue(first[0].orb_descriptors_by_rotation)
        self.assertIn(
            first[0].orb_descriptors_by_rotation[0].rotation_degrees,
            {0, 90, 180, 270},
        )
        self.assertEqual(first[0].dominant_hsv_color.shape, (3,))

    def test_dominant_hue_similarity_handles_hue_wraparound(self):
        detector = BFMatcherSquareDetector(
            1,
            np.zeros((240, 240, 3), dtype=np.uint8),
        )

        similarity = detector._dominant_color_similarity(
            np.array([5, 160, 192], dtype=np.float32),
            np.array([175, 160, 192], dtype=np.float32),
        )

        self.assertAlmostEqual(similarity, 1 - (10.0 / 90.0) / 1.5)

    def test_template_library_rejects_invalid_filename(self):
        with TemporaryDirectory() as directory:
            template_dir = Path(directory)
            cv2.imwrite(
                str(template_dir / "square1a-unknown.png"),
                np.zeros((240, 240, 3), dtype=np.uint8),
            )
            orb = cv2.ORB_create()

            with self.assertRaisesRegex(ValueError, "Invalid square template filename"):
                TerrainTemplateLibrary.prepared_templates(
                    template_dir,
                    orb,
                    240,
                )

    def test_low_confidence_match_is_empty(self):
        detector = BFMatcherSquareDetector(
            1,
            np.zeros((240, 240, 3), dtype=np.uint8),
        )
        with patch.object(
            detector,
            "_match_cell",
            return_value=CellMatchResult(TerrainType.FIELD, 1, 0.005, 0.5, None),
        ):
            results = detector.analyze_image("test")

        self.assertEqual(results[0].terrain, TerrainType.EMPTY)
        self.assertTrue(results[0].is_empty)
        self.assertEqual(results[0].crowns, 0)


if __name__ == "__main__":
    unittest.main()
