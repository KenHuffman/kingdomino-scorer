import unittest
from pathlib import Path

import numpy as np

from rectify_kingdom import KingdomRectifier, read_image


class DetectKingdomTests(unittest.TestCase):
    def test_includes_empty_upper_left_square_in_img_1453(self):
        source = Path(__file__).parent.parent / "data" / "samples" / "boards" / "5x5" / "IMG_1453.JPG"
        image = read_image(source)
        rectifier = KingdomRectifier(5, image)

        rectifier.detect_kingdom(source)

        top_left_x, top_left_y = rectifier.quad[0]
        self.assertGreater(top_left_x, 600)
        self.assertLess(top_left_x, 900)
        self.assertGreater(top_left_y, 200)
        self.assertLess(top_left_y, 450)

    def test_keeps_bottom_right_row_in_img_1433(self):
        source = Path(__file__).parent.parent / "data" / "samples" / "boards" / "5x5" / "IMG_1433.JPG"
        image = read_image(source)
        rectifier = KingdomRectifier(5, image)

        rectifier.detect_kingdom(source)
        first_detection = rectifier.quad.copy()
        rectifier.detect_kingdom(source)

        self.assertGreater(rectifier.quad[2][1], 4300)
        np.testing.assert_array_equal(first_detection, rectifier.quad)


if __name__ == "__main__":
    unittest.main()
