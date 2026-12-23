# Project details

The ColorDistSquareDetector class in detect_squares.py analyzes an image for matching some expected content. Its implementation of the _terrain_features(), _green_split_threshold(), _classify_terrain() rely on many numerical values. In the past, this code has needed to be tweaked as new sample images have been tested. The resulting code isn't robust.

There are only 96 possible squares in the game. I will create 96 files in the `assets/templates` directory with names matching the filename pattern `square{nn}{a|b}_{TerrainType}[_{CrownCount}].png`. For example `square7a_water_3.png` or `square23b_field.png` These images will have size PIXELS_PER_SQUARE x PIXELS_PER_SQUARE.

Create a BFMatcherSquareDetector implementation of the SquareDetector interface that will match on these square template images using the cv2.BFMatcher similar to way _find_castle matches on its own images. The square should match regardless of its rotation. Upon a match, the TerrainType and crown count for the SquareResult can be determined from parsing the original filename. Caching similar to CrownTemplateLibrary should be used for these new images. Unlike crowns, scaling factors should not be necessary for matching these squares because both the template and rectified images will both have 240x240px squares.

Update test_detect_squares.py so it test both ColorDistSquareDetector and BFMatcherSquareDetector with the same sample images.

Before implementation, sanity check that using BFMatcher is likely to work.
