# Project details

The ColorDistSquareDetector class in detect_squares.py analyzes an image for matching some expected content. Its implementation of the _terrain_features(), _green_split_threshold(), _classify_terrain() rely on many numerical values. In the past, this code has needed to be tweaked as new sample images have been tested. The resulting code isn't robust and we need an alternate implementation

There are only 96 possible squares in the game. There are images for each in the `assets/templates` directory with names matching the filename pattern `square{nn}{a|b}_{TerrainType}[_{CrownCount}].png`. For example `square7a_water_3.png` or `square23b_field.png` These images have size 240x240px (PIXELS_PER_SQUARE x PIXELS_PER_SQUARE).

Create a BFMatcherSquareDetector implementation of the SquareDetector interface that will match on these square template images using the cv2.BFMatcher similar to way _find_castle matches on its own images. It may make sense to do matching with colors as some fields, meadows, and water squares may be too similar in black and white.

The square should match regardless of its rotation. Upon a match, the TerrainType and crown count for the SquareResult can be determined from parsing the template filename. Some of the template image files are very similar and will have the same terrain type and crown count. If there are multiple template matches for a square, this is fine if all have the same terrain type and crown count.

Caching similar to CrownTemplateLibrary should be used for these square template images. Unlike crowns, scaling factors should not be necessary for matching these squares because both the template and rectified images will both have 240x240px squares.

Update test_detect_squares.py so it test both ColorDistSquareDetector and BFMatcherSquareDetector with the same sample images.
