# Project details

## Possible squares in the game

There are only 96 possible squares in the game. There are images for each in the `assets/templates` directory with names matching the filename pattern `square{nn}{a|b}_{TerrainType}[_{CrownCount}].png`. For example `square7a_water_3.png` or `square23b_field.png` These images have size 240x240px (PIXELS_PER_SQUARE x PIXELS_PER_SQUARE).

These files are cached in the TerrainTemplateLibrary class. It can be enhanced if necessary You can create a similar CastleTemplateLibrary class if necessary to load the Castle files.

These squares (and the Castle squares) could be present in the input image in any 0/90/180/270 degree rotation. The square should match regardless of its rotation. Upon a match, the TerrainType and crown count for the SquareResult can be determined from parsing the template filename. Some of the template image files are very similar and will have the same terrain type and crown count. If there are multiple template matches for a square, this is fine if all have the same terrain type and crown count.

Update test_detect_squares.py so it tests this new implementation and should pass with all expected values. Do **not** allow <100% correct matches to be considered success.

## Current implementations

### ColorDistSquareDetector

The ColorDistSquareDetector class in colordist_detector.py analyzes an image by color distribution. It does not use the terrain square files. Its implementation of the _terrain_features(), _green_split_threshold(), _classify_terrain() rely on many numerical threshold values. In the past, this code has needed to be reworked as new sample images have been tested. It is heavily dependent on the sample images and is likely to have inaccuracies with future images that it hasn't been trained on. The resulting code isn't robust.

### BFMatcherSquareDetector

The BFMatcherSquareDetector class in bfmatcher_detector.py does a combination of ORB image matching and histogram color analysis. The Black & White ORB matching logic incorrectly matches on templates with large image artifacts (like houses and windmills) that are present in the template file but on the source input cell. These shouldn't match if they don't have the same artifacts.

While the color histogram analysis does help with correcting this issue, this doesn't work for the possible empty squares that do not have have a known color distribution; it falsely matches with a random template file that looks nothing like empty background image.

### MatchTemplateSquareDetector

Research possible better solutions and create an implementation of the SquareDetector interface that will **accurately** match the terrain square including any artifacts that may be drawn on the terrain. Example artifacts are windmills, houses, mountains, boats, and especially crowns. These do not affect the scoring of the terrain, but will complicate terrain Both the input and template files will be photos from the same board pieces. Color matching is important because plain water, fields, and meadows look very similar in black and white. Empty squares should be squares that do not match any of 96 terrain or 4 castle template file images. The BFMatcherSquareDetector fails in this regard as it could not find a working threshold for empty square detection.
