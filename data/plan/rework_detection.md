# Project details

The SquareDetector class in detect_squares.py analyzes an image for matching some expected content.

The implementation of the _terrain_features(), _green_split_threshold(), _classify_terrain() rely on many numerical values. In the past, this code has needed to be tweaked as new sample images have been added. The resulting code isn't robust.

The SquareDetector class should become an interface and this current implementation should become a class `ColorDistSquareDetector`.

Another implementation of that interface will be created later.
