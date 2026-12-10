# Project Purpose

Kingdomino is a board game where each player places dominos on a 5x5 grid.
"The Mighty Duel" variant of the game can be in a 7x7 grid.

A PDF with the directions on how to play is found in the [Instructions](Kingdomino_Rules_US_2nd_Edition.pdf) file.

I want to write a Python or Java program that aids in the calculation of a player's points as documented in the "End of Game" section of
the pdf.

This program will **not** be used during the actual play of the game, only the scoring of each player's kingdom.

The input to program will be a photo of the kingdom uploaded by the player after the game is over. It will report the score back to the player.
For now assume this is a command line tool that will print the computation results. A more complete user interface is beyond the scope of this project.

## Relevant information from the instructions

### Descriptions of squares

Reiterating the relevant information found in the instructions:

Each of the dominos has two squares that each have one of six terrains:
- Forest, primarily dark green
- Field, primarily yellow
- Water, primarily blue
- Meadows, primarily light green
- Swamp, primarily light brown
- Mountain, primarily dark brown

There are only 48 dominos in the game, so there only 96 possible squares and the terrain coloring of each square should be obvious from the background hue. Some of the terrain squares also have other artifacts on the square, like houses, that do not contribute to the scoring.

Some of these terrain squares have one to three yellow crown images on the edge of the square.

Each player will have a single "starting square" on their board that does not contribute to the score.

It is possible that a completed grid will have one or more squares missing.

Scoring of the game is based on the relative placement of the squares and which squares have crown image(s).

## Program description

I will need an open source software library, or multiple libraries if necessary, that can do image pattern matching:
- Detect the position of a square 5x5 (or 7x7) grid within an image.
- Perform perspective correction of the grid, if necessary for further processing, if the picture was taken at an angle.
- With some sort of image color matching process, determine the relative position, terrain type, and crown count of each square.
- Determine which square in the grid is the special single starting square and not part a terrain domino.

If necessary I can provide images for each of the possible squares for matching purposes, although the orientation of the square in the grid may have the image rotated 90, 180, ot 270 degrees.

I wrote a [Java program](https://github.com/KenHuffman/kingdomino/blob/master/src/main/java/com/huffmancoding/kingdomino/KingdomScorer.java) that does the scoring. This can be used or translated to Python if necessary. The code uses the term "Landscape" for terrain. Do not modify this repo. This will be a separate repo that I will push at a later time.

### Research for program

What libraries are available for Python and/or Java that can provide these types of image detection? Is torchvision relevant?

Before spending tokens with actual development, please document the approach taken and open source libraries used.
