# Project Purpose

The score_kingdom.py is a command line tool that processes an image file and
reports information on it.

There should be a similar program web_score_kingdom.py,
doing similar score_kingdom() logic through a web interface.

The user, through a web page, should be allowed to upload an image via
multipart/form-data, perform the score_kingdom() logic and be presented with the
return values of analyze_image() and score_board() calls in HTML format.

The command line tool takes optional arguments. The web form should present
these as HTML form fields during the file upload submission. The int grid-size
argument should be a radio field with possible values of 5 (default selection) or 7.
The bool arguments should be checkbox fields.

I would prefer to use the Flask framework unless there are compelling reasons
not to.

## Input web page

> This will score a completed Kingdomino board from a photo.
> Upload a photo showing all squares of the kingdom.
>
> For better terrain and crown detection, remove anything you've placed on the
> starting tile and avoid glare on the tiles in the photo if possible.
>
> Image of completed board: [        ] [Upload]
>
> Grid size: (*) 5x5  ( ) 7x7
>
> [ ] Score Harmony Variation: Players get 5 bonus points if their kingdom forms a complete grid and has no gaps.
>
> [ ] Score Middle Kingdom Variation: Players get 10 bonus points if their castle is centered in their kingdom’s grid.
>
> [Submit]

## Results web page

The output HTML should display the SquareResult list in a 5x5 or 7x7 HTML table with each SquareResult terrain type being an appropriate color.

The HTML td element should contain the number of crowns in the square or blank if there are no crowns.

Below the table should be the ScoreResult displayed in human readable format.
