The CellMatchResults returned to analyze_image can be validated as a whole.

Each TemplateMatch selected is half of a domino. There are 48 dominos and are identified as the number that follows the "square" in the template filename. After the domino_number in filename is "a" or "b" indicating the left or right side of that domino. As the terrains are played two squares at a time, there will the same number of "a" squares and "b" squares. The domino cannot be in two places on the same board. The same domino_number should only be present in exactly zero or two squares that are adjacent. Also, the two halves of the domino have the same rotation.

For example

- With both having 0 deg CCW, the "b" tile will be in the same row as the "a" tile with column+1.
- With both having 90 deg CCW, the "b" tile will be in the same column as the "a" tile with row-1.
- With both having 180 deg CCW, the "b" tile will be in the same row as the "a" tile with column-1.
- With both having 270 deg CCW, the "b" tile will be in the same column as the "a" tile with row+1.

Add validation to analyze_image for these best results. Since **many** template squares look almost identical, it is acceptable if the file chosen has the same terrain and crown count based on this domino validation.
