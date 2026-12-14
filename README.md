# Kingdomino scorer prototype

The image-processing prototype locates a kingdom in a photo, corrects its perspective, and reports a first-pass terrain, crown, and starting-square detection for each grid cell. It does not calculate scores.

## Setup

Install the OpenCV dependency with the Python environment you intend to use:

```powershell
python -m pip install -r requirements.txt
```

## Find kingdom image

From the project directory, process the sample 5×5 photos:

```powershell
python .\rectify_kingdom.py
```

The program writes an outline image and a perspective-corrected image for each successful detection under `outputs/rectified/`. To process another file or folder, pass its path. `--grid-size` defaults to `5` and can be set to `7` later.

```powershell
python .\rectify_kingdom.py path\to\photo.jpg --output outputs\rectified --grid-size 5
```

The outline image is the quickest way to check whether the kingdom was located correctly. When a kingdom has empty grid positions, the rectifier uses alignment with the remaining square edges to extend the inferred frame, so the corrected image can retain those gaps. The printed grid-evidence value is a diagnostic score, not a calibrated probability.

## Detect squares

Run the square detector on the generated rectified images. It writes machine-readable results to `outputs/detections.json`:

```powershell
python .\detect_squares.py
```

The JSON contains each board's filename and grid size, plus one record per square with its 1-based row and column, terrain estimate, crown count, starting-square flag, and evidence values. Vacant grid positions are labeled `Empty` and have zero crowns. To choose another output file or process a different rectified image or folder:

```powershell
python .\detect_squares.py path\to\rectified\photo.jpg --grid-size 5 --output outputs\photo-detections.json
```

## Score squares

Calculate the score and show each connected territory from the detection JSON:

```powershell
python .\score_squares.py
```

The scorer groups matching terrain squares that touch horizontally or vertically, then scores each territory as its square count multiplied by its crowns. Empty positions do not score and break connections. It also reports the size of the largest territory for the end-of-game tie-break. Enable optional end-of-game bonuses with either or both flags; pass a different detection JSON path as the first argument when needed:

```powershell
python .\score_squares.py --harmony-scoring --middle-scoring
python .\score_squares.py path\to\detections.json --harmony-scoring
```

Harmony adds 5 points for a complete, gap-free 5×5 or 7×7 grid. Middle Kingdom adds 10 points when the starting square is at the grid center. The output reports the territory score, each enabled bonus and its eligibility, and the total.

## Score a board through the web

Start the Flask web interface:

```powershell
python .\web_score_kingdom.py
```

Open `http://127.0.0.1:5000`, upload a board photo, choose 5×5 or 7×7,
and optionally enable the Harmony or Middle Kingdom variations. The results
page shows the detected grid, crowns, territories, bonuses, and total score.

Terrain labels use HSV color ranges, with saturation to reduce glare errors in forests and brightness variation, edge density, and dark-pixel share to distinguish mountains from more uniform swamps. Crown detection matches a crown image at four rotations and includes partial-crown examples for symbols clipped at tile edges. Starting-square detection compares ORB features against the example templates in `assets/templates/`. The evidence values help review the current heuristics; they are not calibrated probabilities. Squares that do not match a terrain palette are reported as `Unknown`.
