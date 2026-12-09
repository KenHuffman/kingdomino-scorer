# Kingdomino scorer prototype

The image-processing prototype locates a kingdom in a photo, corrects its perspective, and reports a first-pass terrain, crown, and starting-square detection for each grid cell. It does not calculate scores.

## Setup

Install the OpenCV dependency with the Python environment you intend to use:

```powershell
python -m pip install -r requirements.txt
```

## Run

From the project directory, process the sample 5×5 photos:

```powershell
python .\rectify_kingdom.py
```

The program writes an outline image and a perspective-corrected image for each successful detection under `outputs/rectified/`. To process another file or folder, pass its path. `--grid-size` defaults to `5` and can be set to `7` later.

```powershell
python .\rectify_kingdom.py path\to\photo.jpg --output outputs\rectified --grid-size 5
```

The outline image is the quickest way to check whether the kingdom was located correctly. The printed grid-evidence value is a diagnostic score, not a calibrated probability.

## Detect squares

Run the square detector on the generated rectified images. It writes machine-readable results to `outputs/detections.json`:

```powershell
python .\detect_squares.py
```

The JSON contains each board's filename and grid size, plus one record per square with its 1-based row and column, terrain estimate, crown count, starting-square flag, and evidence values. To choose another output file or process a different rectified image or folder:

```powershell
python .\detect_squares.py path\to\rectified\photo.jpg --grid-size 5 --output outputs\photo-detections.json
```

Terrain labels use HSV color ranges, with saturation to reduce glare errors in forests and brightness variation, edge density, and dark-pixel share to distinguish mountains from more uniform swamps. Crown detection matches a crown image at four rotations and includes partial-crown examples for symbols clipped at tile edges. Starting-square detection compares ORB features against the example templates in `assets/templates/`. The evidence values help review the current heuristics; they are not calibrated probabilities. Squares that do not match a terrain palette are reported as `Unknown`.
