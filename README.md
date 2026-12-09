# Kingdomino scorer prototype

The current image-processing step locates a kingdom in a photo and corrects its perspective. It does not yet identify terrain, crowns, or calculate scores.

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
