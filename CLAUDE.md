# CLAUDE.md

Shopad: an MNIST-style dataset of handwritten Persian digits (۰–۹). This repo holds the preprocessing code that turns scanned paper templates into 28x28 images; the finished dataset is published on Hugging Face.

## Layout

- `main.py`: the whole pipeline in one script, with no package or CLI.
- `assets/raw_template.pdf`: the blank template people print and fill in.
- `assets/example_filled_template.jpg`: a sample filled scan, useful for testing.
- `shopad_raw_scans/` (gitignored): input scans go here.
- `processed/{0..9}/` (gitignored): output PNGs, named `<scan-stem>_r<row>.png`. Re-running a scan overwrites its own files, so output is idempotent.

## Template format

The page has a 10x10 grid with column headers 0–9 printed above it, and Persian instructions below. Each column holds 10 handwritten copies of the digit in its header, so **the label comes from the column index** (`label = str(c)` in `process_one_image`). The cells contain no printed text.

## Running

```bash
pip install -r requirements.txt
mkdir -p shopad_raw_scans && cp assets/example_filled_template.jpg shopad_raw_scans/
python main.py
```

There are no tests and no linter config. The usual check is to run on the example scan and look at the 28x28 outputs.

## Pipeline (`main.py`)

1. `process_one_image`: Otsu threshold, then take the largest external contour (larger than `MIN_GRID_DIM`) as the grid. A perspective warp (`four_point_transform` / `order_points`) straightens it, and the result is resized to `GRID_TARGET`² (1000x1000).
2. `extract_cells_from_grid`: morphological line detection (`find_grid_by_morphology`) finds the grid-line intersections, and `sort_points_grid` arranges them into an 11x11 lattice of points. If that fails, it falls back to splitting the image into a uniform 10x10 grid.
3. `normalize_and_center`: trims `BORDER_PIXELS` (the only place this happens) and crops `LEFT_CROP_PERCENT` from the left (0 by default). It then applies Otsu (inverted) and an opening, drops connected components that touch the border or have area ≤ 30, and keeps the largest contour. That contour is scaled into a 20x20 box and centered on a 28x28 canvas (white digit on black, like MNIST).
4. The output goes to `processed/<label>/<scan-stem>_r<row>.png`. `process_one_image` returns per-label counts, and `main` adds them up.

The tunable constants are at the top of `main.py`.

## Known quirks / gotchas

- `glob("*.*")` picks up every file in the input folder. Non-images (e.g. PDFs) fail `cv2.imread` and are skipped.
- Errors are caught per file in `main`, so one bad scan doesn't stop the run, but the message is short. Look for `Error processing` in the output.
- Very small digits get scaled up to the 20px box and can look bold or blobby (e.g. a tiny ۰).
- `extract_cells_from_grid` has the uniform-split fallback copied twice.
- The README still contains a `[PLACE_HOLDER]` where the writers' attribution should go.
