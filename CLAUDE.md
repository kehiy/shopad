# CLAUDE.md

Shopad: an MNIST-style dataset of handwritten Persian digits (۰–۹). This repo holds the preprocessing code that turns scanned paper templates into 28x28 images; the finished dataset is published on Hugging Face.

## Layout

- `main.py`: scans → 28x28 PNGs. A single script with no CLI.
- `build_dataset.py`: PNGs → `hf_dataset/` (parquet + dataset card). Pass `--push USER/REPO --tag vX.Y` to upload and tag a release.
- `card_template.md`: the Hugging Face dataset card. `build_dataset.py` fills in its `{placeholders}` with `str.format`, so a literal brace must be written as `{{`/`}}`.
- `assets/raw_template.pdf`: the blank template people print and fill in.
- `assets/example_filled_template.jpg`: a sample filled scan, useful for testing.
- `shopad_raw_scans/` (gitignored): input scans go here. They come from the user's Google Drive folder and are named by number, with gaps.
- `processed/{0..9}/` (gitignored): output PNGs, named `<scan-stem>_r<row>.png`, plus `processed/report.csv`. Re-running a scan overwrites its own files, so output is idempotent.
- `hf_dataset/` (gitignored): build output.

## Template format

The page has a 10x10 grid with column headers 0–9 printed above it, and Persian instructions below. Each column holds 10 handwritten copies of the digit in its header, so **the label comes from the column index** (`label = str(c)` in `process_one_image`). The cells contain no printed text. There are two template versions in the scans (different headers and instructions, and the grid fills a different share of the page); the pipeline handles both.

## Running

```bash
pip install -r requirements.txt
python main.py             # reads shopad_raw_scans/, writes processed/
python build_dataset.py    # writes hf_dataset/
```

There are no tests and no linter config. To check a change, run on all scans, then:
- read the "scans need a look" summary that `main.py` prints, or `processed/report.csv`
- view montages of the outputs, e.g. one scan's 10x10 output beside the original scan

The blank-cell count is a good regression signal: with the 160 scans as of 2026-11 it is 82, all of them cells whited out with correction fluid (scans 35, 36, 37, 40, 54, 89).

## Pipeline (`main.py`)

1. `find_and_warp_grid`: Otsu threshold, then take the largest external contour (larger than `MIN_GRID_DIM`) as the grid's outer border. A perspective warp (`four_point_transform` / `order_points`) straightens it, and the result is resized to `GRID_TARGET`² (1000x1000).
2. `extract_cells`: `grid_line_masks` keeps only long straight ink runs (an opening with a kernel 80% of a cell long). Summing those masks along each axis gives a profile, and `pick_line_positions` takes the strongest peak near each of the 11 expected positions. Line pixels within `LINE_BAND` of a detected line are painted white, then cells are cut between lines, inset by `BORDER_PIXELS`.
3. `extract_digit`: a cell is blank if no pixel is darker than `MAX_INK_LEVEL`. Pen ink measures 0–90 and correction-fluid smudges 112+. Otherwise: Otsu (inverted), a 2x2 opening, then keep every connected component that isn't dust (`MIN_COMPONENT_AREA`, `MIN_COMPONENT_FRAC` of the largest), and crop to their combined bounding box.
4. `render_digit`: scale so the longest side is at most `INNER_SIZE` (20) and center on `FINAL_SIZE` (28) by center of mass, as MNIST does. With `KEEP_RELATIVE_SIZE`, the scale is capped at what the writer's median digit (columns 1–9, computed per scan in `process_one_image`) gets, so a dot-sized ۰ stays small instead of becoming a blob that looks like ۵.
5. `process_one_image` writes `processed/<label>/<scan-stem>_r<row>.png`, deletes any stale file for a cell that is now blank, and returns a report. `main` writes `report.csv` and prints the totals and the scans with problems.

The tunable constants are at the top of `main.py`.

## Dataset (`build_dataset.py`)

- Columns: `image` (PNG), `label` (ClassLabel 0–9), `scan_id`, `row`.
- Splits are by scan (= by writer, assuming one person per sheet). `split_for` hashes the scan id, so a scan's split never changes as new scans are added. Never switch to a random per-image split: it leaks a writer's handwriting into test.
- Releases are tagged (`v0.1`, ...) so users can pin `revision=`.

## Known quirks / gotchas

- `glob("*.*")` picks up every file in the input folder. Non-images (e.g. PDFs) fail `cv2.imread` and show up as errors in the report.
- Strokes are thin (often ~1px at 28x28) compared with MNIST, because pens are thin compared with the cell. Don't add a median blur back: it erases 1px strokes, which is how ۱ and ۶ used to disappear.
- Use the release instructions in README.md and run validate_release.py before publishing.
