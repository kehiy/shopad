"""
Full pipeline to extract 10x10 handwritten digit cells from scanned
filled templates in folder `shopad_raw_scans/` and save normalized
28x28 images to processed/{0..9}/.

Drop-in script. Tune the constants below if needed for your specific
template. A per-scan quality report is written to processed/report.csv.
"""

import csv
import cv2
import numpy as np
import os
from glob import glob

# --- Parameters (tune if necessary) ---
RAW_DIR = "shopad_raw_scans"
OUT_DIR = "processed"
GRID_TARGET = 1000               # warp grid to GRID_TARGET x GRID_TARGET
EXPECTED_CELLS = 10
MIN_GRID_DIM = 200               # ignore contours smaller than this
LINE_BAND = 10                   # erase grid-line pixels within this many px of each detected line
BORDER_PIXELS = 6                # inner trim from each cell after slicing (removes thin grid line)
MAX_INK_LEVEL = 100              # a cell is blank unless some pixel is darker than this (0=black, 255=white).
                                 # Pen ink measures 0-90; correction-fluid smudges measure 112+.
MIN_COMPONENT_AREA = 30          # ink blobs smaller than this (px) are dust
MIN_COMPONENT_FRAC = 0.1         # ink blobs smaller than this fraction of the biggest blob are dust
FINAL_SIZE = 28                  # output image size (MNIST: 28)
INNER_SIZE = 20                  # digits fit in this box inside the output (MNIST: 20)
KEEP_RELATIVE_SIZE = True        # True: digits smaller than the writer's typical digit stay smaller
                                 # (keeps the small dot of ۰ small). False: every digit fills 20px like MNIST.
# -------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
for lbl in range(10):
    os.makedirs(f"{OUT_DIR}/{lbl}", exist_ok=True)

def four_point_transform(image, pts):
    """Warp image to rectangle based on 4 corner points (tl,tr,br,bl)."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype = "float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]    # tl
    rect[2] = pts[np.argmax(s)]    # br
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # tr
    rect[3] = pts[np.argmax(diff)] # bl
    return rect

def find_and_warp_grid(img):
    """
    Find the grid's outer border (largest contour) and warp it to a
    straight, top-down GRID_TARGET x GRID_TARGET grayscale image.
    Returns None if no grid-sized contour is found.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(255 - bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    page_cnt = None
    max_area = 0
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h
        if area > max_area and w > MIN_GRID_DIM and h > MIN_GRID_DIM:
            max_area = area
            page_cnt = c
    if page_cnt is None:
        return None

    peri = cv2.arcLength(page_cnt, True)
    approx = cv2.approxPolyDP(page_cnt, 0.02 * peri, True)
    if len(approx) == 4:
        pts = approx.reshape(4,2).astype(np.float32)
    else:
        pts = np.intp(cv2.boxPoints(cv2.minAreaRect(page_cnt))).astype(np.float32)

    warped_gray = cv2.cvtColor(four_point_transform(img, pts), cv2.COLOR_BGR2GRAY)
    return cv2.resize(warped_gray, (GRID_TARGET, GRID_TARGET), interpolation=cv2.INTER_AREA)

def grid_line_masks(gray):
    """
    Return (horizontal, vertical) binary masks containing only long
    straight ink runs, i.e. the grid lines. A morphological opening with a
    kernel 80% of a cell long removes everything shorter, including digits.
    """
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    length = int(gray.shape[1] / EXPECTED_CELLS * 0.8)
    horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    vertical = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    return horizontal, vertical

def pick_line_positions(profile):
    """
    `profile` is the amount of line ink at each position along one axis.
    Expected lines are evenly spaced; for each one, take the strongest
    position within 40% of a cell of where it should be. Returns
    (positions, number of lines not found, which fall back to the guess).
    """
    n = EXPECTED_CELLS + 1
    step = (len(profile) - 1) / (n - 1)
    window = int(step * 0.4)
    positions, missing = [], 0
    for i in range(n):
        guess = int(round(i * step))
        lo, hi = max(0, guess - window), min(len(profile), guess + window + 1)
        segment = profile[lo:hi]
        if segment.max() == 0:
            positions.append(guess)
            missing += 1
        else:
            positions.append(lo + int(np.argmax(segment)))
    return positions, missing

def extract_cells(warped_gray):
    """
    Locate the 11 horizontal and 11 vertical grid lines, erase them, and
    cut the 100 cells between them. Returns (cells, missing_lines) where
    cells is a list of (row, col, cell_image) in row-major order.
    """
    horizontal, vertical = grid_line_masks(warped_gray)
    ys, missing_y = pick_line_positions(horizontal.sum(axis=1))
    xs, missing_x = pick_line_positions(vertical.sum(axis=0))

    # Paint line pixels white, but only near detected lines so digit
    # strokes inside cells are never touched.
    near_lines = np.zeros_like(horizontal)
    for y in ys:
        near_lines[max(0, y - LINE_BAND):y + LINE_BAND + 1, :] = 255
    for x in xs:
        near_lines[:, max(0, x - LINE_BAND):x + LINE_BAND + 1] = 255
    line_pixels = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3,3), np.uint8))
    clean = warped_gray.copy()
    clean[cv2.bitwise_and(line_pixels, near_lines) > 0] = 255

    cells = []
    for r in range(EXPECTED_CELLS):
        for c in range(EXPECTED_CELLS):
            y1, y2 = ys[r] + BORDER_PIXELS, ys[r+1] - BORDER_PIXELS
            x1, x2 = xs[c] + BORDER_PIXELS, xs[c+1] - BORDER_PIXELS
            cells.append((r, c, clean[y1:y2, x1:x2]))
    return cells, missing_x + missing_y

def extract_digit(cell):
    """
    Return a tight binary crop of the digit in a grayscale cell (ink = 255),
    or None if the cell is blank.
    - Otsu threshold (inverted, so ink is white)
    - opening removes single-pixel specks
    - keep every ink blob that isn't dust, so digits drawn in several
      strokes stay whole
    """
    if cell.size == 0:
        return None
    cell = cv2.GaussianBlur(cell, (3,3), 0)
    if cell.min() > MAX_INK_LEVEL:
        return None

    _, th = cv2.threshold(cell, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2,2)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    if num_labels <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(MIN_COMPONENT_AREA, MIN_COMPONENT_FRAC * areas.max())
    keep = [lab for lab in range(1, num_labels) if stats[lab, cv2.CC_STAT_AREA] >= min_area]
    if not keep:
        return None

    digit = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(digit)
    return digit[y:y+h, x:x+w]

def render_digit(digit, ref_size):
    """
    Turn a binary digit crop into a FINAL_SIZE x FINAL_SIZE MNIST-style
    image: white digit on black, longest side at most INNER_SIZE, centered
    by center of mass (as MNIST does).

    ref_size is the writer's typical digit size in px. With
    KEEP_RELATIVE_SIZE, digits smaller than that are scaled by the same
    factor as a typical digit instead of being blown up to INNER_SIZE.
    """
    h, w = digit.shape
    scale = INNER_SIZE / max(h, w)
    if KEEP_RELATIVE_SIZE and ref_size:
        scale = min(scale, INNER_SIZE / ref_size)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit_rs = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    m = cv2.moments(digit_rs)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = new_w / 2, new_h / 2
    x_offset = int(np.clip(round(FINAL_SIZE / 2 - cx), 0, FINAL_SIZE - new_w))
    y_offset = int(np.clip(round(FINAL_SIZE / 2 - cy), 0, FINAL_SIZE - new_h))

    canvas = np.zeros((FINAL_SIZE, FINAL_SIZE), dtype=np.uint8)
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit_rs
    return canvas

def process_one_image(path):
    """
    Extract all cells from one scan and write them to OUT_DIR.
    Returns a report dict: scan, per-label counts, blank cells, missing lines.
    """
    print("Processing:", path)
    stem = os.path.splitext(os.path.basename(path))[0]
    report = {"scan": stem, "counts": {}, "blank": [], "missing_lines": 0, "error": ""}

    img = cv2.imread(path)
    if img is None:
        report["error"] = "unreadable"
        return report
    warped_gray = find_and_warp_grid(img)
    if warped_gray is None:
        report["error"] = "grid not found"
        return report

    cells, report["missing_lines"] = extract_cells(warped_gray)
    digits = [(r, c, extract_digit(cell)) for r, c, cell in cells]

    # The writer's typical digit size: median over columns 1-9. Column 0
    # is left out because ۰ is the small digit whose size we want to keep.
    sizes = [max(d.shape) for r, c, d in digits if d is not None and c != 0]
    ref_size = float(np.median(sizes)) if sizes else None

    # Name outputs after the source scan and row so re-running is idempotent
    # (same scan -> same filenames) and every image can be traced back.
    for r, c, digit in digits:
        label = str(c)
        filename = f"{OUT_DIR}/{label}/{stem}_r{r:02}.png"
        if digit is None:
            report["blank"].append(f"r{r}c{c}")
            if os.path.exists(filename):
                os.remove(filename)
            continue
        cv2.imwrite(filename, render_digit(digit, ref_size))
        report["counts"][label] = report["counts"].get(label, 0) + 1
    return report

def main():
    paths = sorted(glob(os.path.join(RAW_DIR, "*.*")))
    if len(paths) == 0:
        print("No files found in", RAW_DIR)
        return
    reports = []
    for p in paths:
        try:
            reports.append(process_one_image(p))
        except Exception as e:
            stem = os.path.splitext(os.path.basename(p))[0]
            reports.append({"scan": stem, "counts": {}, "blank": [], "missing_lines": 0, "error": str(e)})

    with open(f"{OUT_DIR}/report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scan", "images", "blank_cells", "missing_lines", "error"])
        for rep in reports:
            writer.writerow([rep["scan"], sum(rep["counts"].values()), " ".join(rep["blank"]),
                             rep["missing_lines"], rep["error"]])

    totals = {str(k): 0 for k in range(10)}
    for rep in reports:
        for label, n in rep["counts"].items():
            totals[label] += n

    print("Done. Totals:")
    for k in sorted(totals.keys()):
        print(k, totals[k])
    problems = [rep for rep in reports if rep["error"] or rep["blank"] or rep["missing_lines"]]
    print(f"{len(problems)} of {len(reports)} scans need a look (see {OUT_DIR}/report.csv):")
    for rep in problems:
        print(f"  {rep['scan']}: error={rep['error'] or '-'} blank={' '.join(rep['blank']) or '-'} "
              f"missing_lines={rep['missing_lines']}")

if __name__ == "__main__":
    main()
