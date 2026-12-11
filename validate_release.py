"""Check the release against the source inventory and per-cell processing report."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from build_dataset import split_for


def validate():
    raw = [p.stem for p in Path("shopad_raw_scans").glob("*.*")]
    with open("processed/report.csv", newline="") as stream:
        reports = list(csv.DictReader(stream))
    if not raw or len(set(raw)) != len(raw) or sorted(raw) != sorted(r["scan"] for r in reports):
        raise ValueError("The report must cover each unique source sheet exactly once")

    expected = set()
    for report in reports:
        if report["error"] or int(report["missing_lines"]):
            raise ValueError(f"Check the grid or input image for sheet {report['scan']}")
        blanks = report["blank_cells"].split()
        cells = {(report["scan"], r, c) for r in range(10) for c in range(10)
                 if f"r{r}c{c}" not in blanks}
        if len(cells) != int(report["images"]) or len(cells) + len(blanks) != 100:
            raise ValueError(f"Incomplete cell accounting for sheet {report['scan']}")
        expected.update(cells)

    seen = set()
    for split in ("train", "test"):
        path = Path(f"hf_dataset/data/{split}-00000-of-00001.parquet")
        table = pq.read_table(path)
        if not len(table):
            raise ValueError(f"Empty {split} split")
        for record in table.to_pylist():
            scan, row, label = record["scan_id"], record["row"], record["label"]
            key = scan, row, label
            if key not in expected or key in seen or split_for(scan) != split:
                raise ValueError(f"Unexpected record in {split}: {key}")
            seen.add(key)
            png = record["image"]["bytes"]
            source = Path(f"processed/{label}/{scan}_r{row:02}.png")
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            if (source.read_bytes() != png or image is None or image.shape != (28, 28)
                    or image.dtype != np.uint8 or not image.any()):
                raise ValueError(f"Invalid image: {key}")
    if expected != seen:
        raise ValueError(f"{len(expected - seen)} expected cells missing")
    print(f"Verified {len(seen)} crops across {len(raw)} sheets")


if __name__ == "__main__":
    validate()
