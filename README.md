# Shopad

Shopad is a collection of isolated handwritten Persian digits (۰–۹). Release v0.1 contains 16,318 grayscale crops from 164 paper sheets. Each image is 28 × 28 pixels, with light ink on a dark background. Each record includes its digit label, source sheet ID and zero-based row. The [dataset card](https://huggingface.co/datasets/kehiy/shopad) describes the extraction method and class counts.

## Load the dataset

Install `datasets` and `Pillow`, then load a pinned release.

```python
from datasets import load_dataset

ds = load_dataset("kehiy/shopad", revision="v0.1")
sample = ds["train"][0]
print(sample["image"].size, sample["label"], sample["scan_id"], sample["row"])
```

The training set has 13,318 images from 134 sheets. The test set has 3,000 images from 30 other sheets. Group validation examples by sheet within the training set. Writer identity is unavailable in the public records.

## Rebuild or update

1. Install the [requirements](requirements.txt) into a Python environment. Run the scripts from the repository root.
2. Keep the complete collection in `shopad_raw_scans/`. Give each new sheet a unique, permanent filename stem. Keep one image per sheet. For a replacement collection, retain a copy of the input archive and check that every intended sheet is present.
3. Clear the generated `processed/` directory before a full rebuild so removed sheets leave no stale crops. Run `python3 main.py`. Check `processed/report.csv` for blank cells, missing lines and read errors. Compare crops from new sheets with their source grids, especially ambiguous digits, clipped strokes and nearly blank cells.
4. Choose a new release tag. For example, run `python3 build_dataset.py --tag v0.2`, then `python3 validate_release.py`. The validator checks source coverage, cell identities, image decoding, split assignment and byte agreement with the processed PNGs. Run `python3 baseline.py` to measure the new release.
5. Remove the previous release DOI and update the version and URL in `CITATION.cff` and update the release notes with additions, removals, label corrections and counts. Keep collection and attribution information current in `card_template.md`. Sign in with a Hugging Face account with write access, then run `python3 build_dataset.py --push kehiy/shopad --tag v0.2` with the chosen tag. This rebuilds, validates, uploads the dataset card, license and Parquet files, and tags the uploaded commit.
6. Load the new tag with the example above. Compare its split sizes with the local build and record the tag, Hub commit and preprocessing revision with reported results. Existing sheet IDs keep their split when more sheets are added.

## Release v0.1

The pipeline omitted 82 cells on six sheets. Every sheet had a detected grid. A nearest-class-mean classifier trained on the supplied training split classified 2,412 of 3,000 test images correctly (80.40%). Run [the baseline](baseline.py) for the confusion matrix and recall by digit.

## Citation and reuse

Cite Kayhan Sepanta, *Shopad: handwritten Persian digits*, release v0.1, with DOI [10.57967/hf/12368](https://doi.org/10.57967/hf/12368) and the [versioned dataset URL](https://huggingface.co/datasets/kehiy/shopad/tree/v0.1). Machine-readable author, ORCID and release metadata are in [CITATION.cff](CITATION.cff). Include the revision when reporting an experiment. The code and dataset use the [MIT license](LICENSE). Report sample issues with the release, scan ID, row and label.

The [data paper guide](docs/data-paper.md) lists the evidence available for a manuscript and the collection details still needed.

For a citable snapshot, generate a DOI from the dataset settings after the release files are public. Use the credited creators for that version. A later release can credit additional contributors and receive a new version DOI. Include the issued DOI in the dataset card and citation file. [Hugging Face DOI instructions](https://huggingface.co/docs/hub/doi)
