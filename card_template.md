---
license: mit
language:
- fa
pretty_name: Shopad
size_categories:
- 10K<n<100K
task_categories:
- image-classification
tags:
- mnist
- handwriting
- digits
- persian
- farsi
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: test
    path: data/test-*
dataset_info:
  features:
  - name: image
    dtype: image
  - name: label
    dtype:
      class_label:
        names:
          '0': '0'
          '1': '1'
          '2': '2'
          '3': '3'
          '4': '4'
          '5': '5'
          '6': '6'
          '7': '7'
          '8': '8'
          '9': '9'
  - name: scan_id
    dtype: string
  - name: row
    dtype: int32
  splits:
  - name: train
    num_bytes: {train_bytes}
    num_examples: {train_imgs}
  - name: test
    num_bytes: {test_bytes}
    num_examples: {test_imgs}
---

# Shopad: handwritten Persian digits

An MNIST-style dataset of handwritten Persian digits (۰–۹): 28×28 grayscale images, white digit on a black background.

**Version {version}: {total} images from {scans} handwritten sheets.** Data collection is ongoing, and new versions will add more sheets. Load an exact version with `revision="{version}"` to keep results reproducible.

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", revision="{version}")
```

## How it was made

Each contributor filled in a paper form with a 10×10 grid. Every column is labelled with one digit, and the contributor wrote that digit 10 times down the column. The sheets were scanned, and each cell was cut out and normalized by the open-source pipeline in the [Shopad repository](https://github.com/kehiy/shopad):

1. The grid is found on the scan, straightened, and its lines are located and erased.
2. In each cell, the ink is separated from the paper and specks of dust are dropped.
3. The digit is scaled to fit a 20×20 box and placed on a 28×28 canvas, centered by its center of mass, as in MNIST.

The label comes from the column a digit was written in, so no image was labelled by hand.

**Difference from MNIST: digit size is partly kept.** In Persian, ۰ is a small dot or ring, and its size is what tells it apart from ۵. So instead of enlarging every digit to fill the 20×20 box, digits smaller than the writer's typical digit keep their size relative to the writer's other digits. Typical and larger digits fill the box as in MNIST.

Empty cells, and cells a contributor whited out with correction fluid, are left out.

## Fields

| Field | Type | Description |
|---|---|---|
| `image` | image | 28×28 grayscale PNG |
| `label` | class label | the digit, 0–9 |
| `scan_id` | string | which sheet the image came from |
| `row` | int | row of the grid (0–9) the digit was written in |

## Splits

Splits are made **by sheet**: all images from one sheet are in the same split, so a model is tested on handwriting it has never seen. About {test_percent}% of sheets go to `test`. A sheet's split is decided by a hash of its `scan_id`, so it never moves between splits when new versions add more sheets.

| Split | Images | Sheets |
|---|---|---|
| train | {train_imgs} | {train_scans} |
| test | {test_imgs} | {test_scans} |

## Images per digit

| Label | Digit | Images |
|---|---|---|
{label_table}

## License

MIT.
