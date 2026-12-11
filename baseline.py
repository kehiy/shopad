"""Evaluate nearest class means on the two packaged Shopad splits."""
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


def load(split):
    path = Path(f"hf_dataset/data/{split}-00000-of-00001.parquet")
    records = pq.read_table(path, columns=["image", "label"]).to_pylist()
    images = [cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), 0) for r in records]
    return np.stack(images).reshape(len(images), -1).astype(np.float32), np.array([r["label"] for r in records])


def main():
    train, labels = load("train")
    means = np.stack([train[labels == digit].mean(axis=0) for digit in range(10)])
    test, truth = load("test")
    distances = np.stack([np.square(test - mean).sum(axis=1) for mean in means], axis=1)
    predictions = distances.argmin(axis=1)
    matrix = np.bincount(10 * truth + predictions, minlength=100).reshape(10, 10)
    print(f"Accuracy: {matrix.trace()}/{matrix.sum()} ({matrix.trace()/matrix.sum():.2%})")
    print("Confusion matrix (rows = label, columns = prediction):")
    print(matrix)
    print("Recall for digits 0 through 9:", np.round(matrix.diagonal()/matrix.sum(axis=1), 3))


if __name__ == "__main__":
    main()
