"""
Package processed/{0..9}/*.png into a Hugging Face dataset folder
(hf_dataset/): parquet files for train/test plus a README.md dataset card.

Splits group all cells from a sheet together. A scan's split comes from a hash of its id, so it never changes when
more scans are added later; new scans just land in one split or the other.

Usage:
    python build_dataset.py                       # build hf_dataset/
    python build_dataset.py --push USER/REPO --tag v0.1   # build, upload, tag
"""

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from glob import glob

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

IN_DIR = "processed"
OUT_DIR = "hf_dataset"
TEST_PERCENT = 20                # share of scans (writers) that go to the test split

FEATURES = {
    "image": {"_type": "Image"},
    "label": {"_type": "ClassLabel", "names": [str(d) for d in range(10)]},
    "scan_id": {"_type": "Value", "dtype": "string"},
    "row": {"_type": "Value", "dtype": "int32"},
}

def split_for(scan_id):
    """Stable train/test assignment: depends only on the scan id."""
    h = int(hashlib.sha1(scan_id.encode()).hexdigest(), 16)
    return "test" if h % 100 < TEST_PERCENT else "train"

def collect():
    """Return {split: [record, ...]} from the processed images."""
    splits = {"train": [], "test": []}
    for path in glob(f"{IN_DIR}/[0-9]/*.png"):
        label = int(os.path.basename(os.path.dirname(path)))
        m = re.fullmatch(r"(.+)_r(\d+)\.png", os.path.basename(path))
        scan_id, row = m.group(1), int(m.group(2))
        with open(path, "rb") as f:
            png = f.read()
        splits[split_for(scan_id)].append({
            "image": {"bytes": png, "path": f"{scan_id}_r{row:02}_c{label}.png"},
            "label": label,
            "scan_id": scan_id,
            "row": row,
        })
    for records in splits.values():
        records.sort(key=lambda r: (_natural(r["scan_id"]), r["row"], r["label"]))
    return splits

def _natural(s):
    return (0, int(s), s) if s.isdigit() else (1, 0, s)

def write_parquet(records, path):
    schema = pa.schema([
        ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("label", pa.int64()),
        ("scan_id", pa.string()),
        ("row", pa.int32()),
    ], metadata={"huggingface": json.dumps({"info": {"features": FEATURES}})})
    table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(table, path)

def write_card(splits, path, version, repo_id, doi=None):
    n_scans = {s: len({r["scan_id"] for r in recs}) for s, recs in splits.items()}
    n_imgs = {s: len(recs) for s, recs in splits.items()}
    per_label = Counter(r["label"] for recs in splits.values() for r in recs)
    total = sum(n_imgs.values())
    label_table = "\n".join(f"| {d} | {'۰۱۲۳۴۵۶۷۸۹'[d]} | {per_label[d]} |" for d in range(10))
    with open("card_template.md", encoding="utf-8") as f:
        card = f.read()
    card = card.format(
        version=version,
        doi_link=f" [DOI](https://doi.org/{doi})." if doi else "",
        bib_doi=f"  doi = {{{doi}}},\n" if doi else "",
        repo_id=repo_id,
        total=total,
        scans=sum(n_scans.values()),
        train_imgs=n_imgs["train"], train_scans=n_scans["train"],
        test_imgs=n_imgs["test"], test_scans=n_scans["test"],
        test_percent=TEST_PERCENT,
        label_table=label_table,
        train_bytes=os.path.getsize(f"{OUT_DIR}/data/train-00000-of-00001.parquet"),
        test_bytes=os.path.getsize(f"{OUT_DIR}/data/test-00000-of-00001.parquet"),
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(card)

def build(version, repo_id):
    splits = collect()
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(f"{OUT_DIR}/data")
    for split, records in splits.items():
        write_parquet(records, f"{OUT_DIR}/data/{split}-00000-of-00001.parquet")
    with open("CITATION.cff", encoding="utf-8") as stream:
        citation = yaml.safe_load(stream)
    if citation["version"] != version or citation["url"] != f"https://huggingface.co/datasets/{repo_id}/tree/{version}":
        citation.pop("doi", None)
    write_card(splits, f"{OUT_DIR}/README.md", version, repo_id, citation.get("doi"))
    citation.update(version=version, url=f"https://huggingface.co/datasets/{repo_id}/tree/{version}")
    with open(f"{OUT_DIR}/CITATION.cff", "w", encoding="utf-8") as stream:
        yaml.safe_dump(citation, stream, sort_keys=False, allow_unicode=True)
    shutil.copyfile("LICENSE", f"{OUT_DIR}/LICENSE")
    for split, records in splits.items():
        print(f"{split}: {len(records)} images from {len({r['scan_id'] for r in records})} scans")
    print(f"Wrote {OUT_DIR}/")

def push(repo_id, tag):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    refs = api.list_repo_refs(repo_id, repo_type="dataset")
    if any(ref.name == tag for ref in refs.tags):
        raise ValueError(f"Release tag {tag} already exists. Choose a new version.")
    head = api.dataset_info(repo_id).sha
    commit = api.upload_folder(folder_path=OUT_DIR, repo_id=repo_id, repo_type="dataset",
                      parent_commit=head, commit_message=f"Release {tag}", delete_patterns=["data/*"])
    api.create_tag(repo_id, tag=tag, revision=commit.oid, repo_type="dataset")
    print(f"Pushed https://huggingface.co/datasets/{repo_id} and tagged {tag}")

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", metavar="USER/REPO", help="upload hf_dataset/ to this Hugging Face dataset repo")
    parser.add_argument("--tag", default="v0.1", help="version tag for the card and the upload (default v0.1)")
    args = parser.parse_args()
    build(args.tag, args.push or "kehiy/shopad")
    if args.push:
        from validate_release import validate
        validate()
        push(args.push, args.tag)

if __name__ == "__main__":
    main()
