"""Prepare & validate the Kermany Chest X-Ray Pneumonia dataset (Phase DL-1).

Source:
    Daniel Kermany, Kang Zhang, Michael Goldbaum (2018)
    Mendeley Data DOI: 10.17632/rscbjbr9sj.2 (ChestXRay2017.zip)
    License: CC BY 4.0 (educational/research use with attribution)

What this script does (NO model training):
1. Scans official `train/` and `test/` folders (ignoring tiny 16-image `val/` if present,
   though we record its count for transparency).
2. Validates every JPEG/PNG image via Pillow (`verify()` + full RGB decode).
3. Computes SHA-256 hashes to detect exact duplicates within splits and leakage across
   `train/` <-> `test/`.
4. Removes exact duplicates inside `train/` and excludes `train/` images whose SHA-256
   matches any official `test/` image so the held-out test set stays strictly uncontaminated.
5. Creates a deterministic stratified train/val split (`seed=42`, `val_ratio=0.20`).
6. Writes `manifest.json` and `dataset_report.json` under `backend/ml/artifacts/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data_raw" / "chest_xray"
DEFAULT_OUT_DIR = PROJECT_ROOT / "backend" / "ml" / "artifacts"

CLASSES = ["NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

DATASET_META = {
    "name": "Chest X-Ray Images (Pneumonia) — Kermany et al., 2018",
    "doi": "10.17632/rscbjbr9sj.2",
    "original_source_url": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
    "download_mirror": "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia",
    "download_note": "Mendeley direct file endpoint returned HTTP 403 Cloudflare challenge; used verified CC-BY-4.0 Hugging Face mirror (identical 5216/16/624 Kermany splits).",
    "license": "CC BY 4.0",
    "authors": "Daniel Kermany, Kang Zhang, Michael Goldbaum",
    "population_note": "Pediatric patients (1–5 years old), Guangzhou Women and Children's Medical Center. Does NOT generalize to adult pathologies.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image(path: Path) -> Tuple[bool, int, int, str]:
    """Return `(is_valid, width, height, error_message)`."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
        if w <= 0 or h <= 0:
            return False, 0, 0, "Invalid zero image dimensions"
        return True, w, h, ""
    except Exception as exc:
        return False, 0, 0, f"{type(exc).__name__}: {exc}"


def _find_dataset_dir(root: Path) -> Path:
    """Resolve `chest_xray/` root whether extracted directly or nested."""
    if (root / "train").is_dir() and (root / "test").is_dir():
        return root
    nested = root / "chest_xray"
    if (nested / "train").is_dir() and (nested / "test").is_dir():
        return nested
    raise FileNotFoundError(
        f"Could not find 'train/' and 'test/' folders under '{root}'."
    )


def _scan_split(split_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    records: List[Dict[str, Any]] = []
    corrupt: List[Dict[str, str]] = []
    if not split_dir.is_dir():
        return records, corrupt

    for class_name in CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if file_path.suffix.lower() not in IMAGE_EXTS:
                continue
            ok, w, h, err = inspect_image(file_path)
            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
            if not ok:
                corrupt.append({"path": rel_path, "error": err})
                continue
            records.append(
                {
                    "path": rel_path,
                    "label": CLASS_TO_IDX[class_name],
                    "class_name": class_name,
                    "width": w,
                    "height": h,
                    "sha256": sha256_file(file_path),
                }
            )
    return records, corrupt


def _class_counts(records: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = Counter(r["class_name"] for r in records)
    return {name: int(counts.get(name, 0)) for name in CLASSES}


def prepare_dataset(
    raw_root: Path,
    out_dir: Path,
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    ds_dir = _find_dataset_dir(raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, train_corrupt = _scan_split(ds_dir / "train")
    test_raw, test_corrupt = _scan_split(ds_dir / "test")
    orig_val_raw, orig_val_corrupt = _scan_split(ds_dir / "val")

    # Keep the official test split untouched (record internal duplicates only)
    test_hashes_counter = Counter(r["sha256"] for r in test_raw)
    test_duplicate_extras = sum(v - 1 for v in test_hashes_counter.values() if v > 1)
    test_hash_set = set(test_hashes_counter.keys())

    # Deduplicate train internally & exclude any train image leaking into official test
    seen_train_hashes: set[str] = set()
    train_unique: List[Dict[str, Any]] = []
    train_internal_dups = 0
    train_test_overlap_excluded = 0

    for rec in train_raw:
        digest = rec["sha256"]
        if digest in test_hash_set:
            train_test_overlap_excluded += 1
            continue
        if digest in seen_train_hashes:
            train_internal_dups += 1
            continue
        seen_train_hashes.add(digest)
        train_unique.append(rec)

    # Also check original tiny val/ folder count for documentation only
    # (Mendeley ChestXRay2017.zip has train/ + test/ only; Kaggle adds 16-image val/)
    labels = [r["label"] for r in train_unique]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(train_unique, labels))

    train_split = sorted((train_unique[i] for i in train_idx), key=lambda r: r["path"])
    val_split = sorted((train_unique[i] for i in val_idx), key=lambda r: r["path"])
    test_split = sorted(test_raw, key=lambda r: r["path"])

    corrupt_all = train_corrupt + test_corrupt + orig_val_corrupt
    widths = [r["width"] for r in train_split + val_split + test_split]
    heights = [r["height"] for r in train_split + val_split + test_split]

    report: Dict[str, Any] = {
        "dataset": DATASET_META,
        "seed": seed,
        "val_ratio": val_ratio,
        "classes": CLASSES,
        "raw_counts": {
            "train_raw": len(train_raw),
            "official_val_raw": len(orig_val_raw),
            "official_test_raw": len(test_raw),
            "corrupt_total": len(corrupt_all),
        },
        "integrity_and_deduplication": {
            "corrupt_files": corrupt_all,
            "train_internal_duplicates_removed": train_internal_dups,
            "train_test_exact_overlap_excluded": train_test_overlap_excluded,
            "test_internal_duplicate_extras_reported_only": test_duplicate_extras,
        },
        "prepared_counts": {
            "train": len(train_split),
            "val": len(val_split),
            "test": len(test_split),
            "total": len(train_split) + len(val_split) + len(test_split),
        },
        "class_distribution": {
            "train": _class_counts(train_split),
            "val": _class_counts(val_split),
            "test": _class_counts(test_split),
        },
        "image_dimensions": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
        },
        "notes": [
            "Official test split was kept strictly untouched.",
            "Stratified train/val split was created from deduplicated, leak-free train images.",
            "No bounding boxes or segmentation masks exist in this dataset.",
        ],
    }

    manifest: Dict[str, Any] = {
        **report,
        "splits": {
            "train": train_split,
            "val": val_split,
            "test": test_split,
        },
    }

    manifest_path = out_dir / "manifest.json"
    report_path = out_dir / "dataset_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def verify_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Validate manifest integrity, zero hash leakage across splits, and sample image loading."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = data["splits"]
    train_hashes = {r["sha256"] for r in splits["train"]}
    val_hashes = {r["sha256"] for r in splits["val"]}
    test_hashes = {r["sha256"] for r in splits["test"]}

    assert not (train_hashes & val_hashes), "Hash leakage detected between train and val!"
    assert not (train_hashes & test_hashes), "Hash leakage detected between train and test!"
    assert not (val_hashes & test_hashes), "Hash leakage detected between val and test!"

    # Verify paths exist and first sample of each split loads cleanly
    sample_checks: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        items = splits[split_name]
        assert len(items) > 0, f"Empty split: {split_name}"
        first_path = PROJECT_ROOT / items[0]["path"]
        assert first_path.is_file(), f"Missing file: {first_path}"
        with Image.open(first_path) as img:
            rgb = img.convert("RGB")
            sample_checks[split_name] = f"{rgb.size[0]}x{rgb.size[1]} ({items[0]['class_name']})"

    return {
        "verified": True,
        "counts": data["prepared_counts"],
        "class_distribution": data["class_distribution"],
        "zero_cross_split_hash_leakage": True,
        "sample_loads": sample_checks,
    }


def download_and_extract_hf(
    raw_root: Path,
    *,
    repo_id: str = "hf-vision/chest-xray-pneumonia",
    keep_parquets: bool = False,
) -> Dict[str, int]:
    """Download CC-BY-4.0 Kermany shards one-by-one from Hugging Face, extract raw image bytes.

    Processes one parquet shard at a time and deletes each shard immediately (unless
    `keep_parquets=True`) to minimize peak disk usage on 8 GB / low-disk laptops.
    """
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=True)
    parquet_files = sorted(
        s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".parquet")
    )
    if not parquet_files:
        raise RuntimeError(f"No parquet files found in HF dataset '{repo_id}'.")

    split_map = {"train": "train", "validation": "val", "test": "test"}
    extracted_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    tmp_dir = raw_root.parent / "_hf_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        for rel_file in parquet_files:
            stem = Path(rel_file).name  # e.g. train-00000-of-00007.parquet
            raw_split = stem.split("-", 1)[0]
            split_name = split_map.get(raw_split)
            if not split_name:
                continue

            print(f"[DL] Fetching {rel_file}...", flush=True)
            local_pq = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_file,
                    repo_type="dataset",
                    local_dir=str(tmp_dir),
                )
            )

            table = pq.read_table(local_pq, columns=["image", "label"])
            images_col = table.column("image").to_pylist()
            labels_col = table.column("label").to_pylist()
            for img_dict, label_idx in zip(images_col, labels_col):
                class_name = CLASSES[int(label_idx)]
                out_dir = raw_root / split_name / class_name
                out_dir.mkdir(parents=True, exist_ok=True)

                orig_name = Path(str(img_dict.get("path") or "")).name
                if not orig_name or Path(orig_name).suffix.lower() not in IMAGE_EXTS:
                    orig_name = f"{split_name}_{extracted_counts[split_name]:05d}.jpeg"
                raw_bytes = img_dict.get("bytes")
                if not raw_bytes:
                    continue
                target = out_dir / orig_name
                if target.exists():
                    # Avoid silent collision if duplicate filenames exist within a shard
                    target = out_dir / f"{target.stem}_{extracted_counts[split_name]}{target.suffix}"
                target.write_bytes(raw_bytes)
                extracted_counts[split_name] += 1

            print(f"[OK] Extracted {len(images_col)} images from {rel_file}", flush=True)
            if not keep_parquets and local_pq.exists():
                local_pq.unlink()
    finally:
        if not keep_parquets and tmp_dir.exists():
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)

    return extracted_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kermany Chest X-Ray Pneumonia manifest.")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-hf", action="store_true", help="Download & extract from hf-vision/chest-xray-pneumonia.")
    parser.add_argument("--verify", action="store_true", help="Verify existing manifest only.")
    args = parser.parse_args()

    if args.download_hf:
        extracted = download_and_extract_hf(args.raw_root)
        print(json.dumps({"extracted_counts": extracted}, indent=2), flush=True)

    if args.verify:
        result = verify_manifest(args.out_dir / "manifest.json")
        print(json.dumps(result, indent=2))
        return

    report = prepare_dataset(
        args.raw_root,
        args.out_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
