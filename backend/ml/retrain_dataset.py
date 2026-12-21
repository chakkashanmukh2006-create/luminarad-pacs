"""Safe ZIP dataset ingestion, validation, deduplication, and stratified splitting.

Reuses constants and image inspection helpers from `backend/ml/prepare_data.py`
so uploaded retraining datasets follow the exact same NORMAL / PNEUMONIA binary
pediatric chest X-ray contract without overwriting existing datasets.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from sklearn.model_selection import StratifiedShuffleSplit

from backend.ml.prepare_data import (
    CLASSES,
    CLASS_TO_IDX,
    DEFAULT_OUT_DIR,
    IMAGE_EXTS,
    PROJECT_ROOT,
    inspect_image,
    sha256_file,
)

DEFAULT_UPLOAD_ROOT = PROJECT_ROOT / "data_raw" / "retrain_uploads"

# Safety limits tuned for local Mac M1 8 GB RAM
MAX_ZIP_BYTES = 500 * 1024 * 1024          # 500 MB compressed upload
MAX_TOTAL_UNCOMPRESSED_BYTES = 800 * 1024 * 1024  # 800 MB extracted
MAX_SINGLE_FILE_BYTES = 25 * 1024 * 1024   # 25 MB per image
MAX_FILE_COUNT = 10_000
MIN_IMAGES_PER_CLASS = 2                   # needed for stratified train/val split


class DatasetValidationError(ValueError):
    """Raised when an uploaded ZIP dataset violates structure, safety, or label rules."""

    def __init__(self, message: str, *, code: str = "INVALID_DATASET", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")
    return cleaned[:48] or "dataset"


def _is_ignored_zip_member(parts: Tuple[str, ...]) -> bool:
    if not parts:
        return True
    if parts[0] == "__MACOSX" or "__MACOSX" in parts:
        return True
    name = parts[-1]
    if name in (".DS_Store", "Thumbs.db") or name.startswith("._"):
        return True
    return False


def _load_original_test_hashes(artifacts_dir: Path = DEFAULT_OUT_DIR) -> set[str]:
    """Load SHA-256 hashes of the untouched original test split (if present) to prevent leakage."""
    manifest_path = artifacts_dir / "manifest.json"
    if not manifest_path.is_file():
        return set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        test_records = (data.get("splits") or {}).get("test") or []
        return {str(r["sha256"]) for r in test_records if r.get("sha256")}
    except Exception:
        return set()


def _classify_zip_entries(
    zf: zipfile.ZipFile,
) -> Tuple[List[Tuple[zipfile.ZipInfo, str, str]], List[str], Optional[str]]:
    """Inspect ZIP layout and return `(valid_candidates, unsupported_files, wrapper_prefix)`.

    Accepts either:
        - `NORMAL/<img.*>` and `PNEUMONIA/<img.*>` at ZIP root, OR
        - `<single_wrapper_dir>/NORMAL/<img.*>` and `<single_wrapper_dir>/PNEUMONIA/<img.*>`.

    Rejects:
        - Path traversal (`..`, absolute paths).
        - Unexpected class directories or stray files outside the two allowed classes.
        - Excessive file counts or uncompressed sizes (zip-bomb protection).
    """
    members: List[Tuple[zipfile.ZipInfo, Tuple[str, ...]]] = []
    total_uncompressed = 0

    for info in zf.infolist():
        if info.is_dir():
            continue
        raw_name = info.filename.replace("\\", "/")
        posix = PurePosixPath(raw_name)
        if posix.is_absolute() or ".." in posix.parts:
            raise DatasetValidationError(
                f"Unsafe path detected inside ZIP archive: '{raw_name}'.",
                code="UNSAFE_ZIP_PATH",
            )
        if _is_ignored_zip_member(posix.parts):
            continue
        if info.file_size > MAX_SINGLE_FILE_BYTES:
            raise DatasetValidationError(
                f"File '{raw_name}' exceeds max single-file size ({MAX_SINGLE_FILE_BYTES // (1024 * 1024)} MB).",
                code="FILE_TOO_LARGE",
            )
        total_uncompressed += info.file_size
        if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise DatasetValidationError(
                f"Uncompressed dataset exceeds safety limit ({MAX_TOTAL_UNCOMPRESSED_BYTES // (1024 * 1024)} MB).",
                code="ZIP_TOO_LARGE",
            )
        members.append((info, posix.parts))

    if not members:
        raise DatasetValidationError("ZIP archive contains no files.", code="EMPTY_ZIP")
    if len(members) > MAX_FILE_COUNT:
        raise DatasetValidationError(
            f"ZIP archive contains {len(members)} files, exceeding the limit of {MAX_FILE_COUNT}.",
            code="TOO_MANY_FILES",
        )

    # Detect optional single top-level wrapper folder (e.g., `dataset/NORMAL/...`)
    first_parts = {p[0] for _info, p in members}
    wrapper_prefix: Optional[str] = None
    if len(first_parts) == 1:
        only_root = next(iter(first_parts))
        if only_root.upper() not in CLASSES and all(len(p) >= 2 for _info, p in members):
            wrapper_prefix = only_root

    valid_candidates: List[Tuple[zipfile.ZipInfo, str, str]] = []
    unsupported_files: List[str] = []
    unexpected_dirs: set[str] = set()
    stray_files: List[str] = []

    for info, parts in members:
        rel_parts = parts[1:] if wrapper_prefix is not None else parts
        if len(rel_parts) < 2:
            stray_files.append("/".join(rel_parts))
            continue

        top_dir = rel_parts[0]
        class_key = top_dir.upper()
        if class_key not in CLASSES:
            unexpected_dirs.add(top_dir)
            continue

        filename = rel_parts[-1]
        if len(rel_parts) > 2:
            # Allow flat files only inside NORMAL/ and PNEUMONIA/ (reject nested sub-folders)
            unsupported_files.append("/".join(rel_parts))
            continue

        ext = Path(filename).suffix.lower()
        if ext not in IMAGE_EXTS:
            unsupported_files.append("/".join(rel_parts))
            continue

        valid_candidates.append((info, class_key, filename))

    if unexpected_dirs:
        raise DatasetValidationError(
            (
                f"Unexpected class folder(s): {', '.join(sorted(unexpected_dirs))}. "
                f"Only 'NORMAL/' and 'PNEUMONIA/' are supported for this pediatric chest X-ray classifier."
            ),
            code="INVALID_CLASS_FOLDERS",
            details={"unexpected_folders": sorted(unexpected_dirs), "allowed_folders": CLASSES},
        )

    if stray_files:
        raise DatasetValidationError(
            (
                f"Found {len(stray_files)} file(s) outside 'NORMAL/' and 'PNEUMONIA/' "
                f"(e.g., '{stray_files[0]}'). Place images directly inside NORMAL/ or PNEUMONIA/."
            ),
            code="STRAY_FILES",
            details={"examples": stray_files[:10]},
        )

    return valid_candidates, unsupported_files, wrapper_prefix


def ingest_dataset_zip(
    zip_bytes: bytes,
    *,
    original_filename: str = "dataset.zip",
    dataset_name: Optional[str] = None,
    val_ratio: float = 0.20,
    seed: int = 42,
    upload_root: Path = DEFAULT_UPLOAD_ROOT,
    artifacts_dir: Path = DEFAULT_OUT_DIR,
) -> Dict[str, Any]:
    """Validate, extract, deduplicate, and split an uploaded `NORMAL/` + `PNEUMONIA/` ZIP dataset."""
    if not zip_bytes:
        raise DatasetValidationError("Uploaded file is empty.", code="EMPTY_UPLOAD")
    if len(zip_bytes) > MAX_ZIP_BYTES:
        raise DatasetValidationError(
            f"Uploaded ZIP exceeds {MAX_ZIP_BYTES // (1024 * 1024)} MB limit.",
            code="ZIP_TOO_LARGE",
        )
    if not (0.10 <= float(val_ratio) <= 0.40):
        raise DatasetValidationError(
            "Validation split ratio must be between 0.10 and 0.40.",
            code="INVALID_VAL_RATIO",
        )
    if not original_filename.lower().endswith(".zip"):
        raise DatasetValidationError(
            "Only .zip dataset archives are supported.",
            code="UNSUPPORTED_ARCHIVE",
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError(
            f"Uploaded file is not a valid ZIP archive: {exc}",
            code="CORRUPT_ZIP",
        ) from exc

    with zf:
        valid_candidates, unsupported_files, wrapper_prefix = _classify_zip_entries(zf)

        if not valid_candidates:
            raise DatasetValidationError(
                "No supported image files (.jpg, .jpeg, .png) found inside NORMAL/ and PNEUMONIA/.",
                code="NO_VALID_IMAGES",
                details={"unsupported_files": unsupported_files[:20]},
            )

        # Reject immediately if archive contains any unsupported files inside class folders
        if unsupported_files:
            raise DatasetValidationError(
                (
                    f"Dataset contains {len(unsupported_files)} unsupported file(s) "
                    f"(e.g., '{unsupported_files[0]}'). Only flat .jpg, .jpeg, and .png images "
                    f"inside NORMAL/ and PNEUMONIA/ are accepted."
                ),
                code="UNSUPPORTED_FILES",
                details={"unsupported_files": unsupported_files[:20]},
            )

        # Allocate unique immutable dataset directory — never overwrites existing datasets
        slug = _sanitize_slug(dataset_name or Path(original_filename).stem)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dataset_id = f"{slug}_{ts}_{uuid.uuid4().hex[:6]}"
        upload_root = Path(upload_root)
        dataset_dir = upload_root / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=False)

        try:
            for cls in CLASSES:
                (dataset_dir / cls).mkdir(parents=True, exist_ok=True)

            original_test_hashes = _load_original_test_hashes(artifacts_dir)
            seen_hashes: set[str] = set()
            valid_records: List[Dict[str, Any]] = []
            corrupt_files: List[Dict[str, str]] = []
            duplicate_files: List[str] = []
            test_overlap_files: List[str] = []
            used_names: Dict[str, int] = {}

            for info, class_key, filename in valid_candidates:
                safe_name = Path(filename).name
                # Avoid filename collisions across case-variant entries
                stem = Path(safe_name).stem
                ext = Path(safe_name).suffix.lower()
                key = f"{class_key}/{safe_name.lower()}"
                if key in used_names:
                    used_names[key] += 1
                    safe_name = f"{stem}_{used_names[key]}{ext}"
                else:
                    used_names[key] = 0

                target = (dataset_dir / class_key / safe_name).resolve()
                # Final path containment check
                target.relative_to(dataset_dir.resolve())

                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

                ok, w, h, err = inspect_image(target)
                rel_in_dataset = f"{class_key}/{safe_name}"
                if not ok:
                    corrupt_files.append({"file": rel_in_dataset, "error": err})
                    target.unlink(missing_ok=True)
                    continue

                digest = sha256_file(target)
                if digest in original_test_hashes:
                    test_overlap_files.append(rel_in_dataset)
                    target.unlink(missing_ok=True)
                    continue

                if digest in seen_hashes:
                    duplicate_files.append(rel_in_dataset)
                    target.unlink(missing_ok=True)
                    continue

                seen_hashes.add(digest)
                valid_records.append(
                    {
                        "path": rel_in_dataset,
                        "label": CLASS_TO_IDX[class_key],
                        "class_name": class_key,
                        "width": w,
                        "height": h,
                        "sha256": digest,
                    }
                )

            counts = {cls: sum(1 for r in valid_records if r["class_name"] == cls) for cls in CLASSES}
            missing_or_small = [cls for cls in CLASSES if counts[cls] < MIN_IMAGES_PER_CLASS]
            if missing_or_small:
                raise DatasetValidationError(
                    (
                        f"Each class requires at least {MIN_IMAGES_PER_CLASS} unique valid images for stratified "
                        f"train/validation splitting. Valid counts after deduplication & test-leakage filtering: "
                        f"NORMAL={counts['NORMAL']}, PNEUMONIA={counts['PNEUMONIA']}."
                    ),
                    code="INSUFFICIENT_CLASS_IMAGES",
                    details={
                        "class_counts": counts,
                        "corrupt_files": corrupt_files[:10],
                        "duplicate_count": len(duplicate_files),
                        "test_overlap_excluded": len(test_overlap_files),
                    },
                )

            # Reproducible stratified train/validation split (zero leakage by SHA-256)
            labels = [int(r["label"]) for r in valid_records]
            # Ensure at least 1 image per class in val when dataset is very small
            min_val_fraction = max(float(val_ratio), len(CLASSES) / float(len(valid_records)))
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                test_size=min(0.5, min_val_fraction),
                random_state=int(seed),
            )
            train_idx, val_idx = next(splitter.split(valid_records, labels))
            train_records = [valid_records[i] for i in sorted(train_idx.tolist())]
            val_records = [valid_records[i] for i in sorted(val_idx.tolist())]

            # Sanity assertion: zero SHA-256 overlap between train and val
            train_hashes = {r["sha256"] for r in train_records}
            val_hashes = {r["sha256"] for r in val_records}
            overlap = train_hashes & val_hashes
            if overlap:
                raise DatasetValidationError(
                    f"Data leakage detected between train and validation splits ({len(overlap)} overlapping hashes).",
                    code="LEAKAGE_DETECTED",
                )

            def _dist(recs: List[Dict[str, Any]]) -> Dict[str, int]:
                return {cls: sum(1 for r in recs if r["class_name"] == cls) for cls in CLASSES}

            manifest_payload: Dict[str, Any] = {
                "dataset_id": dataset_id,
                "dataset_name": dataset_name.strip() if dataset_name else Path(original_filename).stem,
                "original_filename": Path(original_filename).name,
                "wrapper_prefix_detected": wrapper_prefix,
                "created_at": _utc_now_iso(),
                "classes": CLASSES,
                "seed": int(seed),
                "val_ratio_requested": float(val_ratio),
                "root_relative": True,
                "dataset_dir": str(dataset_dir),
                "prepared_counts": {
                    "train": len(train_records),
                    "val": len(val_records),
                    "total": len(valid_records),
                },
                "class_distribution": {
                    "total": counts,
                    "train": _dist(train_records),
                    "val": _dist(val_records),
                },
                "integrity": {
                    "total_candidates": len(valid_candidates),
                    "valid_unique": len(valid_records),
                    "corrupt_removed": len(corrupt_files),
                    "corrupt_examples": corrupt_files[:10],
                    "duplicates_removed": len(duplicate_files),
                    "test_overlap_excluded": len(test_overlap_files),
                    "train_val_sha256_overlap": 0,
                    "unsupported_files_count": 0,
                },
                "splits": {
                    "train": train_records,
                    "val": val_records,
                },
            }

            manifest_text = json.dumps(manifest_payload, indent=2)
            manifest_path = dataset_dir / "manifest.json"
            manifest_path.write_text(manifest_text, encoding="utf-8")
            manifest_sha256 = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

            summary = _build_dataset_summary(manifest_payload, manifest_sha256=manifest_sha256)
            (dataset_dir / "dataset_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        except Exception:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise


def _build_dataset_summary(manifest: Dict[str, Any], *, manifest_sha256: Optional[str] = None) -> Dict[str, Any]:
    return {
        "dataset_id": manifest["dataset_id"],
        "dataset_name": manifest.get("dataset_name") or manifest["dataset_id"],
        "original_filename": manifest.get("original_filename"),
        "created_at": manifest.get("created_at"),
        "validation_status": "VALID",
        "classes": manifest.get("classes", CLASSES),
        "seed": manifest.get("seed", 42),
        "val_ratio_requested": manifest.get("val_ratio_requested", 0.20),
        "prepared_counts": manifest.get("prepared_counts", {}),
        "class_distribution": manifest.get("class_distribution", {}),
        "integrity": manifest.get("integrity", {}),
        "manifest_sha256": manifest_sha256,
        "dataset_dir": manifest.get("dataset_dir"),
        "scope_note": (
            "Pediatric chest X-ray binary classification only (NORMAL vs PNEUMONIA). "
            "Not clinically validated."
        ),
    }


def list_uploaded_datasets(upload_root: Path = DEFAULT_UPLOAD_ROOT) -> List[Dict[str, Any]]:
    upload_root = Path(upload_root)
    if not upload_root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for sub in sorted(upload_root.iterdir(), reverse=True):
        meta_path = sub / "dataset_meta.json"
        if sub.is_dir() and meta_path.is_file():
            try:
                items.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception:
                continue
    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return items


def get_uploaded_dataset(dataset_id: str, upload_root: Path = DEFAULT_UPLOAD_ROOT) -> Optional[Dict[str, Any]]:
    safe_id = Path(dataset_id).name
    if safe_id != dataset_id or ".." in dataset_id:
        return None
    meta_path = Path(upload_root) / safe_id / "dataset_meta.json"
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_uploaded_dataset_manifest(
    dataset_id: str,
    upload_root: Path = DEFAULT_UPLOAD_ROOT,
) -> Tuple[Path, Dict[str, Any]]:
    safe_id = Path(dataset_id).name
    if safe_id != dataset_id or ".." in dataset_id:
        raise FileNotFoundError(f"Invalid dataset_id '{dataset_id}'.")
    dataset_dir = Path(upload_root) / safe_id
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Uploaded dataset '{dataset_id}' not found.")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return dataset_dir, data
