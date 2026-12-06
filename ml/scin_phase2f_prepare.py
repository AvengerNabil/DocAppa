"""
Phase 2F - SCIN v1.0.0 cleaning, duplicate verification & leakage-free splitting.

Reproduces the 8 Phase 2F deliverables from the Phase 2E verified manifest
without modifying or deleting raw images, altering source labels, or calling
any external AI API.

Reuses hashing and UnionFind helpers from ``ml/data_prep.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running either as `python ml/scin_phase2f_prepare.py` or imported
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from data_prep import UnionFind, inspect_image, near_duplicate_pairs  # noqa: E402

SPLITS = ("train", "val", "test")
DATA_LIMITED_CLASSES = {"Tinea", "Seborrheic Dermatitis"}


def build_clean_manifest(
    verified_csv: Path,
    raw_root: Path,
    min_side: int = 64,
    expected_unique: int | None = 1218,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Task 1: Fix the Phase 2E many-to-many merge artifact, separate missing/invalid
    rows into excluded, collapse shared image paths into one canonical row while
    recording all associated case_ids, and recompute integrity + hashes.
    """
    df = pd.read_csv(verified_csv, dtype={"case_id": str})
    raw_rows = len(df)

    # 1) Fix the 3x3 merge artifact: unique (case_id, gcs_rel_path) slots
    slots = df.drop_duplicates(subset=["case_id", "gcs_rel_path"], keep="first").copy()
    slots = slots.reset_index(drop=True)

    excluded_records: list[dict] = []

    # 2) Separate upstream missing / invalid rows (e.g., 404 Tinea image)
    invalid_mask = slots["valid"].astype(str).str.lower() != "true"
    for _, r in slots[invalid_mask].iterrows():
        excluded_records.append({
            "case_id": r["case_id"],
            "target_label": r["target_label"],
            "gcs_rel_path": r["gcs_rel_path"],
            "exclude_reason": str(r.get("error") or "invalid_or_missing"),
            "canonical_case_id": "",
        })

    valid_slots = slots[~invalid_mask].copy().reset_index(drop=True)

    # 3) Collapse shared image paths (e.g., 3 Acne cases sharing one PNG)
    #    Keep 1 canonical row in clean_manifest, record all case_ids on it,
    #    and document secondary case references in excluded_images.csv.
    shared_rows: list[dict] = []
    canonical_rows: list[dict] = []
    for path_key, grp in valid_slots.groupby("gcs_rel_path", sort=False):
        grp = grp.reset_index(drop=True)
        all_cids = sorted(grp["case_id"].astype(str).unique().tolist())
        all_labels = sorted(grp["target_label"].astype(str).unique().tolist())
        first = grp.iloc[0].to_dict()
        first["all_case_ids"] = ";".join(all_cids)
        first["n_linked_cases"] = len(all_cids)
        first["shared_path_label_conflict"] = len(all_labels) > 1
        canonical_rows.append(first)
        if len(grp) > 1:
            for _, extra in grp.iloc[1:].iterrows():
                excluded_records.append({
                    "case_id": extra["case_id"],
                    "target_label": extra["target_label"],
                    "gcs_rel_path": path_key,
                    "exclude_reason": "shared_image_path_deduplicated",
                    "canonical_case_id": first["case_id"],
                })
            shared_rows.append({
                "gcs_rel_path": path_key,
                "case_ids": ";".join(all_cids),
                "labels": ";".join(all_labels),
                "cross_label": len(all_labels) > 1,
            })

    clean = pd.DataFrame(canonical_rows).reset_index(drop=True)
    if expected_unique is not None and len(clean) != expected_unique:
        raise RuntimeError(
            f"Expected {expected_unique} unique valid images, found {len(clean)} "
            f"(raw_rows={raw_rows}, unique_slots={len(slots)})."
        )

    # 4) Recompute SHA-256, dHash, pHash and Pillow readability from disk
    inspected = [
        inspect_image(str(raw_root / p), min_side=min_side)
        for p in clean["gcs_rel_path"]
    ]
    insp_df = pd.DataFrame(inspected)
    for col in ("sha256", "file_size", "status", "error", "width", "height",
                "mode", "format", "exif_rotated", "dhash", "phash"):
        clean[col] = insp_df[col]

    # Flag any newly discovered unreadable / too-small images in excluded
    bad_disk = clean["status"] != "ok"
    if bad_disk.any():
        for _, r in clean[bad_disk].iterrows():
            excluded_records.append({
                "case_id": r["case_id"],
                "target_label": r["target_label"],
                "gcs_rel_path": r["gcs_rel_path"],
                "exclude_reason": f"{r['status']}: {r['error']}",
                "canonical_case_id": r["case_id"],
            })
        clean = clean[~bad_disk].reset_index(drop=True)

    excluded_df = pd.DataFrame(
        excluded_records,
        columns=["case_id", "target_label", "gcs_rel_path", "exclude_reason", "canonical_case_id"],
    )
    shared_df = pd.DataFrame(
        shared_rows,
        columns=["gcs_rel_path", "case_ids", "labels", "cross_label"],
    )
    return clean, excluded_df, shared_df


def detect_duplicates_and_components(
    clean: pd.DataFrame,
    shared_df: pd.DataFrame,
    phash_threshold: int = 6,
    dhash_threshold: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Task 2 & 3: Connected components over:
      case_id (including all_case_ids) + exact sha256 + near_duplicate_cluster.
    """
    clean = clean.copy().reset_index(drop=True)
    n = len(clean)
    uf = UnionFind(n)

    # 1) Connect rows sharing any case_id (handles multi-image cases + shared paths)
    cid_to_rows: dict[str, list[int]] = {}
    for idx, cids_str in enumerate(clean["all_case_ids"].astype(str)):
        for cid in cids_str.split(";"):
            cid_to_rows.setdefault(cid, []).append(idx)
    for rows in cid_to_rows.values():
        for r in rows[1:]:
            uf.union(rows[0], r)

    # 2) Connect exact SHA-256 duplicates
    for _, grp in clean.groupby("sha256").groups.items():
        idxs = list(grp)
        for r in idxs[1:]:
            uf.union(idxs[0], r)

    # 3) Connect perceptual near-duplicates (pHash <= t_p AND dHash <= t_d)
    ph = np.array([int(h, 16) for h in clean["phash"]], dtype=np.uint64)
    dh = np.array([int(h, 16) for h in clean["dhash"]], dtype=np.uint64)
    pairs = near_duplicate_pairs(ph, dh, phash_threshold, dhash_threshold)
    for i, j, _, _ in pairs:
        uf.union(i, j)

    roots = [uf.find(i) for i in range(n)]
    clean["connected_component_id"] = [f"cc{r:06d}" for r in roots]

    # Build duplicate report (exact SHA-256 pairs, near-dup pairs, + shared-path cases)
    dup_rows: list[dict] = []
    for _, s in shared_df.iterrows():
        dup_rows.append({
            "dup_type": "shared_image_path_across_cases",
            "gcs_rel_path_a": s["gcs_rel_path"],
            "gcs_rel_path_b": s["gcs_rel_path"],
            "case_ids_a": s["case_ids"],
            "case_ids_b": s["case_ids"],
            "label_a": s["labels"],
            "label_b": s["labels"],
            "sha256_equal": True,
            "phash_dist": 0,
            "dhash_dist": 0,
            "cross_label": bool(s["cross_label"]),
        })

    for i, j, pdist, ddist in pairs:
        a, b = clean.iloc[i], clean.iloc[j]
        dup_rows.append({
            "dup_type": "exact_sha256" if a["sha256"] == b["sha256"] else "perceptual_near_dup",
            "gcs_rel_path_a": a["gcs_rel_path"],
            "gcs_rel_path_b": b["gcs_rel_path"],
            "case_ids_a": a["all_case_ids"],
            "case_ids_b": b["all_case_ids"],
            "label_a": a["target_label"],
            "label_b": b["target_label"],
            "sha256_equal": a["sha256"] == b["sha256"],
            "phash_dist": pdist,
            "dhash_dist": ddist,
            "cross_label": a["target_label"] != b["target_label"],
        })

    dup_df = pd.DataFrame(
        dup_rows,
        columns=[
            "dup_type", "gcs_rel_path_a", "gcs_rel_path_b", "case_ids_a",
            "case_ids_b", "label_a", "label_b", "sha256_equal",
            "phash_dist", "dhash_dist", "cross_label",
        ],
    )
    return clean, dup_df


def grouped_stratified_split(
    clean: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Task 4: Group-aware stratified 70/15/15 split by connected_component_id."""
    clean = clean.copy()
    units = (
        clean.groupby("connected_component_id")
        .agg(
            size=("target_label", "size"),
            label=("target_label", lambda s: sorted(s.value_counts()[s.value_counts() == s.value_counts().max()].index)[0]),
        )
        .reset_index()
    )

    fracs = np.array([train_frac, val_frac, test_frac], dtype=float)
    fracs = fracs / fracs.sum()
    rng = np.random.default_rng(seed)

    assign: dict[str, str] = {}
    for _, grp in units.groupby("label"):
        g = grp.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        g = g.sort_values("size", ascending=False, kind="stable")
        target = fracs * g["size"].sum()
        current = np.zeros(3)
        for _, u in g.iterrows():
            deficit = (target - current) / np.maximum(target, 1e-9)
            k = int(np.argmax(deficit))
            assign[u["connected_component_id"]] = SPLITS[k]
            current[k] += u["size"]

    clean["split"] = clean["connected_component_id"].map(assign)
    return clean


def verify_outputs(
    clean: pd.DataFrame,
    excluded_df: pd.DataFrame,
    raw_root: Path,
    expected_unique: int | None,
) -> dict:
    """Final 7-point verification before reporting completion."""
    tr = clean[clean["split"] == "train"]
    va = clean[clean["split"] == "val"]
    te = clean[clean["split"] == "test"]

    # 1 & 2: count & readability
    if expected_unique is not None:
        assert len(clean) == expected_unique, f"Count {len(clean)} != {expected_unique}"
    assert (clean["status"] == "ok").all(), "Non-ok status in clean manifest"
    assert all((raw_root / p).is_file() for p in clean["gcs_rel_path"]), "Missing file on disk"

    # 3: connected component never crosses splits
    cc_span = clean.groupby("connected_component_id")["split"].nunique()
    assert int((cc_span > 1).sum()) == 0, "Connected component crosses splits!"

    # 4 & 5: no case_id (including linked cases) crosses splits
    cid_splits: dict[str, set[str]] = {}
    for _, r in clean.iterrows():
        for cid in str(r["all_case_ids"]).split(";"):
            cid_splits.setdefault(cid, set()).add(r["split"])
    leaked_cids = [c for c, s in cid_splits.items() if len(s) > 1]
    assert not leaked_cids, f"case_id leaked across splits: {leaked_cids[:5]}"

    # 6: zero path or sha256 overlap across splits
    for col in ("gcs_rel_path", "sha256"):
        sets = [set(df[col]) for df in (tr, va, te)]
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]), f"{col} overlap!"

    return {
        "unique_valid_images": int(len(clean)),
        "all_readable": True,
        "connected_components_crossing_splits": 0,
        "case_ids_crossing_splits": 0,
        "path_or_sha256_overlap_across_splits": 0,
        "excluded_records_documented": int(len(excluded_df)),
    }


def build_summary(
    clean: pd.DataFrame,
    excluded_df: pd.DataFrame,
    dup_df: pd.DataFrame,
    verif: dict,
    seed: int,
    phash_t: int,
    dhash_t: int,
) -> dict:
    """Task 5: Per-class image/group counts, imbalance ratio, data-limited flags."""
    img_pivot = (
        clean.pivot_table(index="target_label", columns="split", values="gcs_rel_path", aggfunc="count", fill_value=0)
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    img_pivot["total"] = img_pivot.sum(axis=1)

    grp_pivot = (
        clean.pivot_table(index="target_label", columns="split", values="connected_component_id", aggfunc="nunique", fill_value=0)
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    grp_pivot["total"] = grp_pivot.sum(axis=1)

    totals = img_pivot["total"]
    imbalance_ratio = round(float(totals.max() / totals.min()), 2) if len(totals) else None

    tr_counts = img_pivot["train"]
    n_tr, k = int(tr_counts.sum()), len(tr_counts)
    weights = {lbl: round(float(n_tr / (k * c)), 6) for lbl, c in tr_counts.items()}

    return {
        "seed": seed,
        "thresholds": {"phash": phash_t, "dhash": dhash_t},
        "verification": verif,
        "total_images": int(len(clean)),
        "total_connected_components": int(clean["connected_component_id"].nunique()),
        "imbalance_ratio_max_over_min": imbalance_ratio,
        "data_limited_classes": sorted(DATA_LIMITED_CLASSES),
        "images_per_class_per_split": img_pivot.to_dict(orient="index"),
        "groups_per_class_per_split": grp_pivot.to_dict(orient="index"),
        "class_weights_train": weights,
        "excluded_by_reason": excluded_df["exclude_reason"].value_counts().to_dict(),
        "duplicates": {
            "total_rows": int(len(dup_df)),
            "by_type": dup_df["dup_type"].value_counts().to_dict() if len(dup_df) else {},
            "cross_label": int(dup_df["cross_label"].sum()) if len(dup_df) else 0,
        },
    }


def run_pipeline(
    verified_csv: Path,
    raw_root: Path,
    out_dir: Path,
    min_side: int = 64,
    phash_t: int = 6,
    dhash_t: int = 10,
    seed: int = 42,
    expected_unique: int | None = 1218,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean, excluded_df, shared_df = build_clean_manifest(
        verified_csv, raw_root, min_side=min_side, expected_unique=expected_unique
    )
    clean, dup_df = detect_duplicates_and_components(clean, shared_df, phash_t, dhash_t)
    clean = grouped_stratified_split(clean, seed=seed)
    verif = verify_outputs(clean, excluded_df, raw_root, expected_unique)
    summary = build_summary(clean, excluded_df, dup_df, verif, seed, phash_t, dhash_t)

    clean.to_csv(out_dir / "scin_clean_manifest.csv", index=False)
    clean[clean["split"] == "train"].to_csv(out_dir / "scin_train.csv", index=False)
    clean[clean["split"] == "val"].to_csv(out_dir / "scin_val.csv", index=False)
    clean[clean["split"] == "test"].to_csv(out_dir / "scin_test.csv", index=False)
    excluded_df.to_csv(out_dir / "scin_excluded_images.csv", index=False)
    dup_df.to_csv(out_dir / "scin_duplicate_report.csv", index=False)
    (out_dir / "scin_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2F SCIN clean & leakage-free split")
    ap.add_argument("--verified-csv", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--phash-threshold", type=int, default=6)
    ap.add_argument("--dhash-threshold", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--expected-unique", type=int, default=1218)
    a = ap.parse_args(argv)
    exp = None if a.expected_unique <= 0 else a.expected_unique
    summary = run_pipeline(
        Path(a.verified_csv), Path(a.raw_root), Path(a.out_dir),
        a.min_side, a.phash_threshold, a.dhash_threshold, a.seed, exp,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
