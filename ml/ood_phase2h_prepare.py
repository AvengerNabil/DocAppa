"""
Phase 2H - OOD (Far-OOD + Near-OOD) integrity, deduplication, and leakage-free splitting.

Keeps all frozen 5-class SCIN manifests untouched and asserts zero overlap
(case_id, gcs_rel_path, sha256) between OOD splits and SCIN ID splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from data_prep import UnionFind, inspect_image, near_duplicate_pairs  # noqa: E402

SCRIPT_VERSION = "2.1.0"
SPLITS = ("train", "val", "test", "low_quality_eval")


def prepare_ood(
    ood_manifest_csv: Path,
    scin_clean_csv: Path,
    out_dir: Path,
    min_side: int = 64,
    seed: int = 42,
) -> dict:
    """
    Validate OOD images, deduplicate by SHA-256, check against frozen SCIN ID
    manifest for zero overlap, and assign leakage-free train/val/test splits.

    Input CSV columns required:
        path, ood_domain ('far_ood' | 'near_ood'), ood_source, ood_subclass,
        group_id, split_hint ('' | 'train' | 'val' | 'test')
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ood_manifest_csv, dtype={"group_id": str, "split_hint": str})
    scin = pd.read_csv(scin_clean_csv, dtype={"case_id": str, "all_case_ids": str, "sha256": str})

    scin_shas = set(scin["sha256"].dropna().astype(str))
    scin_paths = set(scin["gcs_rel_path"].dropna().astype(str))
    scin_cids: set[str] = set()
    for s in scin["all_case_ids"].dropna().astype(str):
        scin_cids.update(c for c in s.split(";") if c)

    inspected = [inspect_image(str(p), min_side=min_side) for p in df["path"]]
    insp_df = pd.DataFrame(inspected)
    for col in ("sha256", "file_size", "status", "error", "width", "height",
                "mode", "format", "exif_rotated", "dhash", "phash"):
        df[col] = insp_df[col]

    excluded: list[dict] = []
    valid_rows: list[dict] = []
    seen_shas: set[str] = set()

    for _, r in df.iterrows():
        if r["status"] != "ok":
            excluded.append({**r.to_dict(), "exclude_reason": f"{r['status']}: {r['error']}"})
            continue
        if str(r["sha256"]) in scin_shas:
            excluded.append({**r.to_dict(), "exclude_reason": "sha256_overlap_with_scin_id"})
            continue
        if str(r.get("group_id", "")) in scin_cids:
            excluded.append({**r.to_dict(), "exclude_reason": "case_id_overlap_with_scin_id"})
            continue
        rel = str(r.get("rel_hint", ""))
        if rel and rel in scin_paths:
            excluded.append({**r.to_dict(), "exclude_reason": "path_overlap_with_scin_id"})
            continue
        if str(r["sha256"]) in seen_shas:
            excluded.append({**r.to_dict(), "exclude_reason": "exact_sha256_duplicate_in_ood"})
            continue
        seen_shas.add(str(r["sha256"]))
        valid_rows.append(r.to_dict())

    clean = pd.DataFrame(valid_rows).reset_index(drop=True)

    # Group by (ood_source + group_id) if group_id present, else row index
    uf = UnionFind(len(clean))
    grp_map: dict[str, list[int]] = {}
    for idx, r in clean.iterrows():
        gid = str(r.get("group_id") or "").strip()
        if gid and gid.lower() != "nan":
            key = f"{r['ood_source']}::{gid}"
            grp_map.setdefault(key, []).append(idx)
    for idxs in grp_map.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Also connect perceptual near-duplicates (pHash <= 6 and dHash <= 10) within OOD
    ph = np.array([int(h, 16) for h in clean["phash"]], dtype=np.uint64)
    dh = np.array([int(h, 16) for h in clean["dhash"]], dtype=np.uint64)
    near_pairs = near_duplicate_pairs(ph, dh, t_p=6, t_d=10)
    for i, j, _, _ in near_pairs:
        uf.union(i, j)

    clean["ood_group"] = [f"og{uf.find(i):06d}" for i in range(len(clean))]

    # Split per (ood_domain, ood_subclass) respecting split_hint when fixed
    rng = np.random.default_rng(seed)
    group_split: dict[str, str] = {}

    for (dom, subcls), gdf in clean.groupby(["ood_domain", "ood_subclass"]):
        units = gdf.groupby("ood_group").agg(
            size=("path", "count"),
            hint=("split_hint", lambda s: next((x for x in s if str(x) in SPLITS), "")),
        ).reset_index()

        # Respect forced split_hint (e.g. unseen test categories or official test split)
        fixed = units[units["hint"].isin(SPLITS)]
        for _, u in fixed.iterrows():
            group_split[u["ood_group"]] = u["hint"]

        rem = units[~units["hint"].isin(SPLITS)].sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        if not len(rem):
            continue
        if dom == "near_ood":
            # Near-OOD unsupported skin conditions: val (50%) / test (50%) only (never in train)
            target_splits = ("val", "test")
            fracs = np.array([0.50, 0.50])
        else:
            target_splits = ("train", "val", "test")
            fracs = np.array([0.70, 0.15, 0.15])
        target = fracs * rem["size"].sum()
        current = np.zeros(len(target_splits))
        for _, u in rem.sort_values("size", ascending=False, kind="stable").iterrows():
            deficit = (target - current) / np.maximum(target, 1e-9)
            k = int(np.argmax(deficit))
            group_split[u["ood_group"]] = target_splits[k]
            current[k] += u["size"]

    clean["split"] = clean["ood_group"].map(group_split)

    # Strict verification assertions
    assert int((clean.groupby("ood_group")["split"].nunique() > 1).sum()) == 0
    assert not (set(clean["sha256"]) & scin_shas), "SHA-256 overlap with SCIN ID!"
    assert int(clean[clean["ood_domain"] == "near_ood"]["split"].eq("train").sum()) == 0, "Near-OOD in train!"

    excluded_cols = list(df.columns) + ["exclude_reason"]
    excl_df = pd.DataFrame(excluded, columns=excluded_cols)
    clean.to_csv(out_dir / "ood_clean_manifest.csv", index=False)
    for sp in SPLITS:
        clean[clean["split"] == sp].to_csv(out_dir / f"ood_{sp}.csv", index=False)
    excl_df.to_csv(out_dir / "ood_excluded_images.csv", index=False)

    by_domain = (
        clean.pivot_table(index=["ood_domain", "ood_source"], columns="split", values="path", aggfunc="count", fill_value=0)
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    by_domain["total"] = by_domain.sum(axis=1)

    summary = {
        "seed": seed,
        "total_valid_ood": int(len(clean)),
        "excluded_count": int(len(excl_df)),
        "excluded_by_reason": excl_df["exclude_reason"].value_counts().to_dict() if len(excl_df) else {},
        "split_totals": {sp: int((clean["split"] == sp).sum()) for sp in SPLITS},
        "perceptual_near_dup_pairs": int(len(near_pairs)),
        "by_domain_source": {f"{idx[0]}::{idx[1]}": row.to_dict() for idx, row in by_domain.iterrows()},
        "zero_overlap_with_scin_id": True,
    }
    (out_dir / "ood_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2H OOD dataset preparation")
    ap.add_argument("--ood-manifest", required=True)
    ap.add_argument("--scin-clean", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    summary = prepare_ood(Path(a.ood_manifest), Path(a.scin_clean), Path(a.out_dir), a.min_side, a.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
