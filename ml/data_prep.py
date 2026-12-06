"""
Phase 2 - Dataset preparation for the local skin-condition image classifier.

Educational / research use only. This tool prepares data; it does NOT train a
model and it never contacts any external AI API or network service.

Dependencies: numpy, pandas, Pillow (all available in Google Colab and in the
project's existing .venv). No scikit-learn / imagehash required.

Pipeline (``run`` command):
    1. Collect images      folder layout (root/<class>/...) or metadata CSV
    2. Integrity check     decode + verify, min resolution, format, EXIF
    3. Hashing             SHA-256 (exact) + dHash/pHash (perceptual)
    4. Duplicates          exact + near-duplicate clusters, label conflicts
    5. Statistics          class distribution, image sizes, sources
    6. Split               stratified, GROUP-aware train/val/test split
    7. Leakage check       groups, exact hashes, near-duplicates across splits
    Outputs are CSV/JSON reports in --out. Source images are never modified,
    moved or deleted; problem files are only flagged.

Examples:
    # Folder layout: dataset/<class_name>/*.jpg
    python ml/data_prep.py run --root /content/dataset --out /content/prep

    # HAM10000 (metadata CSV with lesion_id groups)
    python ml/data_prep.py run --preset ham10000 \
        --metadata /content/ham/HAM10000_metadata.csv \
        --root /content/ham --out /content/prep

    # Re-check an existing split for leakage
    python ml/data_prep.py check --out /content/prep
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PRESETS = {
    # HAM10000: lesion_id groups multiple images of the same lesion -> must
    # stay in one split to avoid leakage.
    "ham10000": {"image_col": "image_id", "label_col": "dx", "group_col": "lesion_id"},
}

# Large but sane limit; protects against decompression-bomb images.
Image.MAX_IMAGE_PIXELS = 100_000_000


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class PrepConfig:
    root: str
    out: str
    metadata: str | None = None
    image_col: str | None = None
    label_col: str | None = None
    group_col: str | None = None
    min_side: int = 64
    phash_threshold: int = 6
    dhash_threshold: int = 10
    dedupe_exact: bool = True
    conflict_policy: str = "exclude"  # exclude | keep
    min_images_per_class: int = 0
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42
    workers: int = 8
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Step 1 - collection
# --------------------------------------------------------------------------
def _is_hidden(p: Path) -> bool:
    return any(part.startswith(".") for part in p.parts)


def collect_from_folders(root: Path) -> tuple[pd.DataFrame, dict]:
    """root/<class_name>/**/<image>. Class name = first-level folder."""
    rows, skipped = [], 0
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not class_dirs:
        raise SystemExit(f"No class sub-folders found in {root}")
    for cdir in class_dirs:
        for p in sorted(cdir.rglob("*")):
            if not p.is_file() or _is_hidden(p.relative_to(root)):
                continue
            if p.suffix.lower() not in SUPPORTED_EXTS:
                skipped += 1
                continue
            rows.append({"path": str(p), "label": cdir.name, "group_id": None})
    info = {"layout": "folders", "class_folders": [d.name for d in class_dirs],
            "skipped_non_image_files": skipped}
    return pd.DataFrame(rows), info


def collect_from_csv(root: Path, csv_path: Path, image_col: str, label_col: str,
                     group_col: str | None) -> tuple[pd.DataFrame, dict]:
    """Metadata CSV; image_col may be a file name, relative path or stem."""
    meta = pd.read_csv(csv_path)
    for col in [image_col, label_col] + ([group_col] if group_col else []):
        if col not in meta.columns:
            raise SystemExit(f"Column '{col}' not in {csv_path}. Columns: {list(meta.columns)}")

    by_stem: dict[str, list[Path]] = {}
    by_rel: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            by_stem.setdefault(p.stem, []).append(p)
            by_rel[p.relative_to(root).as_posix()] = p

    rows, missing, ambiguous = [], [], 0
    for _, r in meta.iterrows():
        key = str(r[image_col]).strip()
        p = by_rel.get(key.replace("\\", "/"))
        if p is None:
            cands = by_stem.get(Path(key).stem, [])
            if len(cands) > 1:
                ambiguous += 1  # e.g. same image shipped in two folders
            p = sorted(cands)[0] if cands else None
        if p is None:
            missing.append(key)
            continue
        gid = r[group_col] if group_col else None
        rows.append({"path": str(p), "label": str(r[label_col]).strip(),
                     "group_id": None if pd.isna(gid) else str(gid)})
    info = {"layout": "csv", "metadata_rows": int(len(meta)),
            "missing_image_files": len(missing), "missing_examples": missing[:20],
            "ambiguous_stems_resolved": ambiguous}
    return pd.DataFrame(rows), info


# --------------------------------------------------------------------------
# Step 2/3 - integrity + hashing
# --------------------------------------------------------------------------
def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = np.sqrt(1.0 / n)
    return m


_DCT32 = _dct_matrix(32)


def _bits_to_int(bits: np.ndarray) -> int:
    v = 0
    for b in bits.flatten():
        v = (v << 1) | int(b)
    return v


def dhash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return _bits_to_int(g[:, 1:] > g[:, :-1])


def phash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT32 @ g @ _DCT32.T)[:8, :8]
    return _bits_to_int(low > np.median(low))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image(path: str, min_side: int) -> dict:
    rec = {"sha256": None, "file_size": None, "status": "ok", "error": "",
           "width": None, "height": None, "mode": None, "format": None,
           "exif_rotated": False, "dhash": None, "phash": None}
    try:
        rec["file_size"] = os.path.getsize(path)
        if rec["file_size"] == 0:
            rec.update(status="empty_file", error="0 bytes")
            return rec
        rec["sha256"] = _sha256(path)
        with Image.open(path) as im:
            im.verify()  # structural check
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                rec["format"] = im.format
                rec["mode"] = im.mode
                im.load()  # full decode (catches truncation)
                fixed = ImageOps.exif_transpose(im)
                rec["exif_rotated"] = fixed.size != im.size
                w, h = fixed.size
                rec["width"], rec["height"] = w, h
                if min(w, h) < min_side:
                    rec.update(status="too_small", error=f"min side {min(w, h)} < {min_side}")
                if fixed.mode not in ("RGB", "L"):
                    if fixed.mode in ("RGBA", "LA", "P"):
                        bg = Image.new("RGB", fixed.size, (255, 255, 255))
                        rgba = fixed.convert("RGBA")
                        bg.paste(rgba, mask=rgba.split()[-1])
                        fixed = bg
                    else:
                        fixed = fixed.convert("RGB")
                rec["dhash"] = f"{dhash(fixed):016x}"
                rec["phash"] = f"{phash(fixed):016x}"
    except Exception as e:  # noqa: BLE001 - any decode failure = corrupt
        rec.update(status="corrupt", error=f"{type(e).__name__}: {e}"[:300])
    return rec


def build_manifest(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    root = Path(cfg.root)
    paths = df["path"].tolist()
    total = len(paths)
    results = [None] * total
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as ex:
        for i, rec in enumerate(ex.map(lambda p: inspect_image(p, cfg.min_side), paths)):
            results[i] = rec
            if (i + 1) % 1000 == 0 or i + 1 == total:
                print(f"  inspected {i + 1}/{total}", flush=True)
    man = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    man.insert(1, "rel_path", [Path(p).relative_to(root).as_posix()
                               if Path(p).is_relative_to(root) else p for p in man["path"]])
    return man


# --------------------------------------------------------------------------
# Step 4 - duplicates
# --------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, a: int) -> int:
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return int(root)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def near_duplicate_pairs(ph: np.ndarray, dh: np.ndarray, t_p: int, t_d: int,
                         chunk: int = 256) -> list[tuple[int, int, int, int]]:
    """All (i, j, pdist, ddist), i<j, with pHash<=t_p AND dHash<=t_d."""
    n, pairs = len(ph), []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pd_ = _popcount(ph[s:e, None] ^ ph[None, :])
        dd_ = _popcount(dh[s:e, None] ^ dh[None, :])
        mask = (pd_ <= t_p) & (dd_ <= t_d)
        ii, jj = np.nonzero(mask)
        for a, b in zip(ii, jj):
            i = s + int(a)
            if int(b) > i:
                pairs.append((i, int(b), int(pd_[a, b]), int(dd_[a, b])))
    return pairs


def find_duplicates(man: pd.DataFrame, cfg: PrepConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    man = man.copy()
    man["dup_cluster"] = None
    man["excluded"] = man["status"] != "ok"
    man["exclude_reason"] = np.where(man["excluded"], man["status"], "")

    ok_idx = man.index[man["status"] == "ok"].to_numpy()
    sub = man.loc[ok_idx]
    uf = UnionFind(len(ok_idx))

    # exact duplicates (same bytes)
    pos = {int(g): i for i, g in enumerate(ok_idx)}
    for _, grp in sub.groupby("sha256").groups.items():
        locs = [pos[int(g)] for g in grp]
        for other in locs[1:]:
            uf.union(locs[0], other)

    # near duplicates (perceptual)
    ph = np.array([int(h, 16) for h in sub["phash"]], dtype=np.uint64)
    dh = np.array([int(h, 16) for h in sub["dhash"]], dtype=np.uint64)
    pairs = near_duplicate_pairs(ph, dh, cfg.phash_threshold, cfg.dhash_threshold)
    for i, j, _, _ in pairs:
        uf.union(i, j)

    roots = np.array([uf.find(i) for i in range(len(ok_idx))])
    man.loc[ok_idx, "dup_cluster"] = [f"c{r:06d}" for r in roots]

    pair_rows = []
    for i, j, pdist, ddist in pairs:
        a, b = man.loc[ok_idx[i]], man.loc[ok_idx[j]]
        pair_rows.append({"rel_path_a": a["rel_path"], "rel_path_b": b["rel_path"],
                          "label_a": a["label"], "label_b": b["label"],
                          "phash_dist": pdist, "dhash_dist": ddist,
                          "exact": a["sha256"] == b["sha256"],
                          "cross_label": a["label"] != b["label"]})
    pairs_df = pd.DataFrame(pair_rows, columns=["rel_path_a", "rel_path_b", "label_a", "label_b",
                                                "phash_dist", "dhash_dist", "exact", "cross_label"])

    # label conflicts: one duplicate cluster carrying >1 label
    ok = man.loc[ok_idx]
    labels_per_cluster = ok.groupby("dup_cluster")["label"].nunique()
    conflict_clusters = set(labels_per_cluster[labels_per_cluster > 1].index)
    if cfg.conflict_policy == "exclude" and conflict_clusters:
        m = man["dup_cluster"].isin(conflict_clusters)
        man.loc[m, "excluded"] = True
        man.loc[m, "exclude_reason"] = "label_conflict"

    # exact duplicates with same label: keep first copy only
    n_exact_removed = 0
    if cfg.dedupe_exact:
        still = man[~man["excluded"]]
        dup_mask = still.duplicated(subset=["sha256", "label"], keep="first")
        drop_idx = still.index[dup_mask]
        man.loc[drop_idx, "excluded"] = True
        man.loc[drop_idx, "exclude_reason"] = "exact_duplicate"
        n_exact_removed = int(len(drop_idx))

    cluster_sizes = ok.groupby("dup_cluster").size()
    info = {
        "exact_duplicate_groups": int((ok.groupby("sha256").size() > 1).sum()),
        "exact_duplicate_copies_excluded": n_exact_removed,
        "near_duplicate_pairs": int(len(pairs_df)),
        "cross_label_pairs": int(pairs_df["cross_label"].sum()) if len(pairs_df) else 0,
        "duplicate_clusters_size_gt1": int((cluster_sizes > 1).sum()),
        "label_conflict_clusters": len(conflict_clusters),
        "label_conflict_policy": cfg.conflict_policy,
        "phash_threshold": cfg.phash_threshold,
        "dhash_threshold": cfg.dhash_threshold,
    }
    return man, pairs_df, info


# --------------------------------------------------------------------------
# Step 5 - statistics
# --------------------------------------------------------------------------
def dataset_statistics(man: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    usable = man[~man["excluded"]]
    counts = usable["label"].value_counts().sort_index()
    dist = pd.DataFrame({
        "label": counts.index,
        "images": counts.values,
        "percent": (100 * counts.values / max(1, counts.sum())).round(2),
        "groups": [usable.loc[usable["label"] == c, "group_id"].nunique() for c in counts.index],
        "dup_clusters": [usable.loc[usable["label"] == c, "dup_cluster"].nunique() for c in counts.index],
    })
    status_counts = man["status"].value_counts().to_dict()
    excl = man.loc[man["excluded"], "exclude_reason"].value_counts().to_dict()
    sizes = usable[["width", "height"]].astype(float)
    stats = {
        "total_collected": int(len(man)),
        "usable_images": int(len(usable)),
        "num_classes": int(len(counts)),
        "status_counts": {k: int(v) for k, v in status_counts.items()},
        "excluded_by_reason": {k: int(v) for k, v in excl.items()},
        "imbalance_ratio_max_over_min": (float(counts.max() / counts.min()) if len(counts) else None),
        "largest_class": (str(counts.idxmax()) if len(counts) else None),
        "smallest_class": (str(counts.idxmin()) if len(counts) else None),
        "width": sizes["width"].describe().round(1).to_dict() if len(usable) else {},
        "height": sizes["height"].describe().round(1).to_dict() if len(usable) else {},
        "formats": usable["format"].value_counts().to_dict(),
        "modes": usable["mode"].value_counts().to_dict(),
        "exif_rotated_images": int(usable["exif_rotated"].sum()),
        "has_group_ids": bool(usable["group_id"].notna().any()),
    }
    return dist, stats


# --------------------------------------------------------------------------
# Step 6 - group-aware stratified split
# --------------------------------------------------------------------------
SPLITS = ("train", "val", "test")


def group_stratified_split(man: pd.DataFrame, cfg: PrepConfig) -> tuple[pd.DataFrame, list[str]]:
    """Units = union of (group_id) and (duplicate cluster); a unit never spans splits."""
    warns: list[str] = []
    data = man[~man["excluded"]].copy().reset_index()

    if cfg.min_images_per_class > 0:
        counts = data["label"].value_counts()
        small = counts[counts < cfg.min_images_per_class].index.tolist()
        if small:
            warns.append(f"Dropped classes below {cfg.min_images_per_class} images: {small}")
            data = data[~data["label"].isin(small)].reset_index(drop=True)

    # data has a fresh RangeIndex, so .groups labels == positions
    uf = UnionFind(len(data))
    for key in ("group_id", "dup_cluster"):
        filt = data[data[key].notna()]
        for _, rows in filt.groupby(key).groups.items():
            rows = list(rows)
            for k in rows[1:]:
                uf.union(int(rows[0]), int(k))
    data["unit"] = [uf.find(i) for i in range(len(data))]

    units = (data.groupby("unit")
             .agg(size=("label", "size"),
                  label=("label", lambda s: sorted(s.value_counts()[s.value_counts() == s.value_counts().max()].index)[0]),
                  n_labels=("label", "nunique"))
             .reset_index())
    mixed = int((units["n_labels"] > 1).sum())
    if mixed:
        warns.append(f"{mixed} units contain more than one label (kept together, stratified by majority label)")

    fracs = np.array([cfg.train_frac, cfg.val_frac, cfg.test_frac], dtype=float)
    fracs = fracs / fracs.sum()
    rng = np.random.default_rng(cfg.seed)
    assign: dict[int, str] = {}
    for label, grp in units.groupby("label"):
        g = grp.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        g = g.sort_values("size", ascending=False, kind="stable")
        target = fracs * g["size"].sum()
        current = np.zeros(3)
        for _, u in g.iterrows():
            # put each unit where the relative deficit is largest
            deficit = (target - current) / np.maximum(target, 1e-9)
            k = int(np.argmax(deficit))
            assign[int(u["unit"])] = SPLITS[k]
            current[k] += u["size"]
        if len(g) < 3:
            warns.append(f"Class '{label}' has only {len(g)} independent unit(s); it cannot appear in all splits")

    data["split"] = data["unit"].map(assign)
    data["unit_id"] = [f"u{u:06d}" for u in data["unit"]]
    cols = ["rel_path", "path", "label", "split", "unit_id", "group_id", "dup_cluster", "sha256"]
    return data[cols], warns


def class_weights(splits: pd.DataFrame, labels: list[str]) -> dict[str, float]:
    """'balanced' weights from the TRAIN split only: n / (k * n_c)."""
    tr = splits[splits["split"] == "train"]["label"].value_counts()
    n, k = tr.sum(), len(labels)
    return {c: (round(float(n / (k * tr[c])), 6) if tr.get(c, 0) > 0 else None) for c in labels}


# --------------------------------------------------------------------------
# Step 7 - leakage check
# --------------------------------------------------------------------------
def leakage_check(splits: pd.DataFrame, pairs: pd.DataFrame | None) -> dict:
    def spanning(col: str) -> list[str]:
        s = splits[splits[col].notna()].groupby(col)["split"].nunique()
        return s[s > 1].index.astype(str).tolist()

    issues = {
        "group_ids_across_splits": spanning("group_id"),
        "sha256_across_splits": spanning("sha256"),
        "dup_clusters_across_splits": spanning("dup_cluster"),
        "near_duplicate_pairs_across_splits": [],
    }
    if pairs is not None and len(pairs):
        where = dict(zip(splits["rel_path"], splits["split"]))
        for _, p in pairs.iterrows():
            a, b = where.get(p["rel_path_a"]), where.get(p["rel_path_b"])
            if a and b and a != b:
                issues["near_duplicate_pairs_across_splits"].append([p["rel_path_a"], p["rel_path_b"]])

    labels = sorted(splits["label"].unique())
    present = splits.groupby("split")["label"].apply(set).to_dict()
    missing = {s: sorted(set(labels) - present.get(s, set())) for s in SPLITS}
    missing = {s: m for s, m in missing.items() if m}

    leak_found = any(len(v) for v in issues.values())
    return {
        "passed": not leak_found,
        "counts": {k: len(v) for k, v in issues.items()},
        "examples": {k: v[:20] for k, v in issues.items()},
        "classes_missing_from_split": missing,  # warning, not leakage
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def run(cfg: PrepConfig) -> int:
    root, out = Path(cfg.root).resolve(), Path(cfg.out).resolve()
    cfg.root = str(root)
    if not root.is_dir():
        raise SystemExit(f"Dataset root not found: {root}")
    if out == root or root in out.parents:
        raise SystemExit("--out must be outside the dataset root (source data is never written to)")
    if abs(cfg.train_frac + cfg.val_frac + cfg.test_frac - 1.0) > 1e-6:
        raise SystemExit("train/val/test fractions must sum to 1.0")
    out.mkdir(parents=True, exist_ok=True)

    print("[1/7] Collecting images ...")
    if cfg.metadata:
        if not (cfg.image_col and cfg.label_col):
            raise SystemExit("--metadata requires --image-col and --label-col (or --preset)")
        df, collect_info = collect_from_csv(root, Path(cfg.metadata), cfg.image_col,
                                            cfg.label_col, cfg.group_col)
    else:
        df, collect_info = collect_from_folders(root)
    if df.empty:
        raise SystemExit("No images collected.")
    print(f"      {len(df)} images")

    print("[2-3/7] Integrity check + hashing ...")
    man = build_manifest(df, cfg)

    print("[4/7] Duplicate detection ...")
    man, pairs, dup_info = find_duplicates(man, cfg)

    print("[5/7] Statistics ...")
    dist, stats = dataset_statistics(man)

    print("[6/7] Group-aware stratified split ...")
    splits, split_warnings = group_stratified_split(man, cfg)
    labels = sorted(splits["label"].unique())
    split_table = (splits.pivot_table(index="label", columns="split", values="rel_path",
                                      aggfunc="count", fill_value=0)
                   .reindex(columns=list(SPLITS), fill_value=0))
    split_table["total"] = split_table.sum(axis=1)

    print("[7/7] Leakage check ...")
    leak = leakage_check(splits, pairs)

    # ---- write outputs ----
    man.to_csv(out / "manifest.csv", index=False)
    man[man["excluded"]].to_csv(out / "excluded_images.csv", index=False)
    pairs.to_csv(out / "duplicate_pairs.csv", index=False)
    dist.to_csv(out / "class_distribution.csv", index=False)
    splits.to_csv(out / "splits.csv", index=False)
    split_table.to_csv(out / "split_summary.csv")
    _write_json(out / "labels.json", {"classes": labels,
                                      "class_to_index": {c: i for i, c in enumerate(labels)}})
    _write_json(out / "class_weights_train.json", class_weights(splits, labels))
    _write_json(out / "leakage_report.json", leak)
    summary = {
        "config": asdict(cfg),
        "collection": collect_info,
        "statistics": stats,
        "duplicates": dup_info,
        "split_warnings": split_warnings,
        "leakage_passed": leak["passed"],
    }
    _write_json(out / "summary.json", summary)

    print("\n=== Summary ===")
    print(f"collected: {stats['total_collected']}  usable: {stats['usable_images']}  "
          f"classes: {stats['num_classes']}")
    print(f"excluded: {stats['excluded_by_reason']}")
    print(f"duplicates: {dup_info}")
    print(split_table.to_string())
    for w in split_warnings:
        print(f"WARNING: {w}")
    if leak["classes_missing_from_split"]:
        print(f"WARNING: classes missing from splits: {leak['classes_missing_from_split']}")
    print(f"leakage check: {'PASSED' if leak['passed'] else 'FAILED'} {leak['counts']}")
    print(f"reports written to: {out}")
    return 0 if leak["passed"] else 2


def check(out_dir: str) -> int:
    out = Path(out_dir)
    splits = pd.read_csv(out / "splits.csv", dtype=str)
    pairs_path = out / "duplicate_pairs.csv"
    pairs = pd.read_csv(pairs_path, dtype=str) if pairs_path.exists() else None
    leak = leakage_check(splits, pairs)
    print(json.dumps(leak, indent=2))
    return 0 if leak["passed"] else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Skin dataset preparation (no training, no network).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="full preparation pipeline")
    r.add_argument("--root", required=True, help="dataset root (images are only read)")
    r.add_argument("--out", required=True, help="output folder for reports (outside root)")
    r.add_argument("--metadata", help="metadata CSV (optional; otherwise folder layout)")
    r.add_argument("--preset", choices=sorted(PRESETS), help="column preset for --metadata")
    r.add_argument("--image-col")
    r.add_argument("--label-col")
    r.add_argument("--group-col", help="patient/lesion id column (strongly recommended)")
    r.add_argument("--min-side", type=int, default=64)
    r.add_argument("--phash-threshold", type=int, default=6)
    r.add_argument("--dhash-threshold", type=int, default=10)
    r.add_argument("--keep-exact-duplicates", action="store_true")
    r.add_argument("--conflict-policy", choices=["exclude", "keep"], default="exclude")
    r.add_argument("--min-images-per-class", type=int, default=0)
    r.add_argument("--train", type=float, default=0.70)
    r.add_argument("--val", type=float, default=0.15)
    r.add_argument("--test", type=float, default=0.15)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--workers", type=int, default=8)

    c = sub.add_parser("check", help="re-run leakage check on an existing --out folder")
    c.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.out)

    preset = PRESETS.get(a.preset, {}) if a.preset else {}
    cfg = PrepConfig(
        root=a.root, out=a.out, metadata=a.metadata,
        image_col=a.image_col or preset.get("image_col"),
        label_col=a.label_col or preset.get("label_col"),
        group_col=a.group_col or preset.get("group_col"),
        min_side=a.min_side, phash_threshold=a.phash_threshold,
        dhash_threshold=a.dhash_threshold, dedupe_exact=not a.keep_exact_duplicates,
        conflict_policy=a.conflict_policy, min_images_per_class=a.min_images_per_class,
        train_frac=a.train, val_frac=a.val, test_frac=a.test, seed=a.seed, workers=a.workers,
    )
    return run(cfg)


if __name__ == "__main__":
    sys.exit(main())
