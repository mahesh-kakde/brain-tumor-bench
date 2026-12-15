"""provenance and overlap audit for kaggle and figshare datasets.

checks sha-256 exact matches and multi-threshold 64-bit phash near-duplicates
for both (1) kaggle training vs figshare and (2) kaggle training vs testing,
reporting unique overlapping images and same-class vs cross-class counts.
"""

import os
import json
import hashlib
import argparse
from collections import defaultdict

import numpy as np
import imagehash
from PIL import Image

DEFAULT_THRESHOLDS = (0, 2, 4, 6, 8, 10)
KAGGLE_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
FIGSHARE_CLASSES = ["glioma", "meningioma", "pituitary"]

# lookup table for fast byte-wise popcount on 64-bit phash xor values
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_file(path):
    """compute sha-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_images(base_dir, classes):
    """return list of (relative_path, full_path, class_name) tuples."""
    images = []
    if not base_dir or not os.path.isdir(base_dir):
        return images
    for cls in classes:
        cls_dir = os.path.join(base_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            full = os.path.join(cls_dir, fname)
            if os.path.isfile(full):
                images.append((f"{cls}/{fname}", full, cls))
    return images


def compute_sha256_matches(images_a, images_b):
    """find exact byte-level duplicates between two collected image lists."""
    index_b = defaultdict(list)
    for rel, full, _ in images_b:
        index_b[sha256_file(full)].append(rel)

    matches = []
    for rel_a, full_a, _ in images_a:
        digest = sha256_file(full_a)
        for rel_b in index_b.get(digest, ()):
            matches.append({"a": rel_a, "b": rel_b, "sha256": digest})
    return matches


def compute_phashes(images):
    """compute 64-bit phashes as (uint64_array, valid_rels, valid_classes)."""
    hashes, rels, classes = [], [], []
    for rel, full, cls in images:
        try:
            ph = imagehash.phash(Image.open(full).convert("L"))
            hashes.append(int(str(ph), 16))
            rels.append(rel)
            classes.append(cls)
        except Exception as e:
            print(f"  warning: could not hash {rel}: {e}")
    return np.array(hashes, dtype=np.uint64), rels, classes


def hamming_matrix(hashes_a, hashes_b):
    """compute pairwise hamming distances (len_a, len_b) between uint64 hashes."""
    if len(hashes_a) == 0 or len(hashes_b) == 0:
        return np.empty((len(hashes_a), len(hashes_b)), dtype=np.uint8)
    xor = np.bitwise_xor(hashes_a[:, None], hashes_b[None, :])
    bytes_view = xor.view(np.uint8).reshape(xor.shape + (8,))
    return _POPCOUNT_LUT[bytes_view].sum(axis=-1, dtype=np.uint8)


def summarize_thresholds(dists, rels_a, cls_a, rels_b, cls_b, thresholds, detail_threshold=4):
    """summarize pair counts, class consistency, and unique images per threshold."""
    n_a, n_b = len(rels_a), len(rels_b)
    same_cls = np.array(cls_a)[:, None] == np.array(cls_b)[None, :]

    per_threshold = {}
    for th in thresholds:
        mask = dists <= th
        pairs = int(mask.sum())
        same = int((mask & same_cls).sum())
        uniq_a = int(mask.any(axis=1).sum()) if n_a else 0
        uniq_b = int(mask.any(axis=0).sum()) if n_b else 0
        per_threshold[f"le_{th}"] = {
            "threshold": int(th),
            "pairs": pairs,
            "same_class_pairs": same,
            "cross_class_pairs": pairs - same,
            "unique_a": uniq_a,
            "unique_a_pct": round(100.0 * uniq_a / n_a, 2) if n_a else 0.0,
            "unique_b": uniq_b,
            "unique_b_pct": round(100.0 * uniq_b / n_b, 2) if n_b else 0.0,
        }

    # collect strictest sample pairs for inspection
    hits = np.argwhere(dists <= detail_threshold)
    samples = [
        {"a": rels_a[i], "b": rels_b[j], "phash_distance": int(dists[i, j])}
        for i, j in hits
    ]
    samples.sort(key=lambda x: (x["phash_distance"], x["a"], x["b"]))
    return per_threshold, samples[:50]


def audit_pair(label, images_a, images_b, hashes_a, rels_a, cls_a,
               hashes_b, rels_b, cls_b, thresholds, detail_threshold=4):
    """run sha-256 and phash overlap audit for one dataset pair."""
    print(f"\n--- {label} ({len(images_a)} vs {len(images_b)} images) ---")
    exact = compute_sha256_matches(images_a, images_b)
    print(f"  exact sha-256 matches: {len(exact)}")

    dists = hamming_matrix(hashes_a, hashes_b)
    summary, samples = summarize_thresholds(
        dists, rels_a, cls_a, rels_b, cls_b, thresholds, detail_threshold
    )
    for key, row in summary.items():
        print(
            f"  dist <= {row['threshold']:2d}: pairs={row['pairs']:5d} "
            f"(same={row['same_class_pairs']:5d}, cross={row['cross_class_pairs']:4d}) | "
            f"uniq_a={row['unique_a']}/{len(rels_a)} ({row['unique_a_pct']:.1f}%) | "
            f"uniq_b={row['unique_b']}/{len(rels_b)} ({row['unique_b_pct']:.1f}%)"
        )

    return {
        "n_a": len(images_a),
        "n_b": len(images_b),
        "exact_sha256_matches": len(exact),
        "exact_matches_detail": exact[:50],
        "phash_thresholds": summary,
        "detail_threshold": int(detail_threshold),
        "near_duplicates_detail": samples,
    }


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="audit dataset overlap via sha-256 and phash")
    parser.add_argument("--kaggle-train", default=os.path.join(project_root, "data", "kaggle", "Training"))
    parser.add_argument("--kaggle-test", default=os.path.join(project_root, "data", "kaggle", "Testing"))
    parser.add_argument("--figshare", default=os.path.join(project_root, "data", "figshare", "processed"))
    parser.add_argument("--out", default=os.path.join(project_root, "results", "audit_log.json"))
    parser.add_argument("--detail-threshold", type=int, default=4)
    args = parser.parse_args()

    print("collecting image paths...")
    k_train = collect_images(args.kaggle_train, KAGGLE_CLASSES)
    k_test = collect_images(args.kaggle_test, KAGGLE_CLASSES)
    figshare = collect_images(args.figshare, FIGSHARE_CLASSES)
    print(f"  kaggle train: {len(k_train)} | kaggle test: {len(k_test)} | figshare: {len(figshare)}")

    print("\ncomputing perceptual hashes...")
    h_tr, rel_tr, cls_tr = compute_phashes(k_train)
    h_te, rel_te, cls_te = compute_phashes(k_test)
    h_fg, rel_fg, cls_fg = compute_phashes(figshare)

    results = {}
    if figshare:
        results["kaggle_train_vs_figshare"] = audit_pair(
            "kaggle train vs figshare",
            k_train, figshare, h_tr, rel_tr, cls_tr,
            h_fg, rel_fg, cls_fg, DEFAULT_THRESHOLDS, args.detail_threshold,
        )
    if k_test:
        results["kaggle_train_vs_kaggle_test"] = audit_pair(
            "kaggle train vs kaggle test",
            k_train, k_test, h_tr, rel_tr, cls_tr,
            h_te, rel_te, cls_te, DEFAULT_THRESHOLDS, args.detail_threshold,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\naudit log saved to: {args.out}")


if __name__ == "__main__":
    main()