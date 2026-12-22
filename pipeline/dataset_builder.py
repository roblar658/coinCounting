"""Deduplicated template extraction & leak-free Train / Validation / Test builder."""
import hashlib
import io
import json
import os
import random
import numpy as np
from PIL import Image
from scipy import ndimage


def _perceptual_dhash(gray_patch: np.ndarray, size: int = 8) -> str:
    im = Image.fromarray(np.clip(gray_patch, 0, 255).astype(np.uint8)).resize(
        (size + 1, size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(im, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def extract_and_deduplicate_templates(sample_dir: str):
    """Extract isolated RGBA templates ONLY from group-1.in & group-4.in and split by phase clusters."""
    raw_templates = {1: [], 5: [], 10: []}
    rgb_priors = {
        1: np.array([224.1, 173.7, 134.3]),
        5: np.array([219.5, 208.3, 121.1]),
        10: np.array([214.4, 182.0, 99.2]),
    }

    for fname, only_one in [("group-4.in", False), ("group-1.in", True)]:
        path = os.path.join(sample_dir, fname)
        arr = np.asarray(Image.open(path).convert("RGB"))
        mask = np.max(255 - arr, axis=2) > 25
        lab, _ = ndimage.label(mask)
        objs = ndimage.find_objects(lab)
        for idx, sl in enumerate(objs, 1):
            m = lab[sl] == idx
            area = int(m.sum())
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            if (
                3900 <= area <= 4600
                and 70 <= h <= 78
                and 70 <= w <= 78
                and sl[0].start > 5
                and sl[1].start > 5
                and sl[0].stop < 995
                and sl[1].stop < 995
            ):
                cy, cx = ndimage.center_of_mass(m)
                cy += sl[0].start
                cx += sl[1].start
                y0, x0 = int(round(cy)) - 40, int(round(cx)) - 40
                patch = arr[y0 : y0 + 80, x0 : x0 + 80].copy()
                if only_one:
                    val = 1
                else:
                    mean_rgb = arr[sl][m].mean(axis=0)
                    val = min(rgb_priors.keys(), key=lambda v: float(np.linalg.norm(mean_rgb - rgb_priors[v])))

                yy, xx = np.ogrid[:80, :80]
                r = np.hypot(yy - 39.5, xx - 39.5)
                rad_c = 36.5 if val == 1 else (36.8 if val == 5 else 37.0)
                alpha = np.clip((rad_c - r) * 255.0, 0, 255).astype(np.uint8)
                rgba = np.dstack([patch, alpha])

                raw_templates[val].append(
                    {
                        "rgba": rgba,
                        "sha256": hashlib.sha256(patch.tobytes()).hexdigest(),
                        "dhash": _perceptual_dhash(patch.mean(axis=2)),
                        "jpeg_phase": (int(round(cy)) % 8, int(round(cx)) % 8),
                        "source": fname,
                    }
                )

    dedup_stats = {}
    clustered_splits = {"train": {1: [], 5: [], 10: []}, "val": {1: [], 5: [], 10: []}, "test": {1: [], 5: [], 10: []}}

    for val, items in raw_templates.items():
        seen_sha = set()
        unique_exact = []
        for it in items:
            if it["sha256"] not in seen_sha:
                seen_sha.add(it["sha256"])
                unique_exact.append(it)

        phase_clusters = {}
        for it in unique_exact:
            phase_clusters.setdefault(it["jpeg_phase"], []).append(it)
        clusters = list(phase_clusters.values())

        rng = random.Random(2026 + val)
        rng.shuffle(clusters)
        n_cl = len(clusters)
        if n_cl >= 3:
            n_val = max(1, int(round(0.15 * n_cl)))
            n_test = max(1, int(round(0.15 * n_cl)))
            n_train = max(1, n_cl - n_val - n_test)
        else:
            n_train, n_val = n_cl, 0

        split_clusters = {
            "train": clusters[:n_train],
            "val": clusters[n_train : n_train + n_val] or clusters[:1],
            "test": clusters[n_train + n_val :] or clusters[-1:],
        }
        for sp, cls in split_clusters.items():
            for cl in cls:
                clustered_splits[sp][val].append(cl[0]["rgba"])

        dedup_stats[str(val)] = {
            "raw_extracted": len(items),
            "after_exact_sha256": len(unique_exact),
            "unique_jpeg_phase_clusters": n_cl,
            "train_clusters": len(split_clusters["train"]),
            "val_clusters": len(split_clusters["val"]),
            "test_clusters": len(split_clusters["test"]),
        }

    return clustered_splits, dedup_stats


def _visible_stays_connected(owner_grid: np.ndarray, coin_id: int) -> bool:
    m = owner_grid == coin_id
    if int(m.sum()) < 140:
        return False
    _, n_cc = ndimage.label(m)
    return n_cc == 1


def synthesize_scene(templates_by_val, group_type: int, rng: random.Random, jpeg_quality: int = 85):
    canvas = Image.new("RGB", (1000, 1000), (255, 255, 255))
    owner = np.zeros((250, 250), dtype=np.int16)
    yy_s, xx_s = np.ogrid[:250, :250]

    only_one = group_type in (1, 2, 3)
    allow_rot = group_type in (2, 3, 5, 6)
    allow_overlap = group_type in (3, 6)

    n_target = rng.randint(145, 195) if allow_overlap else rng.randint(85, 110)
    placed = []

    attempts = 0
    max_attempts = n_target * 25
    while len(placed) < n_target and attempts < max_attempts:
        attempts += 1
        cy = rng.uniform(0.0, 999.0)
        cx = rng.uniform(0.0, 999.0)

        if not allow_overlap:
            if any((cy - py) ** 2 + (cx - px) ** 2 < 75.5 ** 2 for py, px, _, _ in placed):
                continue
        else:
            if any((cy - py) ** 2 + (cx - px) ** 2 < 24.0 ** 2 for py, px, _, _ in placed):
                continue

        cy_s, cx_s = cy / 4.0, cx / 4.0
        disk_s = ((yy_s - cy_s) ** 2 + (xx_s - cx_s) ** 2) <= (37.0 / 4.0) ** 2
        if allow_overlap:
            affected = np.unique(owner[disk_s])
            affected = affected[affected > 0]
            if len(affected) > 0:
                trial = owner.copy()
                trial[disk_s] = len(placed) + 1
                if not all(_visible_stays_connected(trial, int(cid)) for cid in affected):
                    continue
                owner = trial
            else:
                owner[disk_s] = len(placed) + 1
        else:
            owner[disk_s] = len(placed) + 1

        val = 1 if only_one else rng.choice((1, 5, 10))
        angle = rng.uniform(0.0, 360.0) if allow_rot else 0.0
        rgba = rng.choice(templates_by_val[val])
        coin_im = Image.fromarray(rgba, mode="RGBA")
        if angle != 0.0:
            coin_im = coin_im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
        canvas.paste(coin_im, (int(round(cx)) - 40, int(round(cy)) - 40), coin_im)
        placed.append((cy, cx, val, angle))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=jpeg_quality, subsampling="4:2:0")
    return buf.getvalue(), placed


def build_datasets(sample_dir: str, out_dir: str, scenes_per_group=(3, 1, 1)):
    os.makedirs(out_dir, exist_ok=True)
    splits, dedup_stats = extract_and_deduplicate_templates(sample_dir)

    manifest = {"deduplication": dedup_stats, "splits": {}}
    split_specs = [
        ("train", scenes_per_group[0], 10000),
        ("val", scenes_per_group[1], 20000),
        ("test", scenes_per_group[2], 30000),
    ]

    for sp_name, n_per_grp, seed_base in split_specs:
        sp_dir = os.path.join(out_dir, sp_name)
        os.makedirs(sp_dir, exist_ok=True)
        entries = []
        rng = random.Random(seed_base)
        for grp in range(1, 7):
            for k in range(n_per_grp):
                q = rng.choice((75, 80, 85, 90, 95))
                jpg, placed = synthesize_scene(splits[sp_name], grp, rng, jpeg_quality=q)
                fname = f"syn_{sp_name}_g{grp}_{k:02d}.jpg"
                with open(os.path.join(sp_dir, fname), "wb") as f:
                    f.write(jpg)
                entries.append(
                    {
                        "file": os.path.join(sp_name, fname),
                        "group": grp,
                        "jpeg_quality": q,
                        "total_sum": int(sum(p[2] for p in placed)),
                        "count": len(placed),
                        "coins": [
                            {"cy": round(p[0], 2), "cx": round(p[1], 2), "val": int(p[2])}
                            for p in placed
                        ],
                    }
                )
        manifest["splits"][sp_name] = entries

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
