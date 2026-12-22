"""Holdout evaluation script for synthetic Test split and real sampleimages.zip."""
import json
import math
import os
import subprocess
import sys
import time


def match_detections(gt_coins, pred_coins, tol_px=12.0):
    used = [False] * len(pred_coins)
    tp = 0
    cls_correct = 0
    confusion = {}
    for gc in gt_coins:
        gy, gx, gv = gc["cy"], gc["cx"], gc["val"]
        best_j = -1
        best_d = tol_px
        for j, (py, px, pv) in enumerate(pred_coins):
            if used[j]:
                continue
            d = math.hypot(gy - py, gx - px)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            used[best_j] = True
            tp += 1
            pv = pred_coins[best_j][2]
            if pv == gv:
                cls_correct += 1
            key = f"{gv}->{pv}"
            confusion[key] = confusion.get(key, 0) + 1
    fp = len(pred_coins) - tp
    fn = len(gt_coins) - tp
    return tp, fp, fn, cls_correct, confusion


def evaluate_all(project_dir: str, data_dir: str, sample_dir: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("solution", os.path.join(project_dir, "solution.py"))
    solution = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solution)

    report = {"synthetic_test": [], "sample_groups": []}

    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path))
        tot_tp = tot_fp = tot_fn = tot_cc = tot_exact = 0
        test_entries = manifest["splits"]["test"]
        for entry in test_entries:
            jpg_bytes = open(os.path.join(data_dir, entry["file"]), "rb").read()
            t0 = time.perf_counter()
            pred_sum, dets = solution.solve_jpeg_bytes(jpg_bytes, return_details=True)
            dt = time.perf_counter() - t0
            tp, fp, fn, cc, _ = match_detections(entry["coins"], dets)
            tot_tp += tp; tot_fp += fp; tot_fn += fn; tot_cc += cc
            exact = pred_sum == entry["total_sum"]
            tot_exact += int(exact)
            report["synthetic_test"].append({
                "file": entry["file"],
                "group": entry["group"],
                "jpeg_quality": entry["jpeg_quality"],
                "pred_sum": pred_sum,
                "true_sum": entry["total_sum"],
                "exact": exact,
                "tp": tp, "fp": fp, "fn": fn,
                "cls_acc_on_tp": round(cc / max(1, tp), 4),
                "time_s": round(dt, 3),
            })
        prec = tot_tp / max(1, tot_tp + tot_fp)
        rec = tot_tp / max(1, tot_tp + tot_fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        report["synthetic_test_summary"] = {
            "scenes": len(test_entries),
            "exact_match_scenes": tot_exact,
            "detection_precision": round(prec, 5),
            "detection_recall": round(rec, 5),
            "detection_f1": round(f1, 5),
            "classification_accuracy_on_tp": round(tot_cc / max(1, tot_tp), 5),
        }

    sol_path = os.path.join(project_dir, "solution.py")
    exact_real = 0
    for g in range(1, 7):
        in_path = os.path.join(sample_dir, f"group-{g}.in")
        ans_path = os.path.join(sample_dir, f"group-{g}.ans")
        if not os.path.exists(in_path):
            continue
        ans = int(open(ans_path).read().strip())
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, "-I", sol_path], stdin=open(in_path, "rb"), capture_output=True, text=True, check=True)
        dt = time.perf_counter() - t0
        pred = int(res.stdout.strip())
        ok = pred == ans
        exact_real += int(ok)
        report["sample_groups"].append({
            "group": g, "pred": pred, "ans": ans, "diff": pred - ans, "pass": ok, "time_s": round(dt, 3),
        })
    report["sample_exact_match"] = f"{exact_real}/6"
    return report
