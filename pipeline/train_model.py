"""Train YCbCr coin denomination classifier & calibrate v2 detector on Train/Val splits."""
import json
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from pipeline.preprocess import decode_to_arrays, build_foreground_mask


def extract_coin_features_from_split(data_dir: str, split_entries: list):
    """Extract above-occluder-free [med_Cb, med_Cr, q25_Cr, med_Y] features matching v2 inference."""
    dy_d, dx_d = np.mgrid[-16:17, -16:17]
    inner_m = (dy_d ** 2 + dx_d ** 2) <= 14.8 ** 2
    inner_dy, inner_dx = dy_d[inner_m], dx_d[inner_m]
    core_m = (dy_d ** 2 + dx_d ** 2) <= 13.0 ** 2
    core_dy, core_dx = dy_d[core_m], dx_d[core_m]

    excl_r2 = 19.8 ** 2
    X_list = []
    y_list = []

    for entry in split_entries:
        jpg_path = os.path.join(data_dir, entry["file"])
        with open(jpg_path, "rb") as f:
            Y, Cb_u, Cr_u = decode_to_arrays(f.read())
        H, W = Y.shape
        fg = build_foreground_mask(Y, Cb_u, Cr_u)

        coins = [(c["cy"] * 0.5, c["cx"] * 0.5, int(c["val"])) for c in entry["coins"]]
        n_c = len(coins)
        for i, (cy, cx, val) in enumerate(coins):
            # Only coins placed AFTER i (z > i) are ABOVE coin i!
            ab = [(ny, nx) for j in range(i + 1, n_c) for (ny, nx, _) in (coins[j],) if (cy - ny) ** 2 + (cx - nx) ** 2 <= 1370.0]
            if ab:
                iy = int(round(cy)) + inner_dy
                ix = int(round(cx)) + inner_dx
            else:
                iy = int(round(cy)) + core_dy
                ix = int(round(cx)) + core_dx
            inb = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            iy, ix = iy[inb], ix[inb]
            m_fg = fg[iy, ix]
            iy, ix = iy[m_fg], ix[m_fg]
            if len(iy) < 10:
                continue

            if ab:
                d2_min = np.full(len(iy), 1e9, dtype=np.float32)
                for ny, nx in ab:
                    d2 = (iy - ny) ** 2 + (ix - nx) ** 2
                    d2_min = np.minimum(d2_min, d2)
                keep = d2_min > excl_r2
                if keep.sum() >= 10:
                    iy, ix, d2_k = iy[keep], ix[keep], d2_min[keep]
                    if len(iy) >= 24:
                        order = np.argsort(-d2_k)[: max(24, len(iy) // 2)]
                        iy, ix = iy[order], ix[order]
                else:
                    keep2 = d2_min > 324.0
                    if keep2.sum() >= 10:
                        iy, ix = iy[keep2], ix[keep2]
                    else:
                        continue

            yv = Y[iy, ix]
            cbv = Cb_u[iy, ix]
            crv = Cr_u[iy, ix]
            X_list.append([
                float(np.median(cbv)),
                float(np.median(crv)),
                float(np.percentile(crv, 25)),
                float(np.median(yv)),
            ])
            y_list.append(val)

    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.int32)


def generate_standalone_solution(params: dict, template_path: str, out_path: str):
    tpl = open(template_path, "r").read()
    det = params["detector"]
    chroma_protos = tuple(
        (params["train_prototypes"][str(v)]["mean"][0], params["train_prototypes"][str(v)]["mean"][1])
        for v in params["classes"]
    )
    repls = {
        "__CLS_VALUES__": repr(tuple(params["classes"])),
        "__CLS_WEIGHTS__": repr(tuple(tuple(row) for row in params["weights"])),
        "__CLS_BIAS__": repr(tuple(params["bias"])),
        "__CHROMA_PROTOS__": repr(chroma_protos),
        "__BG_THRESH__": repr(det["bg_thresh"]),
        "__GRAD_THRESH_SQ__": repr(det["grad_thresh"] ** 2),
        "__GRAD_CAP__": repr(det["grad_cap"]),
        "__N_ANG__": repr(det["n_angles"]),
        "__P1_MIN_MM__": repr(det["p1_min_mm"]),
        "__P1_MIN_NV__": repr(det["p1_min_nv"]),
        "__P1_MIN_DIST_SQ__": repr(det["p1_min_center_dist"] ** 2),
        "__P1_CLOSE_DIST_SQ__": repr(det["p1_close_dist"] ** 2),
        "__P1_MIN_UFG__": repr(det["p1_min_unclaimed_inner"]),
        "__P2_MIN_BLOB__": repr(det["p2_min_blob_area"]),
        "__P2_MIN_COV__": repr(det["p2_min_cov"]),
        "__P2_MIN_MM__": repr(det["p2_min_mm"]),
        "__P2_MIN_NV__": repr(det["p2_min_nv"]),
        "__INNER_RADIUS__": repr(det["inner_radius"]),
        "__FILL_RADIUS__": repr(det["fill_radius"]),
        "__CLAIM_RADIUS__": repr(det["claim_radius"]),
        "__RIM_CLAIM_RADIUS__": repr(det["rim_claim_radius"]),
        "__INNER_FG_FILL_MIN__": repr(det["inner_fg_fill_min"]),
        "__RING_PAIRS__": repr(tuple(tuple(p) for p in det["ring_pairs"])),
    }
    for k, v in repls.items():
        tpl = tpl.replace(k, v)
    with open(out_path, "w") as f:
        f.write(tpl)


def train_and_export(data_dir: str, out_params_path: str, out_solution_path: str):
    with open(os.path.join(data_dir, "manifest.json"), "r") as f:
        manifest = json.load(f)

    X_train, y_train = extract_coin_features_from_split(data_dir, manifest["splits"]["train"])
    X_val, y_val = extract_coin_features_from_split(data_dir, manifest["splits"]["val"])

    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-6
    scale_prior = np.array([1.0, 1.5, 1.2, 0.5], dtype=np.float64)
    X_tr_s = ((X_train - feat_mean) / feat_std) * scale_prior
    X_va_s = ((X_val - feat_mean) / feat_std) * scale_prior

    best_c = 1.0
    best_acc = -1.0
    best_clf = None
    for C in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(X_tr_s, y_train)
        acc = float((clf.predict(X_va_s) == y_val).mean())
        if acc > best_acc:
            best_acc = acc
            best_c = C
            best_clf = clf

    classes = [int(c) for c in best_clf.classes_]
    W_eff = best_clf.coef_ * (scale_prior / feat_std)[None, :]
    b_eff = best_clf.intercept_ - (best_clf.coef_ * (feat_mean * scale_prior / feat_std)[None, :]).sum(axis=1)
    train_acc = float((best_clf.predict(X_tr_s) == y_train).mean())

    protos = {}
    for v in classes:
        sub = X_train[y_train == v]
        protos[str(v)] = {
            "count": int(len(sub)),
            "mean": [round(float(x), 3) for x in sub.mean(axis=0)],
            "std": [round(float(x), 3) for x in sub.std(axis=0)],
        }

    model_params = {
        "model_type": "multinomial_logistic_regression_ycbcr_chroma_v5",
        "feature_names": ["median_Cb", "median_Cr", "q25_Cr", "median_Y"],
        "classes": classes,
        "weights": [[round(float(w), 6) for w in row] for row in W_eff],
        "bias": [round(float(b), 6) for b in b_eff],
        "best_C": best_c,
        "train_coin_accuracy": round(train_acc, 6),
        "val_coin_accuracy": round(best_acc, 6),
        "train_prototypes": protos,
        "detector": {
            "bg_thresh": 30,
            "grad_thresh": 4.5,
            "grad_cap": 22.0,
            "n_angles": 48,
            "ring_pairs": [[16.3, 18.3], [15.8, 18.1], [15.6, 17.6]],
            "p1_min_mm": 0.28,
            "p1_min_nv": 5,
            "p1_min_center_dist": 4.5,
            "p1_close_dist": 11.5,
            "p1_min_unclaimed_inner": 25,
            "p2_min_blob_area": 30,
            "p2_min_cov": 20,
            "p2_min_mm": 0.22,
            "p2_min_nv": 3,
            "inner_radius": 14.8,
            "fill_radius": 15.0,
            "claim_radius": 18.8,
            "rim_claim_radius": 17.4,
            "inner_fg_fill_min": 0.985,
        },
    }

    with open(out_params_path, "w") as f:
        json.dump(model_params, f, indent=2)

    tpl_path = os.path.join(os.path.dirname(__file__), "solution_template.py")
    generate_standalone_solution(model_params, tpl_path, out_solution_path)
    return model_params
