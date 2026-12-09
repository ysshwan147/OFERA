# eval_param_and_vertex_from_vfl.py
import os
import json
import numpy as np

import argparse


METHODS = ("mp", "linear", "mat")


def parse_args():
    parser = argparse.ArgumentParser(description="Original OFERA parameter and vertex metrics")
    parser.add_argument("--root", required=True, help="Directory containing checkpoint*.npz")
    parser.add_argument(
        "--prediction", action="append", nargs=3, metavar=("METHOD", "PARAMS", "GEOMETRY"),
        help="Evaluate an explicit pair (mp, linear, or mat). Repeat for each method; paths are relative to --root unless absolute.",
    )
    args = parser.parse_args()
    predictions = {}
    for method, params, geometry in args.prediction or ():
        if method not in METHODS:
            parser.error(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")
        if method in predictions:
            parser.error(f"Duplicate prediction pair for {method!r}")
        pair = tuple(os.path.join(args.root, path) for path in (params, geometry))
        for path in pair:
            if not os.path.isfile(path):
                parser.error(f"Missing prediction file: {path}")
        predictions[method] = pair
    args.predictions = predictions
    return args

PARAM_WEIGHTS = {"shape": 0.0, "exp": 1.0, "jaw": 1.0, "eyes": 0.0}

VERTEX_DIST_SCALE = 1000.0
# =======================================================



def _safe_get_params_from_npz(npz):
    """Return per-frame FLAME parameter arrays from a checkpoint archive."""
    keys = ["shape", "exp", "jaw", "eyes"]
    out = {}
    if all(k in npz for k in keys):
        for k in keys:
            out[k] = np.asarray(npz[k])
        return out
    if "flame" in npz:
        flame = npz["flame"].item() if isinstance(npz["flame"], np.ndarray) else npz["flame"]
        for k in keys:
            if k not in flame:
                raise KeyError(f"Missing key '{k}' in npz['flame']")
            out[k] = np.asarray(flame[k])
        return out
    raise KeyError("FLAME parameters not found in npz")

def _check_same_length(*arrays_or_dicts):
    """Require matching frame counts for arrays or FLAME parameter dictionaries."""
    def _len(x):
        if isinstance(x, dict):
            return x["shape"].shape[0]
        return x.shape[0]
    T = None
    for x in arrays_or_dicts:
        n = _len(x)
        T = n if T is None else T
        if T != n or n == 0:
            raise ValueError('Frame counts must match and be nonzero')
    return T

def _frame_param_rmse(gt_i, pr_i):
    """Return the weighted sum of parameter RMSEs and the per-parameter values."""
    per = {}
    for k in PARAM_WEIGHTS:
        a = np.asarray(gt_i[k]).ravel()
        b = np.asarray(pr_i[k]).ravel()
        per[k] = float(np.sqrt(np.mean((a - b) ** 2)))
    agg = float(sum(PARAM_WEIGHTS[k] * per[k] for k in PARAM_WEIGHTS))
    return agg, per

def _frame_param_mae(gt_i, pr_i):
    """Return the weighted sum of parameter MAEs and the per-parameter values."""
    per = {}
    for k in PARAM_WEIGHTS:
        a = np.asarray(gt_i[k]).ravel()
        b = np.asarray(pr_i[k]).ravel()
        per[k] = float(np.mean(np.abs(a - b)))
    agg = float(sum(PARAM_WEIGHTS[k] * per[k] for k in PARAM_WEIGHTS))
    return agg, per



def compute_param_errors(gt_pd, pr_pd):
    """Return per-frame weighted RMSE/MAE and frame/global summary statistics.

    Global error distributions flatten weighted absolute differences across active parameters.
    Global RMSE is the square root of the weighted sum of per-parameter mean squares."""
    _check_same_length(gt_pd, pr_pd)
    for key in PARAM_WEIGHTS:
        if gt_pd[key].shape != pr_pd[key].shape or not np.isfinite(gt_pd[key]).all() or not np.isfinite(pr_pd[key]).all():
            raise ValueError(f'Invalid or mismatched parameter array: {key}')
    T = gt_pd["shape"].shape[0]
    per_frame_rmse = np.zeros(T, dtype=np.float32)
    per_frame_mae  = np.zeros(T, dtype=np.float32)


    all_absdiffs_weighted = []


    for i in range(T):
        gt_i  = {k: gt_pd[k][i] for k in PARAM_WEIGHTS}
        pr_i  = {k: pr_pd[k][i] for k in PARAM_WEIGHTS}
        rmse_agg, _ = _frame_param_rmse(gt_i, pr_i)
        mae_agg,  _ = _frame_param_mae(gt_i, pr_i)
        per_frame_rmse[i] = rmse_agg
        per_frame_mae[i]  = mae_agg


        for k, w in PARAM_WEIGHTS.items():
            if w == 0.0:
                continue
            diff_k = (np.asarray(pr_i[k]) - np.asarray(gt_i[k])).ravel()
            all_absdiffs_weighted.append(np.abs(diff_k) * float(w))


    frame_stats = {
        "rmse": {
            "median": float(np.median(per_frame_rmse)),
            "mean":   float(np.mean(per_frame_rmse)),
            "std":    float(np.std(per_frame_rmse)),
        },
        "mae": {
            "median": float(np.median(per_frame_mae)),
            "mean":   float(np.mean(per_frame_mae)),
            "std":    float(np.std(per_frame_mae)),
        }
    }


    mae_sum = 0.0
    mse_sum = 0.0
    for k, w in PARAM_WEIGHTS.items():
        if w == 0.0:
            continue
        diff = (np.asarray(pr_pd[k]) - np.asarray(gt_pd[k])).reshape(T, -1)
        mae_k = float(np.mean(np.abs(diff)))
        mse_k = float(np.mean(diff**2))
        mae_sum += w * mae_k
        mse_sum += w * mse_k

    if len(all_absdiffs_weighted):
        all_absdiffs_weighted = np.concatenate(all_absdiffs_weighted, axis=0)  # (T*D_eff,)
        g_median = float(np.median(all_absdiffs_weighted))
        g_mean   = float(np.mean(all_absdiffs_weighted))
        g_std    = float(np.std(all_absdiffs_weighted))
    else:
        g_median = g_mean = g_std = 0.0

    global_stats = {
        "mae":   float(mae_sum),
        "rmse":  float(np.sqrt(mse_sum)),
        "median": g_median,
        "mean":   g_mean,
        "std":    g_std
    }

    stats = {"frame": frame_stats, "global": global_stats}
    return per_frame_rmse, per_frame_mae, stats



def compute_vertex_errors_from_vfl(gt_vfl_vertices, pr_vfl_vertices, scale=1.0):
    """Compare aligned (T, V, 3) vertices using scaled per-vertex L2 distances.

    Return per-frame mean distances and RMS distances, plus flattened and frame summaries."""
    _check_same_length(gt_vfl_vertices, pr_vfl_vertices)
    if gt_vfl_vertices.shape != pr_vfl_vertices.shape or gt_vfl_vertices.ndim != 3 or gt_vfl_vertices.shape[-1] != 3:
        raise ValueError('Vertex arrays must have matching T x V x 3 shapes')
    if not np.isfinite(gt_vfl_vertices).all() or not np.isfinite(pr_vfl_vertices).all():
        raise ValueError('Vertex arrays contain non-finite values')
    T, V, _ = gt_vfl_vertices.shape

    per_frame_mae  = np.zeros(T, dtype=np.float32)
    per_frame_rmse = np.zeros(T, dtype=np.float32)
    all_dists = []

    for i in range(T):
        vgt = gt_vfl_vertices[i]
        vpr = pr_vfl_vertices[i]
        d   = np.linalg.norm(vpr - vgt, axis=-1) * scale  # (V,)
        per_frame_mae[i]  = float(d.mean())
        per_frame_rmse[i] = float(np.sqrt(np.mean(d**2)))
        all_dists.append(d)

    frame_stats = {
        "mae": {
            "median": float(np.median(per_frame_mae)),
            "mean":   float(np.mean(per_frame_mae)),
            "std":    float(np.std(per_frame_mae)),
        },
        "rmse": {
            "median": float(np.median(per_frame_rmse)),
            "mean":   float(np.mean(per_frame_rmse)),
            "std":    float(np.std(per_frame_rmse)),
        }
    }

    if len(all_dists):
        all_dists = np.concatenate(all_dists, axis=0)  # (T*V,)
        mae_all   = float(np.mean(all_dists))
        rmse_all  = float(np.sqrt(np.mean(all_dists**2)))
        stats = {
            "median": float(np.median(all_dists)),
            "mean":   float(np.mean(all_dists)),
            "std":    float(np.std(all_dists)),
            "mae":    mae_all,
            "rmse":   rmse_all,
            "frame":  frame_stats
        }
    else:
        stats = {"median":0.0,"mean":0.0,"std":0.0,"mae":0.0,"rmse":0.0,"frame":frame_stats}

    return per_frame_mae, per_frame_rmse, stats



def main():
    args = parse_args()
    root = args.root

    gt_param_path = os.path.join(root, "checkpoint.npz")
    gt_vfl_path   = os.path.join(root, "checkpoint_vfl.npz")
    if not os.path.isfile(gt_param_path):
        raise FileNotFoundError(f"Missing GT param npz: {gt_param_path}")
    if not os.path.isfile(gt_vfl_path):
        raise FileNotFoundError(f"Missing GT vfl npz: {gt_vfl_path}")

    GT_PARAM = np.load(gt_param_path, allow_pickle=True)
    gt_pd = _safe_get_params_from_npz(GT_PARAM)

    GT_VFL = np.load(gt_vfl_path, allow_pickle=True)
    if "vertices" not in GT_VFL:
        raise KeyError(f"'vertices' not found in {gt_vfl_path}")
    gt_vertices = GT_VFL["vertices"]  # (T, V, 3)

    results = {}


    predictions = args.predictions or {
        tag: (
            os.path.join(root, f"checkpoint_{tag}.npz"),
            os.path.join(root, f"checkpoint_vfl_{tag}.npz"),
        )
        for tag in METHODS
    }
    for tag, (pred_param_path, pred_vfl_path) in predictions.items():

        if not os.path.isfile(pred_param_path):
            print(f"[Skip {tag}] param file not found -> {pred_param_path}")
            continue
        if not os.path.isfile(pred_vfl_path):
            print(f"[Skip {tag}] vfl file not found -> {pred_vfl_path}")
            continue

        PR_PARAM = np.load(pred_param_path, allow_pickle=True)
        pr_pd = _safe_get_params_from_npz(PR_PARAM)

        PR_VFL = np.load(pred_vfl_path, allow_pickle=True)
        if "vertices" not in PR_VFL:
            print(f"[Skip {tag}] 'vertices' not found -> {pred_vfl_path}")
            continue
        pr_vertices = PR_VFL["vertices"]


        _check_same_length(gt_pd, pr_pd)
        _check_same_length(gt_vertices, pr_vertices)


        param_per_frame_rmse, param_per_frame_mae, param_stats = compute_param_errors(gt_pd, pr_pd)


        vertex_per_frame_mae, vertex_per_frame_rmse, vertex_stats = compute_vertex_errors_from_vfl(
            gt_vertices, pr_vertices, scale=VERTEX_DIST_SCALE
        )

        results[tag] = {
            "paths": {
                "gt_param": gt_param_path, "gt_vfl": gt_vfl_path,
                "pred_param": pred_param_path, "pred_vfl": pred_vfl_path
            },
            "param": {
                "per_frame_rmse": param_per_frame_rmse.tolist(),
                "per_frame_mae":  param_per_frame_mae.tolist(),
                "stats": param_stats
            },
            "vertex": {
                "per_frame_mae":  vertex_per_frame_mae.tolist(),
                "per_frame_rmse": vertex_per_frame_rmse.tolist(),
                "stats": vertex_stats
            }
        }


    if not results:
        raise SystemExit("No complete prediction pair found. Use the default filenames or pass --prediction METHOD PARAMS GEOMETRY.")

    out_dir = os.path.join(root, "eval_quan_vfl")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "param_and_vertex_stats.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved stats -> {out_json}")


    for tag, res in results.items():
        pstats = res["param"]["stats"]
        p_frame_rmse = pstats["frame"]["rmse"]
        p_frame_mae  = pstats["frame"]["mae"]
        p_global     = pstats["global"]

        vstats   = res["vertex"]["stats"]
        v_global = {"mae": vstats["mae"], "rmse": vstats["rmse"],
                    "median": vstats["median"], "mean": vstats["mean"], "std": vstats["std"]}
        v_frame_mae  = vstats["frame"]["mae"]
        v_frame_rmse = vstats["frame"]["rmse"]

        print(f"\n== {tag} ==")
        print(f"[Param Global] MAE={p_global['mae']:.6f}, RMSE={p_global['rmse']:.6f}, "
              f"median={p_global['median']:.6f}, mean={p_global['mean']:.6f}, std={p_global['std']:.6f}")
        # print(f"[Param Frame ] MAE median={p_frame_mae['median']:.6f}, mean={p_frame_mae['mean']:.6f}, std={p_frame_mae['std']:.6f} | "
        #       f"RMSE median={p_frame_rmse['median']:.6f}, mean={p_frame_rmse['mean']:.6f}, std={p_frame_rmse['std']:.6f}")

        # print(f"[Vertex Global] MAE={v_global['mae']:.6f}, RMSE={v_global['rmse']:.6f}, "
        #       f"median={v_global['median']:.6f}, mean={v_global['mean']:.6f}, std={v_global['std']:.6f}")
        # print(f"[Vertex Frame ] MAE median={v_frame_mae['median']:.6f}, mean={v_frame_mae['mean']:.6f}, std={v_frame_mae['std']:.6f} | "
        #       f"RMSE median={v_frame_rmse['median']:.6f}, mean={v_frame_rmse['mean']:.6f}, std={v_frame_rmse['std']:.6f}")

if __name__ == "__main__":
    main()
