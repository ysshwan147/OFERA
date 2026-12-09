"""Fit BDA from matching Meta and MediaPipe arrays in their saved column order."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge


def load_pairs(meta_dir, mediapipe_dir):
    meta_files = {path.name: path for path in meta_dir.glob("*.npy")}
    mediapipe_files = {path.name: path for path in mediapipe_dir.glob("*.npy")}
    if not meta_files or meta_files.keys() != mediapipe_files.keys():
        raise ValueError("Both directories must contain the same non-empty set of NPY filenames")

    inputs, targets = [], []
    for name in sorted(meta_files):
        meta = np.load(meta_files[name], allow_pickle=False)
        mediapipe = np.load(mediapipe_files[name], allow_pickle=False)
        if (meta.ndim != 2 or meta.shape[1] != 51 or not len(meta)
                or meta.shape != mediapipe.shape
                or not np.isfinite(meta).all() or not np.isfinite(mediapipe).all()):
            raise ValueError("Every BDA recording pair must contain finite, aligned N x 51 arrays")
        inputs.append(meta)
        targets.append(mediapipe)
    return np.concatenate(inputs), np.concatenate(targets), len(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", type=Path, required=True)
    parser.add_argument("--mediapipe-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge-alpha", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.ridge_alpha is not None and (not np.isfinite(args.ridge_alpha) or args.ridge_alpha <= 0):
        parser.error("--ridge-alpha must be finite and positive")

    inputs, targets, count = load_pairs(args.meta_dir, args.mediapipe_dir)
    model = LinearRegression() if args.ridge_alpha is None else Ridge(alpha=args.ridge_alpha)
    model.fit(inputs, targets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as checkpoint:
        joblib.dump(model, checkpoint)
    print(f"Saved BDA fitted on {len(inputs):,} frames from {count} recordings")


if __name__ == "__main__":
    main()
