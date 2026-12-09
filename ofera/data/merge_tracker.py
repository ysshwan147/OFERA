"""Merge trusted tracker .frame files without dropping or renumbering frames."""
import argparse
from pathlib import Path
import numpy as np
import torch


def merge(directory, limit=None):
    paths = sorted(Path(directory).glob("*.frame"))
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError("No tracker frames")
    keys = ("exp", "shape", "jaw", "eyes", "R", "t", "fl", "pp")
    result = {key: [] for key in keys}
    ids = []
    for path in paths:
        # Only use trusted local tracker outputs: legacy checkpoints contain pickle.
        frame = torch.load(path, map_location="cpu", weights_only=False)
        ids.append(str(frame["frame_id"]))
        for key in keys:
            value = frame["flame" if key in frame["flame"] else "camera"][key]
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            result[key].append(value[0] if value.ndim > 1 and value.shape[0] == 1 else value)
    result = {key: np.stack(value) for key,value in result.items()}
    if len(set(ids)) != len(ids) or any(not np.isfinite(values).all() for values in result.values()):
        raise ValueError('Tracker output contains duplicate IDs or non-finite parameters')
    result["frame_ids"] = np.asarray(ids)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    if Path(a.output).suffix != '.npz':
        raise ValueError('Output must end in .npz')
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, **merge(a.frames))


if __name__ == "__main__":
    main()
