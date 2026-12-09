"""Explicit single-sequence EPM integration data; not a subject-disjoint benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
from .datasets import PairedFrameDataset


def load_splits(path):
    with np.load(path) as data:
        x,y,ids = data["blendshapes"],data["targets"],data["frame_ids"].astype(str)
    if x.shape != (len(ids),51) or y.shape != (len(ids),68) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite aligned N x 51 / N x 68 pairs")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate frame IDs")
    first,second = int(len(ids)*0.8),int(len(ids)*0.9)
    indices = (slice(0,first),slice(first,second),slice(second,None))
    datasets = tuple(PairedFrameDataset(x[s],y[s],normalize=i==0) for i,s in enumerate(indices))
    manifest = {"protocol":"single-sequence chronological 80/10/10 integration test; not subject-disjoint", **{role:ids[s].tolist() for role,s in zip(("train","validation","test"),indices)}}
    return datasets,manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if Path(a.output).suffix != '.npz':
        raise ValueError('Output must end in .npz')
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    with np.load(a.features) as f,np.load(a.reference) as r:
        if not np.array_equal(f["frame_ids"],r["frame_ids"]):
            raise ValueError("Feature and tracker IDs differ")
        from .datasets import tracker_targets, validate_pairs
        y = tracker_targets(r)
        x, y = validate_pairs(f["blendshapes"], y, f["frame_ids"])
        first, second = int(len(x) * 0.8), int(len(x) * 0.9)
        if min(first, second - first, len(x) - second) < 2:
            raise ValueError('Chronological train/validation/test splits each need at least two frames')
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.output,blendshapes=x,targets=y,frame_ids=f["frame_ids"])
    _,manifest = load_splits(a.output)
    Path(a.output+".splits.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
