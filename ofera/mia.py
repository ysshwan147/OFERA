"""Export EPM predictions into an existing INSTA/FateAvatar subject copy."""
import argparse
from pathlib import Path
from shutil import copyfile
import numpy as np
from ofera.epm.mapper import ExpressionMapper


def export_parameters(values, output, frame_ids):
    output = Path(output)
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 68 or not np.isfinite(values).all():
        raise ValueError("Expected finite N x 68 EPM parameters")
    if any(Path(str(fid)).name != str(fid) or str(fid) in ("", ".", "..") for fid in frame_ids):
        raise ValueError("Frame IDs must be plain filenames")
    if len(values) != len(frame_ids) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Predictions require unique matching frame IDs")
    targets = [output / "flame" / name / (str(fid) + ".txt") for fid in frame_ids for name in ("exp", "jaw", "eyes")]
    if any(p.exists() for p in targets):
        raise FileExistsError("Use a fresh subject copy; parameter files already exist")
    for fid, row in zip(frame_ids, values):
        expression = np.zeros(100, dtype=np.float32)
        expression[:50] = row[:50]
        for name, value in (("exp", expression), ("jaw", row[50:56]), ("eyes", row[56:68])):
            path = output / "flame" / name / (str(fid) + ".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(path, value.reshape(-1, 1), fmt="%.8f")


def apply_parameters(export_root, dataset_root):
    """Replace aligned FLAME parameters in a separately prepared dataset."""
    export_flame = Path(export_root) / "flame"
    dataset_root = Path(dataset_root).resolve()
    dataset_flame = dataset_root / "flame"
    if dataset_flame.resolve() != dataset_flame:
        raise ValueError("Dataset FLAME directory must not link to another location")
    if export_flame.resolve() == dataset_flame.resolve():
        raise ValueError("Use separate export and dataset directories")
    files = []
    for name, width in (("exp", 100), ("jaw", 6), ("eyes", 12)):
        predictions = {p.name: p for p in (export_flame / name).glob("*.txt")}
        originals = {p.name: p for p in (dataset_flame / name).glob("*.txt")}
        if not predictions or predictions.keys() != originals.keys():
            missing = sorted(originals.keys() - predictions.keys())
            extra = sorted(predictions.keys() - originals.keys())
            raise ValueError(f"{name}: frame IDs differ; missing={missing[:5]}, extra={extra[:5]}")
        for filename, source in sorted(predictions.items()):
            target = originals[filename]
            values = np.loadtxt(source)
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f"{source}: expected {width} finite values")
            if target.is_symlink() or not target.resolve().is_relative_to(dataset_flame.resolve()):
                raise ValueError(f"Refusing to overwrite linked target: {target}")
            files.append((source, target))
    for source, target in files:
        copyfile(source, target)
    print(f"Applied EPM parameters to {len(files) // 3} aligned INSTA frames")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="NPZ containing blendshapes (N,51) and frame_ids")
    p.add_argument("--weights", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--apply-to-dataset", help="Replace exp/jaw/eyes only in this prepared dataset copy")
    a = p.parse_args()
    with np.load(a.input) as data:
        prediction = ExpressionMapper(a.weights, a.device).predict(data["blendshapes"])
        export_parameters(prediction, a.output, data["frame_ids"].astype(str).tolist())
    if a.apply_to_dataset:
        apply_parameters(a.output, a.apply_to_dataset)


if __name__ == "__main__":
    main()
