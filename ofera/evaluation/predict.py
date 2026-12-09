"""Generate tracker-compatible EPM predictions with explicit frame alignment."""
import argparse
from pathlib import Path
import numpy as np
from ofera.epm.mapper import ExpressionMapper
from ofera.linear import DEFAULT_LINEAR_WEIGHTS, LinearMapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--reference", required=True, help="Tracker checkpoint, aligned to feature frame_ids")
    p.add_argument("--weights", default="weights/mlp", help="EPM model and stats directory")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--method", choices=("epm", "matrix", "linear"), default="epm")
    p.add_argument("--matrix", help="51 x 103 mapping NPY (matrix method)")
    p.add_argument("--linear-weights", default=DEFAULT_LINEAR_WEIGHTS, help="Linear mapping directory")
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    with np.load(a.features) as f, np.load(a.reference) as ref:
        x = f["blendshapes"]
        if not np.isfinite(x).all():
            raise ValueError("Handle failed detections and align tracker frames explicitly")
        if len(x) != len(ref["exp"]):
            raise ValueError("Feature/tracker frame count mismatch")
        if "frame_ids" not in ref or not np.array_equal(ref["frame_ids"], f["frame_ids"]):
            raise ValueError("Reference must have matching frame_ids; counts alone do not establish alignment")
        result = {key: ref[key].copy() for key in ref.files}
        if a.method == "epm":
            parts = ExpressionMapper(a.weights, a.device).predict(x, return_parts=True)
            expression = np.zeros((len(x), 100), dtype=np.float32)
            expression[:, :50] = parts['expr']
            result.update(exp=expression, jaw=parts['jaw'], eyes=parts['eyes'])
        else:
            import torch
            from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d
            def rotation(values):
                return matrix_to_rotation_6d(axis_angle_to_matrix(torch.as_tensor(values, dtype=torch.float32))).numpy()
            if a.method == "matrix":
                if not a.matrix:
                    p.error("--matrix required")
                matrix = np.load(a.matrix)
                if matrix.shape != (51,103):
                    raise ValueError("Expected 51 x 103 matrix")
                mapped = x @ matrix
                eye = np.tile(np.array([1,0,0,0,1,0]*2, dtype=np.float32), (len(x),1))
                result.update(exp=mapped[:,:100].astype(np.float32), jaw=rotation(mapped[:,100:103]), eyes=eye)
            else:
                exp, jaw, eyes = LinearMapper(a.linear_weights).predict(x)
                result.update(exp=exp.astype(np.float32), jaw=rotation(jaw),
                              eyes=np.concatenate([rotation(eyes[:, :3]), rotation(eyes[:, 3:])], axis=1))
    np.savez(a.output, **result)


if __name__ == "__main__":
    main()
