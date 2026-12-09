"""Compare exported baseline predictions against the original formulas."""
import argparse
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d
from ofera.linear import DEFAULT_LINEAR_WEIGHTS, LinearMapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--matrix", required=True)
    p.add_argument("--matrix-output", required=True)
    p.add_argument("--linear-weights", default=DEFAULT_LINEAR_WEIGHTS)
    p.add_argument("--linear-output", required=True)
    a = p.parse_args()
    def rotation(value):
        return matrix_to_rotation_6d(axis_angle_to_matrix(torch.tensor(value, dtype=torch.float32))).numpy()
    with np.load(a.features) as f:
        x = f["blendshapes"]
    expected = np.dot(x, np.load(a.matrix))
    with np.load(a.matrix_output) as result:
        np.testing.assert_array_equal(result["exp"], expected[:,:100].astype(np.float32))
        np.testing.assert_array_equal(result["jaw"], rotation(expected[:,100:103]))
        np.testing.assert_array_equal(result["eyes"], np.tile([1,0,0,0,1,0]*2, (len(x),1)))
    exp, jaw, eyes = LinearMapper(a.linear_weights).predict(x)
    with np.load(a.linear_output) as result:
        np.testing.assert_array_equal(result["exp"], exp.astype(np.float32))
        np.testing.assert_array_equal(result["jaw"], rotation(jaw))
        np.testing.assert_array_equal(result["eyes"], np.concatenate([rotation(eyes[:,:3]),rotation(eyes[:,3:])],axis=1))
    print(f"PASS: matrix and linear original-formula parity on {len(x)} actual frames")


if __name__ == "__main__":
    main()
