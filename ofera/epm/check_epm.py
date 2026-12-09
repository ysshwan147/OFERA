"""Run with python -m ofera.epm.check_epm --weights weights/mlp."""
import argparse
import numpy as np
import torch
from ofera.epm.mapper import ExpressionMapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    mapper = ExpressionMapper(args.weights, args.device)
    values = np.random.default_rng(42).random((8, 51)).astype(np.float32)
    stats = mapper.stats
    with torch.no_grad():
        raw = mapper.model(torch.tensor((values-stats["input_mean"])/stats["input_std"], dtype=torch.float32, device=mapper.device)).cpu().numpy()
    expected = np.concatenate([raw[:, a:b]*stats[n+"_std"]+stats[n+"_mean"] for n,a,b in (("expr",0,50),("jaw",50,56),("eyes",56,68))], axis=1)
    actual = mapper.predict(values)
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()
    print("PASS: strict checkpoint load; 8x51 -> 8x68; exact normalization/output parity")


if __name__ == "__main__":
    main()
