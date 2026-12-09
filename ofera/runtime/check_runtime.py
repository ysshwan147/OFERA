"""Headless validation of a non-baked avatar through OFERA's runtime."""
import argparse
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", required=True)
    p.add_argument("--weights", default="weights/mlp")
    a = p.parse_args()
    from ofera.runtime.inference import Infer
    runtime = Infer(weights_path=a.weights, subject_name="validation", infer_type="mlp",
                    blendshape_alignment=True, avatar_workspace=a.workspace)
    stream = {key: 0.0 for key in runtime.mapping_dict.values()}
    payload = runtime.infer(stream)
    values = np.frombuffer(payload, dtype=np.float32)
    expected = 50 + 3 + 6 + runtime.xyz.shape[0] * (3 + 4 + 3)
    if len(values) != expected or not np.isfinite(values).all():
        raise AssertionError("Invalid runtime payload")
    from .serving import make_init_payload
    initial, fallback = make_init_payload(runtime)
    if len(initial) != (109 + runtime.xyz.shape[0] * 59) * 4 or len(fallback) != expected * 4:
        raise AssertionError('Unity initialization/fallback packet layout mismatch')
    print(f"PASS: non-baked full-head checkpoint -> BDA/EPM -> finite Unity payload ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
