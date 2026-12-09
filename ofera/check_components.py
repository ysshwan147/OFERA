"""Bounded smoke checks; outputs are confined to an automatically removed temp dir."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from ofera.epm.model import ARKitToFLAMENet
from ofera.epm.mapper import ExpressionMapper
from .mia import export_parameters
from .evaluation.metrics import compute_param_errors, compute_vertex_errors_from_vfl


def main():
    mapper = ExpressionMapper("weights/mlp", "cuda" if torch.cuda.is_available() else "cpu")
    output = mapper.predict(np.zeros((4, 51), dtype=np.float32))
    with tempfile.TemporaryDirectory(prefix="ofera-check-") as directory:
        export_parameters(output, directory, ["00000", "00001", "00002", "00003"])
        assert np.loadtxt(Path(directory)/"flame/exp/00000.txt").shape == (100,)
        assert np.loadtxt(Path(directory)/"flame/jaw/00000.txt").shape == (6,)
        assert np.loadtxt(Path(directory)/"flame/eyes/00000.txt").shape == (12,)
        try:
            export_parameters(output, directory, ["00000", "00001", "00002", "00003"])
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing output was not protected")
    params = {"shape":np.zeros((4,100)), "exp":output[:,:50], "jaw":output[:,50:56], "eyes":output[:,56:]}
    rmse, mae, _ = compute_param_errors(params, params)
    assert np.max(np.abs(rmse)) == np.max(np.abs(mae)) == 0
    v = np.zeros((4,10,3))
    mae, rmse, _ = compute_vertex_errors_from_vfl(v,v)
    assert np.max(np.abs(rmse)) == np.max(np.abs(mae)) == 0
    model = ARKitToFLAMENet().to(mapper.device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(8,51, device=mapper.device)
    y = torch.randn(8,68, device=mapper.device)
    loss = torch.nn.functional.smooth_l1_loss(model(x),y)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    print("PASS: EPM forward; MiA 100/6/12 export and overwrite guard; metrics identity; training backward/update")


if __name__ == "__main__":
    main()
