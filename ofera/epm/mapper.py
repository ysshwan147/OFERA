"""Released EPM checkpoint and normalization contract (51 -> 68)."""
from pathlib import Path
import numpy as np
import torch
from ofera.epm.model import ARKitToFLAMENet


class ExpressionMapper:
    def __init__(self, directory, device="cpu"):
        directory = Path(directory)
        self.device = torch.device(device)
        self.model = ARKitToFLAMENet().to(self.device)
        state = torch.load(directory / "best_mlp_model.pth", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        with np.load(directory / "stats.npz") as stats:
            self.stats = {key: stats[key].copy() for key in stats.files}
        for name, width in [('input', 51), ('expr', 50), ('jaw', 6), ('eyes', 12)]:
            for suffix in ('mean', 'std'):
                values = self.stats[name + '_' + suffix]
                if values.shape != (width,) or not np.isfinite(values).all() or (suffix == 'std' and (values <= 0).any()):
                    raise ValueError(f'Invalid EPM {name}_{suffix}')

    def predict(self, values, return_parts=False):
        """Return physical expression(50), jaw(6D), eyes(12D) parameters."""
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != 51 or not np.isfinite(values).all():
            raise ValueError("EPM expects an N x 51 array")
        normalized = (values - self.stats["input_mean"]) / self.stats["input_std"]
        with torch.no_grad():
            result = self.model(torch.tensor(normalized, dtype=torch.float32, device=self.device)).cpu().numpy()
        parts = []
        for name, start, end in (("expr", 0, 50), ("jaw", 50, 56), ("eyes", 56, 68)):
            parts.append(result[:, start:end] * self.stats[name + "_std"] + self.stats[name + "_mean"])
        if return_parts:
            return dict(zip(('expr', 'jaw', 'eyes'), parts))
        return np.concatenate(parts, axis=1)
