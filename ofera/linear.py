"""Load the fitted blendshape-to-FLAME matrices for the Linear baseline."""
from pathlib import Path

import numpy as np


DEFAULT_LINEAR_WEIGHTS = "weights/linear"


class LinearMapper:
    def __init__(self, directory):
        directory = Path(directory)
        self.expression = np.load(directory / "bs2exp.npy", allow_pickle=False)
        self.jaw = np.load(directory / "bs2jaw.npy", allow_pickle=False)
        self.eyes = np.load(directory / "bs2eye.npy", allow_pickle=False)
        if self.expression.shape not in ((51, 100), (52, 100)):
            raise ValueError("Linear expression weights must have shape 51 x 100 or 52 x 100")
        rows = self.expression.shape[0]
        if self.jaw.shape not in ((rows, 3), (rows, 6)) or self.eyes.shape != (rows, 6):
            raise ValueError("Linear weights must share their row count and have 3 or 6 jaw and 6 eye columns")

    def predict(self, blendshapes):
        if self.expression.shape[0] == 52:
            blendshapes = np.pad(blendshapes, ((0, 0), (1, 0)))
        return (blendshapes @ self.expression,
                (blendshapes @ self.jaw)[:, -3:],
                blendshapes @ self.eyes)
