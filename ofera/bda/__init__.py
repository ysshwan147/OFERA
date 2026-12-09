"""Apply the released BDA mapping without changing its feature order."""
import joblib
import numpy as np


class BlendshapeAlignment:
    def __init__(self, path):
        self.model = joblib.load(path)

    def predict(self, values):
        values = np.asarray(values)
        if values.shape[-1] != 51:
            raise ValueError("BDA expects 51 ordered blendshape coefficients")
        return self.model.predict(values)
