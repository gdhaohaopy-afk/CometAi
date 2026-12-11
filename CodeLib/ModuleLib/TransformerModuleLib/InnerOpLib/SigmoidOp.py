import cupy as cp


class Sigmoid:
    def __init__(self):
        self.cache: cp.ndarray = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        out = 1 / (1 + cp.exp(-x))
        self.cache = out

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError("sigmoid未经经过前向")

        d_x = d_y * (self.cache * (1 - self.cache))

        return d_x
