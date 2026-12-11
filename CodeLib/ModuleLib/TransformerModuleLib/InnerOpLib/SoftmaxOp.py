import cupy as cp


class Softmax:
    def __init__(self):
        self.cache: cp.ndarray = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        exp_x = cp.exp(x - x.max(axis=-1, keepdims=True))
        scores = exp_x / exp_x.sum(axis=-1, keepdims=True)

        self.cache = scores

        return scores

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError("softmax未经经过前向")

        scores = self.cache

        d_x = scores * (d_y - cp.sum(d_y * scores, axis=-1, keepdims=True))

        return d_x
