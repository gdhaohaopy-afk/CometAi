from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy

import cupy as cp


class Rope:
    def __init__(self, dim: int, base: int = ModelConstants.ROPE_BASE_NUM):
        self.dim = dim
        self.base = base

        if self.dim % 2 != 0:
            raise RuntimeError(f'rope所需维度必须是偶数-目前维度：{self.dim}')

        self._cupy: Cupy = Cupy()

        self.cos_sin_key_cache: int = 0
        self.cos_sin_cache: dict[int, tuple[cp.ndarray, cp.ndarray]] = {}
        self.cos_sin_slice_key_cache: tuple[int, int] = 0
        self.cos_sin_slice_cache: dict[tuple[int, int], tuple[cp.ndarray, cp.ndarray]] = {}

    def _maximum_cache(self, x: dict, param_name: str):
        if len(x) > ModelConstants.ROPE_CACHE_MAXIMUM:
            print(f'Rope参数{param_name}缓存超出，全部清零')
            x.clear()

    def create_cos_sin(self, seq_len: int):
        self._maximum_cache(self.cos_sin_cache, "cos_sin_cache")

        self.cos_sin_key_cache = seq_len
        if self.cos_sin_key_cache in self.cos_sin_cache:
            return

        radian = cp.outer(cp.arange(0, seq_len), 1 / (self.base ** (self._cupy.arange(0, self.dim, 2) / self.dim)))
        self.cos_sin_cache[self.cos_sin_key_cache] = (cp.cos(radian), cp.sin(radian))

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        self._maximum_cache(self.cos_sin_slice_cache, "cos_sin_slice_cache")

        if self.cos_sin_key_cache not in self.cos_sin_cache:
            raise RuntimeError("Rope在使用forward之前未调用create_cos_sin")

        slice_len = x.shape[-1] // 2
        self.cos_sin_slice_key_cache = (slice_len, x.shape[-2])
        if self.cos_sin_slice_key_cache in self.cos_sin_slice_cache:
            slice_cos, slice_sin = self.cos_sin_slice_cache[self.cos_sin_slice_key_cache]
        else:
            cos, sin = self.cos_sin_cache[self.cos_sin_key_cache]
            slice_cos, slice_sin = cos[..., :slice_len], sin[..., :slice_len]
            self.cos_sin_slice_cache[self.cos_sin_slice_key_cache] = (slice_cos, slice_sin)

        x1, x2 = x[..., 0::2], x[..., 1::2]

        out = self._cupy.empty_like(x)
        out[..., 0::2] = x1 * slice_cos - x2 * slice_sin
        out[..., 1::2] = x1 * slice_sin + x2 * slice_cos

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cos_sin_slice_key_cache not in self.cos_sin_slice_cache:
            raise RuntimeError("Rope在使用backward之前未调用forward")

        slice_cos, slice_sin = self.cos_sin_slice_cache[self.cos_sin_slice_key_cache]
        d_y1, d_y2 = d_y[..., 0::2], d_y[..., 1::2]

        d_x = self._cupy.empty_like(d_y)
        d_x[..., 0::2] = d_y1 * slice_cos + d_y2 * slice_sin
        d_x[..., 1::2] = -d_y1 * slice_sin + d_y2 * slice_cos

        return d_x
