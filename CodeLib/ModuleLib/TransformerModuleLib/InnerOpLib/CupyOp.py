from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from cupy.typing import ArrayLike, DTypeLike

import ml_dtypes as md
import cupy as cp


class Cupy:
    def array(self, x: ArrayLike, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.array(x, dtype=dtype)

    def random_randn(self, *dim, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        if dtype == md.bfloat16 or dtype == cp.float16:
            data = cp.random.randn(*dim, dtype=cp.float32).astype(md.bfloat16)
        else:
            data = cp.random.randn(*dim, dtype=dtype)

        return data

    def zeros(self, dim: tuple[int, ...] | int, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.zeros(dim, dtype=dtype)

    def ones(self, dim: tuple[int, ...] | int, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.ones(dim, dtype=dtype)

    def eye(self, dim: int, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.eye(dim, dtype=dtype)

    def zeros_like(self, x: ArrayLike, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.zeros_like(x, dtype=dtype)

    def empty_like(self, x: ArrayLike, dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.empty_like(x, dtype=dtype)

    def arange(self, start: int, stop: int = None, step: int = 1,
               dtype: DTypeLike = TrainConstants.DATA_TYPE) -> cp.ndarray:
        return cp.arange(start=start, stop=stop, step=step, dtype=dtype)

    def tril(self, m: ArrayLike, k: int = 0) -> cp.ndarray:
        return cp.tril(m=m, k=k)
