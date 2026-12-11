from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.CreateWayConstants import CreateWayConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy

import cupy as cp


class Linear:
    def __init__(self, linear_name: str, dim: tuple[int, ...] | int, open_bias: bool = True):
        self.linear_name = linear_name
        self.dim = dim
        self.open_bias = open_bias

        self._cupy: Cupy = Cupy()
        self.w: Param = Param(param_name=f"{self.linear_name}_w", dim=self.dim,
                              create_way=CreateWayConstants.RANDOM_RANDN, file_name=f"{self.linear_name}_W",
                              only_param=False, init_reduce=True)
        self.b: Param | None = Param(param_name=f"{self.linear_name}_b",
                                     dim=self.dim if type(self.dim) == int else self.dim[-1],
                                     create_way=CreateWayConstants.RANDOM_RANDN, file_name=f"{self.linear_name}_B",
                                     only_param=False, init_reduce=False) if self.open_bias else None

        self.cache: cp.ndarray = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        self.cache = x

        out = (x.astype(TrainConstants.HIGH_DATA_TYPE) @ self.w.value.astype(TrainConstants.HIGH_DATA_TYPE)).astype(
            TrainConstants.DATA_TYPE)
        out = (out + self.b.value) if self.open_bias else out

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError(f"{self.linear_name}未经经过前向")

        x = self.cache

        w_grad = (x.swapaxes(-1, -2).astype(TrainConstants.HIGH_DATA_TYPE) @ d_y.astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE)
        self.w.grad += cp.sum(w_grad, axis=tuple(range(w_grad.ndim - 2))) if w_grad.ndim > 2 else w_grad
        if self.open_bias:
            self.b.grad += cp.sum(d_y, axis=tuple(range(d_y.ndim - 1)))

        d_x = (d_y.astype(TrainConstants.HIGH_DATA_TYPE) @
               self.w.value.swapaxes(-1, -2).astype(TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE)

        return d_x

    def return_param(self) -> list[Param]:
        return [self.w] + ([self.b] if self.open_bias else [])
