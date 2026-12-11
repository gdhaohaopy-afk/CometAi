from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.CreateWayConstants import CreateWayConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy

import cupy as cp


class RmsNorm:
    def __init__(self, rmsnorm_name: str, dim: int):
        self.rmsnorm_name = rmsnorm_name
        self.dim = dim

        self._cupy: Cupy = Cupy()
        self.gamma: Param = Param(param_name=f"{self.rmsnorm_name}_gamma", dim=dim, create_way=CreateWayConstants.ONES,
                                  file_name=f"{self.rmsnorm_name}_Gamma", only_param=False, init_reduce=True)

        self.cache: tuple[cp.ndarray, cp.ndarray] = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        std = cp.sqrt(cp.mean(x * x, axis=-1, keepdims=True)) + ModelConstants.RMSNORM_EPS
        std_x = x / std
        out = std_x * self.gamma.value

        self.cache = (std, std_x)

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError(f"{self.rmsnorm_name}未经经过前向")

        std, std_x = self.cache

        gamma_grad = std_x * d_y
        self.gamma.grad += cp.sum(gamma_grad, axis=tuple(range(gamma_grad.ndim - 1)))

        d_out = d_y
        d_std_x = d_out * self.gamma.value
        d_x = (d_std_x - std_x * cp.mean(std_x * d_std_x, axis=-1, keepdims=True)) / std

        return d_x

    def return_param(self) -> list[Param]:
        return [self.gamma]
