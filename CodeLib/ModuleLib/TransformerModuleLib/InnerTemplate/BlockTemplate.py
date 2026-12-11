from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.MlaTemplate import Mla
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.MoETemplate import MoE
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.RmsNormTemplate import RmsNorm
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param

import cupy as cp


class Block:
    def __init__(self, block_name: str, dim: int):
        self.block_name = block_name
        self.dim = dim

        self.mla_rmsnorm: RmsNorm = RmsNorm(rmsnorm_name=f"{self.block_name}_mla_rmsnorm", dim=self.dim)
        self.mla: Mla = Mla(mla_name=f"{self.block_name}_mla", dim=self.dim)
        self.moe_rmsnorm: RmsNorm = RmsNorm(rmsnorm_name=f"{self.block_name}_moe_rmsnorm", dim=self.dim)
        self.moe: MoE = MoE(moe_name=f"{self.block_name}_moe", dim=self.dim)

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        mla_rmsnorm = self.mla_rmsnorm.forward(x)
        mla = self.mla.forward(mla_rmsnorm)
        mla_residual = mla
        mla_residual += x
        moe_rmsnorm = self.moe_rmsnorm.forward(mla_residual)
        moe = self.moe.forward(moe_rmsnorm)
        out = moe
        out += mla_residual

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        d_moe = d_out = d_y
        d_moe_rmsnorm = self.moe.backward(d_moe)
        d_mla_residual = self.moe_rmsnorm.backward(d_moe_rmsnorm)
        d_mla = d_mla_residual
        d_mla += d_y
        d_mla_rmsnorm = self.mla.backward(d_mla)
        d_x = self.mla_rmsnorm.backward(d_mla_rmsnorm)
        d_x += d_mla

        return d_x

    def return_param(self) -> list[Param]:
        return self.mla.return_param() + self.mla_rmsnorm.return_param() + self.moe.return_param() + self.moe_rmsnorm.return_param()
