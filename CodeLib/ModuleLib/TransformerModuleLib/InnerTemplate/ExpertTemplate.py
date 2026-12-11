from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.LinearTemplate import Linear
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.LinearTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.SigmoidOp import Sigmoid

import cupy as cp


class Expert:
    def __init__(self, expert_name: str, dim: int):
        self.expert_name = expert_name
        self.dim = dim

        self._sigmoid: Sigmoid = Sigmoid()
        self.gate: Linear = Linear(linear_name=f"{self.expert_name}_gate", dim=(self.dim, ModelConstants.EXPERT_DIM),
                                   open_bias=False)
        self.value: Linear = Linear(linear_name=f"{self.expert_name}_value", dim=(self.dim, ModelConstants.EXPERT_DIM),
                                    open_bias=False)
        self.down: Linear = Linear(linear_name=f"{self.expert_name}_down", dim=(ModelConstants.EXPERT_DIM, self.dim),
                                   open_bias=False)

        self.cache: tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray] = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        gate, value = self.gate.forward(x), self.value.forward(x)
        sig = self._sigmoid.forward(gate)
        gated = gate * sig
        out = self.down.forward(gated * value)

        self.cache = (gate, value, sig, gated)

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError(f"{self.expert_name}未经过forward")

        gate, value, sig, gated = self.cache

        d_out = self.down.backward(d_y)
        d_gated = d_out * value
        d_value = gated * d_out
        d_gate = d_gated * sig
        d_sig = gate * d_gated
        d_gate = d_gate + self._sigmoid.backward(d_sig)
        d_x_gate = self.gate.backward(d_gate)
        d_x_value = self.value.backward(d_value)
        d_x = d_x_gate + d_x_value

        return d_x

    def return_param(self) -> list[Param]:
        return self.gate.return_param() + self.value.return_param() + self.down.return_param()
