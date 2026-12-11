from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.LinearTemplate import Linear
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ExpertTemplate import Expert
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.SoftmaxOp import Softmax

import ml_dtypes as ml
import cupy as cp


class MoE:
    def __init__(self, moe_name: str, dim: int):
        self.moe_name = moe_name
        self.dim = dim

        self._cupy: Cupy = Cupy()
        self._softmax: Softmax = Softmax()
        self.gate: Linear = Linear(linear_name=f"{self.moe_name}_gate",
                                   dim=(self.dim, ModelConstants.ROUTED_EXPERT_NUM), open_bias=False)
        self.routed_expert_list: list[Expert] = [Expert(expert_name=f"{self.moe_name}_routed_expert{i}", dim=self.dim)
                                                 for i in range(ModelConstants.ROUTED_EXPERT_NUM)]
        self.share_expert_list: list[Expert] = [Expert(expert_name=f"{self.moe_name}_share_expert{i}", dim=self.dim) for
                                                i in range(ModelConstants.SHARE_EXPERT_NUM)]

        self.cache: tuple[cp.ndarray, list[tuple[
            cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]], cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray] = None

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        gate = self.gate.forward(x)
        expert_weight = self._softmax.forward(gate)
        expert_weight_sort_idx = cp.argsort(expert_weight.astype(TrainConstants.HIGH_DATA_TYPE), axis=-1).astype(
            int) if expert_weight.dtype == ml.bfloat16 else cp.argsort(expert_weight, axis=-1)
        top_expert_weight_idx = expert_weight_sort_idx[..., -ModelConstants.TOP_EXPERT_NUM:]
        top_expert_weight = cp.take_along_axis(expert_weight, top_expert_weight_idx, axis=-1)
        top_expert_weight_sum = top_expert_weight.sum(axis=-1, keepdims=True)
        top_expert_weight = top_expert_weight / top_expert_weight_sum

        routed = self._cupy.zeros_like(x)
        routed_cache_list = []
        for expert_idx, expert in enumerate(self.routed_expert_list):
            expert_ac = (expert_idx == top_expert_weight_idx)
            token_ac = expert_ac.any(axis=-1)
            if not token_ac.any():
                routed_cache_list.append(None)
                continue

            w = (top_expert_weight * expert_ac).sum(axis=-1, keepdims=True)[token_ac]
            expert_out = expert.forward(x[token_ac])
            routed[token_ac] += expert_out * w

            routed_cache_list.append((expert_ac, token_ac, w, expert_out))

        share = sum([expert.forward(x) for expert in self.share_expert_list])

        out = routed + share

        self.cache = (x, routed_cache_list, top_expert_weight, top_expert_weight_sum, top_expert_weight_idx, gate)

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError(f"{self.moe_name}未经过前向")

        x, routed_cache_list, top_expert_weight, top_expert_weight_sum, top_expert_weight_idx, gate = self.cache

        d_out = d_y

        d_x_share = sum([expert.backward(d_out) for expert in self.share_expert_list])

        d_x_routed = cp.zeros_like(x)
        d_top_expert_weight = cp.zeros_like(top_expert_weight)
        for expert, routed_cache in zip(self.routed_expert_list, routed_cache_list):
            if not routed_cache:
                continue

            expert_ac, token_ac, w, expert_out = routed_cache

            d_expert_y = d_out[token_ac]
            d_expert_out = d_expert_y * w
            d_w = cp.sum(expert_out * d_expert_y, axis=-1)

            d_x_routed[token_ac] += expert.backward(d_expert_out)
            d_top_expert_weight[expert_ac] += d_w

        d_top_expert_weight = d_top_expert_weight - top_expert_weight * cp.sum(top_expert_weight * d_top_expert_weight,
                                                                               axis=-1,
                                                                               keepdims=True)
        d_top_expert_weight = d_top_expert_weight / top_expert_weight_sum
        d_expert_weight = cp.zeros_like(gate)
        cp.put_along_axis(d_expert_weight, top_expert_weight_idx, d_top_expert_weight, axis=-1)

        d_gate = self._softmax.backward(d_expert_weight)
        d_x_gate = self.gate.backward(d_gate)

        d_x = d_x_routed + d_x_share + d_x_gate

        return d_x

    def return_param(self) -> list[Param]:
        param_list = self.gate.return_param()
        for expert in self.routed_expert_list + self.share_expert_list:
            param_list += expert.return_param()

        return param_list
