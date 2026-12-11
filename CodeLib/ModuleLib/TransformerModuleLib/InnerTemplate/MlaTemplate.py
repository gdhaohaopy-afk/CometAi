from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.LinearTemplate import Linear
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.RmsNormTemplate import RmsNorm
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.SoftmaxOp import Softmax
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.RopeOp import Rope
from typing import Any

import cupy as cp


class Mla:
    def __init__(self, mla_name: str, dim: int):
        self.mla_name = mla_name
        self.dim = dim

        self._cupy: Cupy = Cupy()
        self._softmax: Softmax = Softmax()
        self._rope: Rope = Rope(dim=ModelConstants.ROPE_DIM)
        self.q_low_rank: Linear = Linear(linear_name=f"{self.mla_name}_q_low_rank",
                                         dim=(self.dim, ModelConstants.Q_LOW_RANK_DIM), open_bias=False)
        self.kv_low_rank: Linear = Linear(linear_name=f"{self.mla_name}_kv_low_rank",
                                          dim=(self.dim, ModelConstants.KV_LOW_RANK_DIM), open_bias=False)
        self.q_low_rank_rmsnorm: RmsNorm = RmsNorm(rmsnorm_name=f"{self.mla_name}_q_low_rank_rmsnorm",
                                                   dim=ModelConstants.Q_LOW_RANK_DIM)
        self.kv_low_rank_rmsnorm: RmsNorm = RmsNorm(rmsnorm_name=f"{self.mla_name}_kv_low_rank_rmsnorm",
                                                    dim=ModelConstants.KV_LOW_RANK_DIM)
        self.q: Linear = Linear(linear_name=f"{self.mla_name}_q",
                                dim=(ModelConstants.Q_LOW_RANK_DIM, ModelConstants.ATTENTION_DIM), open_bias=False)
        self.k: Linear = Linear(linear_name=f"{self.mla_name}_k",
                                dim=(ModelConstants.KV_LOW_RANK_DIM, ModelConstants.ATTENTION_DIM), open_bias=False)
        self.v: Linear = Linear(linear_name=f"{self.mla_name}_v",
                                dim=(ModelConstants.KV_LOW_RANK_DIM, ModelConstants.ATTENTION_DIM), open_bias=False)
        self.o: Linear = Linear(linear_name=f"{self.mla_name}_o", dim=(ModelConstants.ATTENTION_DIM, self.dim),
                                open_bias=False)

        self.qk_scale: float = self._cupy.array(
            1 / cp.sqrt(ModelConstants.ATTENTION_DIM // ModelConstants.ATTENTION_HEAD_NUM))
        self.mask: cp.ndarray = None
        self.cache: dict[str, Any] = None

    def _share_head(self, x: cp.ndarray, batch_size: int, seq_len: int) -> cp.ndarray:
        return x.reshape(batch_size, seq_len, ModelConstants.ATTENTION_HEAD_NUM, -1).swapaxes(-2, -3)

    def _gather_head(self, x: cp.ndarray, batch_size: int, seq_len: int) -> cp.ndarray:
        return x.swapaxes(-2, -3).reshape(batch_size, seq_len, -1)

    def _create_mask(self, qk_last_two_shape: tuple[int, int]):
        if self.mask is None or self.mask.shape[-2:] != qk_last_two_shape:
            self.mask = cp.where(self._cupy.tril(self._cupy.ones(qk_last_two_shape)) == 1, 0, -cp.inf)[None, None, :, :]

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        batch_size, seq_len = x.shape[:-1]

        q_low_rank_x = self.q_low_rank_rmsnorm.forward(self.q_low_rank.forward(x))
        kv_low_rank_x = self.kv_low_rank_rmsnorm.forward(self.kv_low_rank.forward(x))

        q = self._share_head(self.q.forward(q_low_rank_x), batch_size, seq_len)
        k = self._share_head(self.k.forward(kv_low_rank_x), batch_size, seq_len)
        v = self._share_head(self.v.forward(kv_low_rank_x), batch_size, seq_len)

        self._rope.create_cos_sin(seq_len)
        q[..., ModelConstants.NOPE_DIM:] = self._rope.forward(q[..., ModelConstants.NOPE_DIM:])
        k[..., ModelConstants.NOPE_DIM:] = self._rope.forward(k[..., ModelConstants.NOPE_DIM:])

        qk = self._cupy.array(q.astype(TrainConstants.HIGH_DATA_TYPE) @ k.swapaxes(-1, -2).astype(
            TrainConstants.HIGH_DATA_TYPE)) * self.qk_scale
        self._create_mask(qk.shape[-2:])
        qk += self.mask
        scores = self._softmax.forward(qk)

        attention_weight = self._cupy.array(
            scores.astype(TrainConstants.HIGH_DATA_TYPE) @ v.astype(TrainConstants.HIGH_DATA_TYPE))
        attention_weight = attention_weight.swapaxes(-2, -3).reshape(batch_size, seq_len, -1)

        out = self.o.forward(attention_weight)

        self.cache = {
            "x_shape": (batch_size, seq_len),
            "q": q,
            "k": k,
            "v": v,
            "scores": scores
        }

        return out

    def backward(self, d_y: cp.ndarray) -> cp.ndarray:
        if self.cache is None:
            raise RuntimeError(f"{self.mla_name}未经过forward")

        batch_size, seq_len = self.cache["x_shape"]
        q = self.cache["q"]
        k = self.cache["k"]
        v = self.cache["v"]
        scores = self.cache["scores"]

        d_out = d_y
        d_attention_weight = self.o.backward(d_out)

        d_attention_weight = d_attention_weight.reshape(batch_size, seq_len, ModelConstants.ATTENTION_HEAD_NUM,
                                                        -1).swapaxes(-2, -3)

        d_scores = (d_attention_weight.astype(TrainConstants.HIGH_DATA_TYPE) @ v.swapaxes(-1, -2).astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE)

        d_qk = self._softmax.backward(d_scores) * self.qk_scale

        d_q = (d_qk.astype(TrainConstants.HIGH_DATA_TYPE) @ k.astype(TrainConstants.HIGH_DATA_TYPE)).astype(
            TrainConstants.DATA_TYPE)
        d_k = (q.swapaxes(-1, -2).astype(TrainConstants.HIGH_DATA_TYPE) @ d_qk.astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE).swapaxes(-1, -2)

        d_q[..., ModelConstants.NOPE_DIM:] = self._rope.backward(d_q[..., ModelConstants.NOPE_DIM:])
        d_k[..., ModelConstants.NOPE_DIM:] = self._rope.backward(d_k[..., ModelConstants.NOPE_DIM:])

        d_q = self.q.backward(self._gather_head(d_q, batch_size, seq_len))
        d_k = self.k.backward(self._gather_head(d_k, batch_size, seq_len))
        d_v = self.v.backward(
            self._gather_head((scores.swapaxes(-1, -2).astype(
                TrainConstants.HIGH_DATA_TYPE) @ d_attention_weight.astype(TrainConstants.HIGH_DATA_TYPE)).astype(
                TrainConstants.DATA_TYPE), batch_size, seq_len))

        d_x_q_low_rank = self.q_low_rank.backward(self.q_low_rank_rmsnorm.backward(d_q))
        d_x_kv_low_rank = self.kv_low_rank.backward(self.kv_low_rank_rmsnorm.backward(d_k + d_v))
        d_x = d_x_q_low_rank + d_x_kv_low_rank

        return d_x

    def return_param(self) -> list[Param]:
        return self.q_low_rank.return_param() + self.kv_low_rank.return_param() + self.q_low_rank_rmsnorm.return_param() + self.kv_low_rank_rmsnorm.return_param() + self.q.return_param() + self.k.return_param() + self.v.return_param() + self.o.return_param()
