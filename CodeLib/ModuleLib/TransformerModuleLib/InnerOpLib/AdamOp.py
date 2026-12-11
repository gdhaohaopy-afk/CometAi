from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param

import cupy as cp


class Adam:
    def __init__(self):
        self._step: int = 0

    def update(self, param_list: list[Param], lr: float):
        self._step += 1

        for param in param_list:
            param.grad = cp.clip(param.grad, -ModelConstants.GRAD_CLIP_NUM, ModelConstants.GRAD_CLIP_NUM)

            param.m = param.m * ModelConstants.BETA1 + (1 - ModelConstants.BETA1) * param.grad
            param.v = param.v * ModelConstants.BETA2 + (1 - ModelConstants.BETA2) * param.grad * param.grad

            m = param.m / (1 - ModelConstants.BETA1 ** self._step)
            v = param.v / (1 - ModelConstants.BETA2 ** self._step)

            param.value -= (lr * m) / (cp.sqrt(v) + ModelConstants.ADAM_EPS)

            param.init_grad()
