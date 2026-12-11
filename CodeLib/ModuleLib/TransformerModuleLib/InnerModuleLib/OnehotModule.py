from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.CreateWayConstants import CreateWayConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param

import cupy as cp


class Onehot:
    def __init__(self, chars_type_len: int):
        self.onehot: Param = Param(param_name="onehot", dim=chars_type_len, create_way=CreateWayConstants.EYE,
                                   file_name="OneHot", only_param=True, init_reduce=False)

        self.onehot.value = self.onehot.value.astype(cp.int8)
