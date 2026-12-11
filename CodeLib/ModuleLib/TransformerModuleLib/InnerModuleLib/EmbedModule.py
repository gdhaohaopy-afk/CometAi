from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.CreateWayConstants import CreateWayConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param


class Embed:
    def __init__(self, chars_type_len: int):
        self.embed: Param = Param(param_name="embed", dim=(chars_type_len, ModelConstants.EMBED_DIM),
                                  create_way=CreateWayConstants.RANDOM_RANDN, file_name="Embed", only_param=False,
                                  init_reduce=True)
