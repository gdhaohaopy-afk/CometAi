from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.CreateWayConstants import CreateWayConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy

import ml_dtypes as md
import cupy as cp


class Param:
    def __init__(self, param_name: str, dim: tuple[int, ...] | int, create_way: str, file_name: str,
                 only_param: bool = False, init_reduce: bool = True):
        self.param_name = param_name
        self.dim = dim
        self.create_way = create_way
        self.file_name = file_name
        self.only_param = only_param
        self.init_reduce = init_reduce

        self._whether_in_all_create_way()

        self._cupy: Cupy = Cupy()
        self._load_write_tool: LoadWriteFileTool = LoadWriteFileTool(
            folder_path=FolderPathConstants.PROJECT_CACHE_LIB_FOLDER_PATH,
            file_name=self.file_name,
            file_suffix=FileSuffixConstants.NPY
        )

        self.value: cp.ndarray = None
        self.grad: cp.ndarray | float = None
        self.m: cp.ndarray | None = None
        self.v: cp.ndarray | None = None

        self.load()
        self.init_grad()
        self.init_mv()

    def _whether_in_all_create_way(self):
        if not self.create_way in CreateWayConstants.ALL_CREATE_WAY:
            raise RuntimeError(f'{self.create_way}的创建方式未找到-create_way={self.create_way}')

    def _create_value(self):
        create_map = {
            CreateWayConstants.RANDOM_RANDN: self._cupy.random_randn,
            CreateWayConstants.ZEROS: self._cupy.zeros,
            CreateWayConstants.ONES: self._cupy.ones,
            CreateWayConstants.EYE: self._cupy.eye,
        }

        if self.create_way != CreateWayConstants.RANDOM_RANDN:
            self.value = create_map[self.create_way](self.dim)
        else:
            self.value = create_map[self.create_way](*self.dim)

        if self.init_reduce:
            self.value *= self._cupy.array(cp.sqrt(2.0 / (self.dim if type(self.dim) == int else sum(self.dim))))

    def init_grad(self):
        if self.grad is None:
            self.grad = self._cupy.zeros_like(self.value)
        else:
            self.grad.fill(0)

    def init_mv(self):
        if not self.only_param and self.value is not None:
            self.m = self._cupy.zeros_like(self.value)
            self.v = self._cupy.zeros_like(self.value)

    def load(self):
        if self._load_write_tool.load(False):
            self.value = self._cupy.array(self._load_write_tool.data)
        else:
            self._create_value()
            self.save()

    def save(self):
        """
        因为cupy不完全支持bfloat16，
        所以需要保存的时候改变数据类型
        """

        self._load_write_tool.data = self.value.astype(
            cp.float32).get() if self.value.dtype == md.bfloat16 else self.value
        self._load_write_tool.save()
