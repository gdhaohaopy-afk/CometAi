from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool

import cupy as cp


class Loss:
    def __init__(self):
        self._load_write_file_tool: LoadWriteFileTool = LoadWriteFileTool(
            folder_path=FolderPathConstants.PROJECT_CACHE_LIB_FOLDER_PATH,
            file_name="Loss",
            file_suffix=FileSuffixConstants.NPY
        )

        self.batch_num: int = 0

        self.mean_loss: float = 0
        self.sum_loss: float = 0
        self.now_loss: float = 0

        self._load()

    def _load(self):
        if self._load_write_file_tool.load(False):
            self.sum_loss = self._load_write_file_tool.data[0]
            self.batch_num = self._load_write_file_tool.data[1]

    def _save(self):
        self._load_write_file_tool.data = cp.array([float(self.sum_loss), int(self.batch_num)])
        self._load_write_file_tool.save()

    def calculate_now_loss(self, predict: cp.ndarray, onehot: cp.ndarray):
        self.batch_num += 1
        self.now_loss = -cp.mean(
            cp.sum(cp.log(predict.astype(cp.float32) + ModelConstants.LOSS_EPS) * onehot.astype(cp.float32), axis=-1))
        self.sum_loss += self.now_loss

    def calculate_mean_loss(self):
        if self.batch_num == 0:
            print("警告batch_num等于0未调用return_now_loss")
            self.batch_num = 1

        self.mean_loss = self.sum_loss / self.batch_num

        self._save()
