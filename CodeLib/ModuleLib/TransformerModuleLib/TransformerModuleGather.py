from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool
from CodeLib.CommonLib.ToolLib.LogTool import LogTool
from CodeLib.ModuleLib.TransformerModuleLib.InnerConstants.ModelConstants import ModelConstants
from CodeLib.ModuleLib.TransformerModuleLib.InnerModuleLib.EmbedModule import Embed
from CodeLib.ModuleLib.TransformerModuleLib.InnerModuleLib.OnehotModule import Onehot
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.BlockTemplate import Block
from CodeLib.ModuleLib.TransformerModuleLib.InnerTemplate.ParamTemplate import Param
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.SoftmaxOp import Softmax
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.LossOp import Loss
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.AdamOp import Adam
from numpy.typing import ArrayLike
from datetime import datetime

import numpy as np
import cupy as cp
import cupyx as cx
import os


class Transformer:
    def __init__(self, chars_type_len: int = 0, open_nan_sound: bool = True, is_train: bool = True):
        self.chars_type_len = chars_type_len
        self.open_nan_sound = open_nan_sound
        self.is_train = is_train

        self._log_tool: LogTool = LogTool(file_name="TrainLog")
        self._softmax: Softmax = Softmax()
        self._loss: Loss = Loss()
        self._adam: Adam = Adam()
        self.embed: Embed = Embed(chars_type_len=self.chars_type_len)
        self.onehot: Onehot | None = Onehot(chars_type_len=self.chars_type_len) if self.is_train else None
        self.block_list: list[Block] = [Block(block_name=f"block{i}", dim=ModelConstants.EMBED_DIM) for i in
                                        range(ModelConstants.LAYER_NUM)]

        self.cache: tuple[ArrayLike, cp.ndarray, cp.ndarray] = None
        self.single_loss: float = 0
        self.param_list: list[Param] = []

    def forward(self, input_idx: ArrayLike, return_predict: bool = False) -> cp.ndarray | None:
        x = self.embed.embed.value[input_idx]

        vector = x
        for block in self.block_list:
            vector = block.forward(vector)

        pre_predict = (vector.astype(TrainConstants.HIGH_DATA_TYPE) @ self.embed.embed.value.T.astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE)
        predict = self._softmax.forward(pre_predict)

        self.cache = (input_idx, vector, predict)

        if return_predict:
            return predict

    def _backward(self, onehot_idx: ArrayLike):
        if self.cache is None:
            raise RuntimeError("transformer未经过forward")

        input_idx, vector, predict = self.cache
        onehot = self.onehot.onehot.value[onehot_idx].astype(TrainConstants.DATA_TYPE)

        d_y = predict - onehot
        d_pre_predict = (d_y.astype(TrainConstants.HIGH_DATA_TYPE) @ self.embed.embed.value.astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE)

        d_x = d_pre_predict
        for block in reversed(self.block_list):
            d_x = block.backward(d_x)

        embed_grad = (vector.swapaxes(-1, -2).astype(TrainConstants.HIGH_DATA_TYPE) @ d_y.astype(
            TrainConstants.HIGH_DATA_TYPE)).astype(TrainConstants.DATA_TYPE).swapaxes(-1, -2)
        self.embed.embed.grad += cp.sum(embed_grad, axis=tuple(range(embed_grad.ndim - 2)))
        cx.scatter_add(self.embed.embed.grad.astype(TrainConstants.HIGH_DATA_TYPE), input_idx.ravel(),
                       d_x.reshape(-1, d_x.shape[-1]).astype(TrainConstants.HIGH_DATA_TYPE))
        self.embed.embed.grad = self.embed.embed.grad.astype(TrainConstants.DATA_TYPE)

        self._loss.calculate_now_loss(predict, onehot)

    def _update_param(self, lr: float):
        self.param_list = [self.embed.embed]
        for block in self.block_list:
            self.param_list += block.return_param()

        self._adam.update(param_list=self.param_list, lr=lr)

    def _save(self):
        for param in self.param_list:
            param.save()

    def _save_rollback(self, folder_path: str, loss: float):
        folder_path = os.path.join(folder_path, str(loss))
        if os.path.exists(folder_path):
            self._log_tool.write('保存回滚文件失败因为loss与上一次相同')
            return

        os.mkdir(folder_path)

        param_data = []
        for param in self.param_list:
            param_data.append((param.file_name, param.value))

        for file_name, value in param_data:
            load_write_file_tool = LoadWriteFileTool(folder_path=folder_path, file_name=file_name,
                                                     file_suffix=FileSuffixConstants.NPY)
            load_write_file_tool.data = value
            load_write_file_tool.save()

        print("保存回滚文件成功")

    def train(self, epoch_num: int, batch_sample_idx: list[np.ndarray], lr: float, save_intercal: int = 1000,
              save_rollback_interval: int = 100000, rollback_folder_path: str = ""):
        print(f"开启训练：{datetime.now()}")

        for epoch in range(epoch_num):
            for step, sample_idx in enumerate(batch_sample_idx):
                step = step + 1
                input_idx = sample_idx[..., :-1]
                onehot_idx = sample_idx[..., 1:]

                self.forward(input_idx, False)
                self._backward(onehot_idx)
                self._update_param(lr=lr)

                if step % save_intercal == 0:
                    self._loss.calculate_mean_loss()
                    self._save()
                    self._log_tool.write(
                        f"中间保存成功|loss:{self._loss.mean_loss}/{step}:{len(batch_sample_idx)}|time:{datetime.now()}")

                if step % save_rollback_interval == 0:
                    self._loss.calculate_mean_loss()
                    self._save_rollback(rollback_folder_path, self._loss.mean_loss)

            self._loss.calculate_mean_loss()
            self._log_tool.write(f"epoch:{epoch}|loss:{self._loss.mean_loss}|time:{datetime.now()}")
            self._save_rollback(rollback_folder_path, self._loss.mean_loss)
            self._save()
