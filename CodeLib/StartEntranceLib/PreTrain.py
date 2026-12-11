from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.ModuleLib.MainGatherModule import MainGather

import numpy as np


class PreTrain(MainGather):
    def __init__(self):
        super().__init__()

        self._batch_sample_idx: list[np.ndarray] = []

        self._create_batch_sample_idx()

        self._print_pre_train_information()

        self.transformer.train(epoch_num=TrainConstants.PRE_EPOCH, batch_sample_idx=self._batch_sample_idx,
                               lr=TrainConstants.PRE_LR, save_intercal=1000, save_rollback_interval=100000,
                               rollback_folder_path=FolderPathConstants.PRE_ROLLBACK_LIB_FOLDER_PATH)

    def _create_batch_sample_idx(self):
        sample_idx = np.array([[self.chars_index[char] for char in sample] for sample in self.pre_sample],
                              dtype=np.int32)
        self._batch_sample_idx = [sample_idx[start_idx:start_idx + TrainConstants.PRE_BATCH_SIZE] for start_idx in
                                  range(0, len(sample_idx), TrainConstants.PRE_BATCH_SIZE)]

    def _print_pre_train_information(self):
        print(f'预训练总批次数量：{len(self._batch_sample_idx)}')


if __name__ == '__main__':
    PreTrain()
