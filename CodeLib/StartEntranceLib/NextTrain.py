from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.ModuleLib.MainGatherModule import MainGather

import numpy as np


class NextTrain(MainGather):
    def __init__(self):
        super().__init__()

        self._batch_sample_idx: list[np.ndarray] = []

        self._create_batch_sample_idx()

        self._print_next_train_information()

        self.transformer.train(epoch_num=TrainConstants.NEXT_EPOCH, batch_sample_idx=self._batch_sample_idx,
                               lr=TrainConstants.NEXT_LR, save_intercal=1000, save_rollback_interval=100000,
                               rollback_folder_path=FolderPathConstants.NEXT_ROLLBACK_LIB_FOLDER_PATH)

    def _create_batch_sample_idx(self):
        ori_sample_idx = [[self.chars_index[char] for char in sample] for sample in self.next_sample]
        sample_len_list = [len(sample) for sample in ori_sample_idx]
        sample_sort_idx = np.argsort(np.array(sample_len_list)).astype(np.int32)
        sort_sample_idx = [ori_sample_idx[sample_idx] for sample_idx in sample_sort_idx]

        match_shape = None
        single_batch_cache = []
        for sample in sort_sample_idx:
            if not sample:
                continue

            sample_len = len(sample)

            if match_shape is None:
                match_shape = sample_len

            if match_shape == sample_len and len(single_batch_cache) < TrainConstants.NEXT_BATCH_SIZE:
                single_batch_cache.append(sample)

            else:
                self._batch_sample_idx.append(np.array(single_batch_cache, dtype=np.int32))
                single_batch_cache.clear()
                match_shape = sample_len
                single_batch_cache.append(sample)

        if single_batch_cache:
            self._batch_sample_idx.append(np.array(single_batch_cache, dtype=np.int32))

    def _print_next_train_information(self):
        print(f'后训练总批次数量：{len(self._batch_sample_idx)}')


if __name__ == '__main__':
    NextTrain()
