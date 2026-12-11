from CodeLib.CommonLib.ConstantsLib.Identifier import Identifier
from CodeLib.ModuleLib.LoadTrainDataModuleLib.LoadPreTrainDataModule import LoadPreTrainData
from CodeLib.ModuleLib.LoadTrainDataModuleLib.LoadNextTrainDataModule import LoadNextTrainData
from CodeLib.ModuleLib.CharsModuleLib.CharsTabModule import CharsTab
from CodeLib.ModuleLib.TransformerModuleLib.TransformerModuleGather import Transformer

import gc


class MainGather:
    def __init__(self):
        self._load_pre_train_data: LoadPreTrainData = LoadPreTrainData()
        self._pre_train_data_chars_type_list = self._load_pre_train_data.pre_train_data_chars_type_list
        self.pre_sample = self._load_pre_train_data.pre_sample

        self._load_next_train_data: LoadNextTrainData = LoadNextTrainData()
        self._next_train_data_chars_type_list = self._load_next_train_data.next_train_data_chars_type_list
        self.next_train_data_chars_num = self._load_next_train_data.next_train_data_chars_num
        self.next_sample = self._load_next_train_data.next_sample

        self._chars_tab: CharsTab = CharsTab(
            chars_list=self._pre_train_data_chars_type_list + self._next_train_data_chars_type_list + [Identifier.END,
                                                                                                       Identifier.ANSWER,
                                                                                                       Identifier.QUESTION])
        self.chars_type_list = self._chars_tab.chars_type_list
        self.chars_index = self._chars_tab.chars_index
        self.index_chars = self._chars_tab.index_chars

        self.pre_sample_len: int = len(self.pre_sample)
        self.next_sample_len: int = len(self.next_sample)
        self.chars_type_len: int = len(self.chars_type_list)

        self._clear_cache()

        self.transformer: Transformer = Transformer(chars_type_len=self.chars_type_len, open_nan_sound=True,
                                                    is_train=True)

    def _clear_cache(self):
        del self._load_next_train_data, self._load_pre_train_data, self._chars_tab, self._pre_train_data_chars_type_list, self._next_train_data_chars_type_list
        gc.collect()
