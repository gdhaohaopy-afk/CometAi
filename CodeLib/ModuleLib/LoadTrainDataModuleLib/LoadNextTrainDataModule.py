from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ToolLib.MultiProcessLoadFileTool import MultiProcessLoadFileTool

import gc


class LoadNextTrainData:
    def __init__(self):
        self._multi_process_load_file_tool: MultiProcessLoadFileTool = MultiProcessLoadFileTool(
            goal_folder_path=FolderPathConstants.NEXT_TRAIN_DATA_LIB_FOLDER_PATH,
            goal_file_suffix=FileSuffixConstants.JSON)

        self.next_train_data_chars_type_list: list[str] = []
        self.next_train_data_chars_num: int = 0
        self.next_sample: list[list[str]] = []

        self._create_next_sample()
        self._create_next_train_data_chars_type_list()
        self._print_pre_train_data_information()
        self._clear_cache()

    def _create_next_sample(self):
        for batch in self._multi_process_load_file_tool.gather_data:
            self.next_sample += batch

    def _create_next_train_data_chars_type_list(self):
        for sample in self.next_sample:
            self.next_train_data_chars_type_list += sample
            self.next_train_data_chars_num += len(sample)

        self.next_train_data_chars_type_list = list(set(self.next_train_data_chars_type_list))

    def _print_pre_train_data_information(self):
        print(f'后训练总字数：{self.next_train_data_chars_num}|后训练总样本：{len(self.next_sample)}')

    def _clear_cache(self):
        del self._multi_process_load_file_tool
        gc.collect()
