from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ConstantsLib.TrainConstants import TrainConstants
from CodeLib.CommonLib.ToolLib.MultiProcessLoadFileTool import MultiProcessLoadFileTool

import gc


class LoadPreTrainData:
    def __init__(self):
        self._multi_process_load_file_tool: MultiProcessLoadFileTool = MultiProcessLoadFileTool(
            goal_folder_path=FolderPathConstants.PRE_TRAIN_DATA_LIB_FOLDER_PATH,
            goal_file_suffix=FileSuffixConstants.TXT)

        self._ori_pre_train_text: str = "".join(self._multi_process_load_file_tool.gather_data)
        self.pre_train_data_chars_type_list: list[str] = list(set(self._ori_pre_train_text))
        self.pre_sample: list[str] = [self._ori_pre_train_text[start_id_x:start_id_x + TrainConstants.PRE_SAMPLE_LEN]
                                      for start_id_x in
                                      range(0, len(self._ori_pre_train_text), TrainConstants.PRE_SAMPLE_LEN)]

        if len(self.pre_sample[-1]) != TrainConstants.PRE_SAMPLE_LEN:
            del self.pre_sample[-1]

        self._print_pre_train_data_information()
        self._clear_cache()

    def _print_pre_train_data_information(self):
        print(f'预训练总字数：{len(self._ori_pre_train_text)}|预训练总样本：{len(self.pre_sample)}')

    def _clear_cache(self):
        del self._multi_process_load_file_tool, self._ori_pre_train_text
        gc.collect()
