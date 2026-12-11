from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool

import gc


class CharsTab:
    def __init__(self, chars_list: list[str] = "", open_print_chars_tab_information: bool = True):
        self._chars_list = chars_list
        self._open_print_chars_tab_information = open_print_chars_tab_information

        self._load_write_tool: LoadWriteFileTool = LoadWriteFileTool(
            folder_path=FolderPathConstants.PROJECT_CACHE_LIB_FOLDER_PATH, file_name="CharsTab",
            file_suffix=FileSuffixConstants.JSON)

        self.chars_type_list: list[str] = []
        self.chars_index: dict[str, int] = {}
        self.index_chars: dict[int, str] = {}

        self._load()
        self._print_chars_tab_information()
        self._clear_cache()

    def _create_chars_tab(self):
        self.chars_type_list = sorted(list(set(self._chars_list)))
        self.chars_index = {char: id_x for id_x, char in enumerate(self.chars_type_list)}
        self.index_chars = {id_x: char for id_x, char in enumerate(self.chars_type_list)}

    def _load(self):
        if self._load_write_tool.load(False):
            self.chars_type_list = self._load_write_tool.data["chars_type_list"]
            self.chars_index = self._load_write_tool.data["chars_index"]
            self.index_chars = {int(key): value for key, value in self._load_write_tool.data["index_chars"].items()}

        else:
            self._create_chars_tab()
            self._save()

    def _save(self):
        self._load_write_tool.data = {"chars_type_list": self.chars_type_list, "chars_index": self.chars_index,
                                      "index_chars": self.index_chars, }
        self._load_write_tool.save()

    def _print_chars_tab_information(self):
        if self._open_print_chars_tab_information:
            print(f'模型字表大小：{len(self.chars_type_list)}')

    def _clear_cache(self):
        del self._load_write_tool, self._chars_list
        gc.collect()
