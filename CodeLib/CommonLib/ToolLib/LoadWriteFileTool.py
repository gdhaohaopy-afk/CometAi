from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from typing import Callable

import numpy as np
import json as js
import sys
import os


class LoadWriteFileTool:
    def __init__(self, folder_path: str, file_name: str, file_suffix: str):
        self.folder_path = folder_path
        self.file_name = file_name
        self.file_suffix = file_suffix
        self.file_path: str = os.path.join(self.folder_path, f'{self.file_name}.{self.file_suffix}')

        self._whether_exists_folder_path()
        self._whether_in_all_file_suffix()

        self.load_map: dict[str, Callable] = {FileSuffixConstants.JSON: self._load_json,
                                              FileSuffixConstants.TXT: self._load_txt,
                                              FileSuffixConstants.NPY: self._load_npy, }
        self.save_map: dict[str, Callable] = {FileSuffixConstants.JSON: self._save_json,
                                              FileSuffixConstants.TXT: self._save_txt,
                                              FileSuffixConstants.NPY: self._save_npy, }

        self.data = None

    def _whether_exists_folder_path(self):
        if not os.path.exists(self.folder_path):
            raise RuntimeError(f'{self.file_name}的文件夹路径未找到-folder_path={self.folder_path}')

    def _whether_in_all_file_suffix(self):
        if not self.file_suffix in FileSuffixConstants.ALL_FILE_SUFFIX:
            raise RuntimeError(f'{self.file_name}的尾戳未找到-file_suffix={self.file_suffix}')

    def _load_json(self):
        with open(self.file_path, "r", encoding="utf-8") as file:
            return js.load(file)

    def _load_txt(self):
        with open(self.file_path, "r", encoding="utf-8") as file:
            return file.read()

    def _load_npy(self):
        return np.load(self.file_path)

    def _save_json(self, ensure_ascii: bool = False, indent: int = 2):
        with open(self.file_path, "w", encoding="utf-8") as file:
            js.dump(self.data, file, ensure_ascii=ensure_ascii, indent=indent)

    def _save_txt(self, write_type: str = "w"):
        with open(self.file_path, write_type if write_type == "a+" or write_type == "w" else "w",
                  encoding="utf-8") as file:
            file.write(self.data)

    def _save_npy(self):
        np.save(self.file_path, self.data)

    def load(self, open_log: bool = True) -> bool:
        try:
            self.data = self.load_map[self.file_suffix]()
            if open_log:
                print(f'{self.file_name}加载成功')
            return True

        except FileNotFoundError:
            print(f'{self.file_name}未找到')
            return False

        except Exception as e:
            print(f'{self.file_name}加载出现未知错误：{e}')
            return False

    def save(self, open_log: bool = False):
        try:
            self.save_map[self.file_suffix]()
            if open_log:
                print(f'{self.file_name}保存成功')

        except Exception as e:
            """
            后期模型参数需要更新，如果保存出错
            相当于白费时间，所以索性保存失败直
            接退出
            """
            print(f'{self.file_name}保存出现未知错误：{e}')

            user_input = input("是否继续训练(y/任意输入退出):")
            if user_input == "y":
                return
            else:
                sys.exit()
