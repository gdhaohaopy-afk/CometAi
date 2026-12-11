from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from pathlib import Path

import time
import os

"""
本程序不加入删除回滚系统的原因是因为防止误删有一次
保底机制
"""


class ClearInFolderFile:
    _EXIT: str = "exit"
    _Y: str = "y"

    def __init__(self):
        self._folder_map: dict[str, str] = {
            "1": FolderPathConstants.PROJECT_CACHE_LIB_FOLDER_PATH,
            "2": FolderPathConstants.LOG_LIG_FOLDER_PATH,
        }

        self._folder_key: str = ""

        self._print_folder_map()
        self._run()

    def _print_folder_map(self):
        for key, value in self._folder_map.items():
            print(f"{key}:{value}")

    def _handle_folder_key(self) -> bool:
        self._folder_key = input(f"请输入要删除的文件夹序号({self._EXIT}退出):")
        if self._folder_key == self._EXIT:
            exit()
        if not self._folder_key in self._folder_map:
            print('无效输入')
            return

        return True

    def _handle_remove_file(self):
        user_input = input(f"是否确认删除此文件夹中的文件({self._Y}/任意取消):")

        if user_input == self._Y:
            file_list = list(Path(self._folder_map[self._folder_key]).iterdir())
            print(f"此文件夹中含有{len(file_list)}个文件")

            for file in file_list:
                os.remove(file)
                print(f'{file}已删除')

    def _run(self):
        while True:
            while not self._handle_folder_key():
                time.sleep(0.01)

            self._handle_remove_file()


if __name__ == "__main__":
    ClearInFolderFile()
