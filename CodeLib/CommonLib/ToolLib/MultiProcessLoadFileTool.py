from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool
from pathlib import Path
from typing import Any

import multiprocessing as mp


def _process_program(goal_folder_path: str, file_name: str, file_suffix: str, queue: mp.Process):
    load_write_file_tool = LoadWriteFileTool(folder_path=goal_folder_path, file_name=file_name, file_suffix=file_suffix)

    if load_write_file_tool.load(open_log=True):
        queue.put(load_write_file_tool.data)
    else:
        print(f'{file_name}加载失败，已放入None数据')
        queue.put(None)


class MultiProcessLoadFileTool:
    def __init__(self, goal_folder_path: str, goal_file_suffix: str):
        self.goal_folder_path = goal_folder_path
        self.goal_file_suffix = goal_file_suffix

        self.goal_file_information: list[dict[str, str]] = []
        self.process_list: list[mp.Process] = []
        self.queue: mp.Queue = mp.Queue()
        self.gather_data: list[Any] = []

        self._get_goal_file_path()
        self._append_process()
        self._start_process()
        self._get_data()

    def _get_goal_file_path(self):
        for file in Path(self.goal_folder_path).iterdir():
            file_suffix = file.suffix.replace(".", "")
            if file_suffix == self.goal_file_suffix:
                self.goal_file_information.append({"file_name": file.stem, "file_suffix": file_suffix})

    def _append_process(self):
        for file_information in self.goal_file_information:
            self.process_list.append(mp.Process(target=_process_program,
                                                args=(self.goal_folder_path, file_information["file_name"],
                                                      file_information["file_suffix"], self.queue), daemon=True))

    def _start_process(self):
        for process in self.process_list:
            process.start()

    def _get_data(self):
        while len(self.gather_data) < len(self.process_list):
            self.gather_data.append(self.queue.get())

        while None in self.gather_data:
            self.gather_data.remove(None)
