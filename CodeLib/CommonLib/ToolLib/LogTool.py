from CodeLib.CommonLib.ConstantsLib.FolderPathConstants import FolderPathConstants
from CodeLib.CommonLib.ConstantsLib.FileSuffixConstants import FileSuffixConstants
from CodeLib.CommonLib.ToolLib.LoadWriteFileTool import LoadWriteFileTool


class LogTool:
    def __init__(self, file_name: str):
        self._load_write_file_tool: LoadWriteFileTool = LoadWriteFileTool(
            folder_path=FolderPathConstants.LOG_LIG_FOLDER_PATH, file_name=file_name,
            file_suffix=FileSuffixConstants.TXT)

    def write(self, log: str, whether_print: bool = True):
        if whether_print:
            print(log)

        self._load_write_file_tool.data = log + "\n"
        self._load_write_file_tool.save_map[self._load_write_file_tool.file_suffix](write_type="a+")
