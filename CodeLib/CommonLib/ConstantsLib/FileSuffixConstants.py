class FileSuffixConstants:
    """
    后续添加新的文件类型时，需实时更新
    LoadWriteFileTool
    """

    JSON: str = "json"
    TXT: str = "txt"
    NPY: str = "npy"

    ALL_FILE_SUFFIX: list[str] = [JSON, TXT, NPY]
