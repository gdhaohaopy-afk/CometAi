from pathlib import Path

import os


class FolderPathConstants:
    """
    PROGRAM_FOLDER_PATH使用parent兼容性不强，
    后期如果要移动这个文件务必修改要本文件的
    PROGRAM_FOLDER_PATH
    """

    PROGRAM_FOLDER_PATH: str = str(Path(__file__).parent.parent.parent.parent)

    TRAIN_DATA_LIB_FOLDER_PATH: str = os.path.join(PROGRAM_FOLDER_PATH, "TrainDataLib")
    PRE_TRAIN_DATA_LIB_FOLDER_PATH: str = os.path.join(TRAIN_DATA_LIB_FOLDER_PATH, "PreTrainDataLib")
    NEXT_TRAIN_DATA_LIB_FOLDER_PATH: str = os.path.join(TRAIN_DATA_LIB_FOLDER_PATH, "NextTrainDataLib")

    PROJECT_CACHE_LIB_FOLDER_PATH: str = os.path.join(PROGRAM_FOLDER_PATH, "ProjectCacheLib")

    ROLLBACK_LIB_FOLDER_PATH: str = os.path.join(PROGRAM_FOLDER_PATH, "RollbackLib")
    PRE_ROLLBACK_LIB_FOLDER_PATH: str = os.path.join(ROLLBACK_LIB_FOLDER_PATH, "Pre")
    NEXT_ROLLBACK_LIB_FOLDER_PATH: str = os.path.join(ROLLBACK_LIB_FOLDER_PATH, "Next")

    LOG_LIG_FOLDER_PATH: str = os.path.join(PROGRAM_FOLDER_PATH, "LogLib")
