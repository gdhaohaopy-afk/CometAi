from cupy.typing import DTypeLike

import ml_dtypes as md
import cupy as cp


class TrainConstants:
    DATA_TYPE: DTypeLike = md.bfloat16
    HIGH_DATA_TYPE: DTypeLike = cp.float16

    PRE_SAMPLE_LEN: int = 512
    PRE_BATCH_SIZE: int = 4
    PRE_EPOCH: int = 1
    PRE_LR: float = 0.0008
    PRE_LR /= PRE_BATCH_SIZE

    NEXT_BATCH_SIZE: int = 1
    NEXT_EPOCH: int = 1
    NEXT_LR: float = 0.00008
    NEXT_LR /= NEXT_BATCH_SIZE
