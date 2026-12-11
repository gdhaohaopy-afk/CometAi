class ModelConstants:
    EMBED_DIM: int = 512

    LAYER_NUM: int = 8

    ATTENTION_DIM: int = EMBED_DIM
    ATTENTION_HEAD_NUM: int = 8
    ATTENTION_HEAD_DIM: int = ATTENTION_DIM // ATTENTION_HEAD_NUM

    Q_LOW_RANK_DIM: int = ATTENTION_DIM // 4
    KV_LOW_RANK_DIM: int = ATTENTION_DIM // 8

    ROPE_CACHE_MAXIMUM: int = 1200
    ROPE_BASE_NUM: int = 10000
    ROPE_DIM: int = ATTENTION_HEAD_DIM // 2
    NOPE_DIM: int = ATTENTION_HEAD_DIM - ROPE_DIM

    EXPERT_DIM = ATTENTION_DIM * 2
    ROUTED_EXPERT_NUM: int = 10
    SHARE_EXPERT_NUM: int = 1
    TOP_EXPERT_NUM: int = 2

    LOSS_EPS: float = 1e-8
    RMSNORM_EPS: float = 1e-8
    ADAM_EPS: float = 1e-6

    BETA1: float = 0.9
    BETA2: float = 0.999

    GRAD_CLIP_NUM: float = 5.0
