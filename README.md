本模型采用DeepSeek-2架构用cupy手写制成，包含预训练，后训练，微调。
这个项目的训练数据目前只上传了2000万字左右的预训练文章，与几万条微调数据，
如果需要需要训练数据请在抖音搜索腾云程序员（头像一只黑白猴子）。

PreTrain文件为模型预训练
NextTrain文件为模型后训练
Chat文件则是推力交互部分

训练参数主要在TrainConstants
默认参数请看下文：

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

控制模型参数量文件主要在CodeLib\ModuleLib\TransformerModuleLib\InnerConstants\ModelConstants
默认参数请看下文：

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

注意，由于上传到github的原因，会丢失根目录,
操作指南：
首先创建一个根目录将-
  -CodeLib
  -TrainDataLib
  -ProjectCacheLib
  -RollbackLib
  -LogLib
这几个文件夹移动至根目录中，如没有自新创建

其中TrainDataLib较为特殊，里面有两个内置的文件夹
非常重要，用于放置数据集

如果以上操作过于麻烦，且使用者会使用python
可以选择修改FolderPathConstants文件

项目中可能会有些许bug存在，可以在抖音找我（前面说过我叫腾云程序员）

目前项目稳定支持的数据类型为float32，默认数据类型:
   DATA_TYPE: DTypeLike = md.bfloat16
   HIGH_DATA_TYPE: DTypeLike = cp.float16
   
为混合进度训练DATA_TYPE为主数据类型，可选择:
   DATA_TYPE: DTypeLike = md.float32
   HIGH_DATA_TYPE: DTypeLike = cp.float32

不过混合精度可能会导致loss下降缓慢

默认参数下本项目在1060 5GB下只会占用最多3.8GB的空间，
参数量在1.45亿左右
激活参数为6000万左右

由于作者的显卡极差，导致不能够搞大模型，所以只能够调1.45亿
，使用者有条件可以自定义参数，切记最好任何参数都是复数，尤其是rope

后训练数据较为特殊可以继续在抖音找我要完整的后训俩数据

下一个版本的更新时间不确定，因为作者我只有14岁学业较重。
再见，记得给我的项目点个小星星，总有一天我的1060跑出的效果也会超过5090
