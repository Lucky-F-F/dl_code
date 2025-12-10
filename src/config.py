"""超参数配置"""

from pathlib import Path

# 项目根目录
ROOT_DIR=Path(__file__).parent.parent

# 数据路径
# RAW_DATA_DIR=ROOT_DIR / "data"/"raw"        # 使用 / 操作符 连接路径

# # 修改前（原始本地路径）
# RAW_DATA_DIR = ROOT_DIR / "data" / "raw"

# 修改后（Kaggle数据集路径）
RAW_DATA_DIR = Path('/kaggle/input/input-method-raw')  # 请替换为你的数据集名称

PROCESSED_DATA_DIR=ROOT_DIR / "data"/"processed"

# 模型和日志路径
MODELS_DIR=ROOT_DIR / "models"
LOGS_DIR=ROOT_DIR / "logs"

# 训练参数
SEQ_LEN=5           # 输入序列长度
BATCH_SIZE=64       # 批大小
EMBEDDING_DIM=128    # 嵌入层维度，输入词向量维度
HIDDEN_SIZE=256     # RNN 隐藏层维度
LEARNING_RATE=1e-3  # 学习率
EPOCHS=10           # 训练轮次

if __name__=="__main__":
    print(__file__)
    print(ROOT_DIR)
