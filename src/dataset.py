"""自定义Dataset"""
import torch
from torch.utils.data import Dataset,DataLoader
import pandas as pd
import config


# 1.定义Dataset
class InputMethodDataset(Dataset):
    """输入法数据集类，用于加载JSONL文件并 生成张量 """
    def __init__(self,file_path):
        """
        初始化数据集
        file_path: 数据文件路径（JSONL格式）
        """
        # JSONL → pandas DataFrame→ 字典列表
        self.data=pd.read_json(file_path,orient='records',lines=True).to_dict(orient='records')
    
    def __len__(self):
        """获取数据集样本数量"""
        return len(self.data)

    def __getitem__(self,index):
        """获取指定索引的数据样本
        param index:数据索引
        return: input_tensor,target_tensor 
        """
        input_tensor=torch.tensor(self.data[index]['input'],dtype=torch.long)
        target_tensor=torch.tensor(self.data[index]['target'],dtype=torch.long)
        return input_tensor,target_tensor


# 2.提供一个获取dataloader的方法
def get_dataloader(train=True):
    """获取数据加载器
    param train:是否加载训练集（True加载训练集，False加载测试集）
    return :DataLoader对象
    """
    path=config.PROCESSED_DATA_DIR/("train.jsonl" if train else "test.jsonl")
    dataset=InputMethodDataset(path)
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True)


if __name__=="__main__":
    train_dataloader=get_dataloader()
    test_dataloader=get_dataloader(False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for input_tensor,target_tensor in train_dataloader:
        print(input_tensor.shape)   # (batch_size,seq_len)
        print(target_tensor.shape)  # # (batch_size,)
        break




