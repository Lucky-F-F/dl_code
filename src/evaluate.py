"""模型评估脚本"""
# 本模块用于评估模型效果，评估指标为 Top-1 准确率 和 Top-5 准确率。

import torch
from tqdm import tqdm
import config
from model import InputMethodModel
from dataset import get_dataloader
from predict import predict_batch
from tokenizer import JiebaTokenizer


def evaluate(model,test_dataloader,device):
    """评估模型
    
    Args:
        model:输入法模型
        test_dataloader:数据加载器
        device:设备

    Returns:
        Top-1 准确率 和 Top-5 准确率
    """
    
    top1_acc_count=0
    top5_acc_count=0
    total_count=0
    
    for inputs,targets in tqdm(test_dataloader,desc='评估中'):
        inputs,targets=inputs.to(device),targets.tolist()   # ?????????????????????????????????????
        top5_indexes_list=predict_batch(input_tensor=inputs,model=model)
        # targets  --  [batch_size]  e.g.[1,3,5]
        # top5_indexes_list  --  [batch_size,5]  e.g.[[1,3,5,7,8],[1,3,4,5,6],[5,4,3,6,1]] 
        
        for target,top5_indexes in zip(targets,top5_indexes_list):
            if target==top5_indexes[0]:
                top1_acc_count+=1
            if target in top5_indexes:
                top5_acc_count+=1
            total_count+=1               # ??????????????????????????????????        
        # zip() 可以将多个可迭代对象中对应的元素打包成一个个元组，适合处理同时遍历多个序列的场景。
        # 它的核心特点是"并行打包"，并且以最短的序列长度为基准。 
        # zip() 返回迭代器（类似于range）， 需要转换为列表或遍历
        top1_acc=top1_acc_count/total_count
        top5_acc=top5_acc_count/total_count  
    return top1_acc,top5_acc


def run_evaluate():
    """运行评估流程"""
    # 1.确定设备
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2.词表
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/'vocab.txt')
    
    # 3.模型
    model=InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR/'best.pt',weights_only=True))  
    # torch.load() 是用来加载 PyTorch 保存的对象（模型、张量、字典等）的函数
    # model.load_state_dict() 的唯一作用就是：将保存的参数权重加载到当前模型实例中
    
    model.eval()  # 设置模型为评估模式
    
    # 4.数据集
    test_dataloader=get_dataloader(train=False)
    
    # 5.评估逻辑
    top1_acc,top5_acc=evaluate(model,test_dataloader,device)
    print('评估结果')
    print(f"top1_acc:{top1_acc}")
    print(f"top5_acc:{top5_acc}")
    
    
if __name__=="__main__":
    run_evaluate()





