"""模型训练脚本"""

import torch
from tqdm import tqdm
from dataset import get_dataloader
from model import InputMethodModel
import config
from torch.utils.tensorboard import SummaryWriter
import time
from tokenizer import JiebaTokenizer


# TensorBoard：可视化工具，用于展示训练过程中的损失函数、准确率等指标变化。

def train_one_epoch(model,dataloader,loss_fn,optimizer,device):
    """_summary_

    Args:
        model (_type_): 模型
        dataloader (_type_)：数据集
        loss_fn (_type_): 损失函数
        optimizer (_type_): 优化器
        device (_type_): 设备
        
        return : 当前epoch的平均loss
    """
    model.train()
    total_loss=0
    
    # 清零→前向→损失→反向→更新
    
    for inputs,targets in tqdm(dataloader,desc='训练中'):
        inputs,targets=inputs.to(device),targets.to(device)
        # inputs.shape: [batch_size,seq_len]
        # targets.shape: [batch_size]
        optimizer.zero_grad()
        outputs=model(inputs)
        # outputs.shape: [batch_size,vocab_size]
        loss=loss_fn(outputs,targets)

        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss+=loss.item()
    
    return total_loss/len(dataloader)
    
    
    
    

def train():
    # 1.确定设备
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2.数据加载器
    dataloader=get_dataloader()
    
    # 3.词表
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/'vocab.txt')
       
    # 4.模型
    model=InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    
    # 5.损失函数
    loss_fn=torch.nn.CrossEntropyLoss()
    
    # 6.优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    
    # 7.tensorboard writer
    writer=SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))
    # 为 TensorBoard 创建一个带时间戳的日志目录
    
    
    # 8.开始训练
    
    best_loss=float('inf')
    
    for epoch in range(1,1+config.EPOCHS):
        print('=' * 10,f"Epoch: {epoch}",'=' * 10)
        
        # 训练一个epoch的逻辑
        loss=train_one_epoch(model,dataloader,loss_fn,optimizer,device)
        print(f"loss: {loss}")
        
        # 记录训练结果，并用 TensorBoard 可视化展示
        writer.add_scalar('loss',loss,epoch)
        
        # 9.保存最优模型
        if loss < best_loss:
            best_loss=loss
            torch.save(model.state_dict(),config.MODELS_DIR/'best.pt')
            # torch.load()
            print('模型保存成功！')
        
    writer.close()   # 关闭记录
    
   

    

if __name__=="__main__":
    train()




"""
想要看到实时数据，需要先通过以下命令启动 TensorBoard 服务：
tensorboard --logdir ./logs

--logdir 参数指定日志文件所在的目录。
TensorBoard 会递归遍历该目录下所有子文件夹，加载其中的日志文件。 
每个子文件夹将作为一个标签（run），在网页界面中可以选择查看对应数据


再去运行一下代码，

然后访问上述地址 http://localhost:6006/  即可查看实时图像
"""
