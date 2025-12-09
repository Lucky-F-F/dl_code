"""模型推理脚本"""
import torch
from dataset import get_dataloader
import config
from model import InputMethodModel
from tokenizer import JiebaTokenizer

def predict_batch(input_tensor,model):
    """对一个 batch_size 的输入进行预测

    Args:
        input_tensor :输入张量，形状[batch_size,seq_len]
        model ：输入法模型
    Returns:
        每个样本 top-5 的"索引"列表   [batch_size,5]
    """
    
    with torch.no_grad():        # 不需要梯度计算
        output=model(input_tensor)  # [batch_size,vocab_size]

        top5_indexes=torch.topk(output,k=5,dim=-1).indices    # [batch_size,5]
        # torch.topk(),返回的是一个元组 (tuple)，包含两个张量,(value,indices)，张量中最大的 k 个值及其索引
        # torch.topk() 只是从结果中选取数值，不影响梯度，不涉及梯度,是一个索引操作，不是可微分的运算,所以也可以不放在with torch.no_grad()内
        
    top5_indexes_list=top5_indexes.tolist()   # 二维张量 转成 二维列表，因为张量不能当列表索引
    
    return top5_indexes_list

def predict(text,tokenizer,device,model):
    """对单条文本进行预测  ---  batch_size=1

    Args:
        text :用户输入文本
        tokenizer：JiebaTokenizer实例
        device ：设备
        model ：输入法模型

    Returns:
        top-5 预测结果"词汇"列表
    """
    # 1.处理输入文本  (分词、编码即转成对应索引、索引再转为形状为[batch_size,seq_len]的张量)
    indexes=tokenizer.encode(text)
    input_tensor= torch.tensor([indexes]).to(device)        # （一维）索引  ->  (二维)索引 ->  张量形式
    
    # 2.预测逻辑
    top5_indexes_list=predict_batch(input_tensor,model)
    top5_tokens=[tokenizer.index2word[index] for index in top5_indexes_list[0]]
    
    return top5_tokens

def run_predict():
    """启动预测交互程序"""
    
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
    
    # 4.交互
    print("欢迎使用输入法模型（输入 q 或者 quit 退出系统）")
    
    input_history=''
    
    while True:
        user_input=input("> ")
        if user_input in ['q','quit']:
            break
        if user_input.strip()=='':
            print("请输入内容")
            continue
        input_history += user_input
        print(f"输入历史: {input_history}")
        top5_tokens=predict(input_history,tokenizer,device,model)
        print(f"预测结果：{top5_tokens}")

if __name__=='__main__':
    run_predict()
    
    
    
