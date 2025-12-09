"""数据预处理脚本"""
# 对原始数据进行 清洗、分词、编码 与 划分，
# 生成模型可直接读取的标准格式字符串，并保存到jsonl文件中

import pandas as pd
import config
from sklearn.model_selection import train_test_split
from tqdm import tqdm  # 用于显示进度条，帮助实时监控训练与数据处理的进度
from tokenizer import JiebaTokenizer

def built_dataset(sentences,tokenizer):
    """构建数据集

    Args:
        sentences: 输入句子列表
        tokenizer：JiebaTokenizer实例
    Returns:
        数据集
    """
    indexed_sentences=[tokenizer.encode(sentence) for sentence in sentences]
    
    dataset=[]   # 字典列表
    # [{'input:[1,2,3,4,5],'target':6},{'input:[2,3,4,5,6],'target':7}]
    for sentence in tqdm(indexed_sentences,desc="构建数据集中"):
        for i in range(len(sentence)-config.SEQ_LEN):     # i:滑动窗口的开始位置
            input=sentence[i:i+config.SEQ_LEN]
            target=sentence[i+config.SEQ_LEN]
            dataset.append({'input':input,'target':target})
    return dataset


def process():
    
    # 1、读取文件
    # 使用：开发阶段用小样本，生产阶段用全量
    # df=pd.read_json("E:/NLP_code/ch04/input_method_rnn/data/raw/synthesized_.jsonl",orient="records",lines=True)
    # df=pd.read_json("./ch04/input_method_rnn/data/raw/synthesized_.jsonl",orient="records",lines=True)
    df=pd.read_json(config.RAW_DATA_DIR/"synthesized_.jsonl",orient="records",lines=True).sample(frac=1.0,random_state=42)     

    # 2、提取全部句子
    sentences=[]
    for dialog in df['dialog']:    # df['dialog']的每一行都是一个字符串列表
        for sentence in dialog:
            sentences.append(sentence.split("：")[1])  # 把字符串的user1，user2以及：都去掉
    print(f"句子总数：{len(sentences)}")
    
    # 3、划分数据集
    train_sentences,test_sentences=train_test_split(sentences,test_size=0.2,random_state=42)
    print(f"训练句子总数：{len(train_sentences)}")
    print(f"测试句子总数：{len(test_sentences)}")
    
    # 4、构建并保存词表 (基于训练集！！)   ---  循环（切词，去重），最前边加个'<unk>'
    JiebaTokenizer.build_vocab(train_sentences,config.MODELS_DIR/'vocab.txt')
    
    # 5、基于训练句子，去构建、保存训练集  ---  分词，转成id，滑动窗口构建“输入输出对”
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/'vocab.txt')
    train_dataset=built_dataset(train_sentences,tokenizer)
    # 字典列表 -> DataFrame -> json
    pd.DataFrame(train_dataset).to_json(config.PROCESSED_DATA_DIR/'train.jsonl',orient='records',lines=True)  
  
    
    # 6、基于测试句子，去构建、保存测试集  ---  分词，转成id，滑动窗口构建“输入输出对”
    test_dataset=built_dataset(test_sentences,tokenizer)
    # 字典列表 -> DataFrame -> json
    pd.DataFrame(test_dataset).to_json(config.PROCESSED_DATA_DIR/'test.jsonl',orient='records',lines=True)  
  
    

if __name__=="__main__":   # 用于判断当前模块是否作为主程序直接运行。
    process()