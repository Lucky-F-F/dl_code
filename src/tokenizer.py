"""自定义分词器"""
# 本模块负责分词、词表构建、词表保存、词表加载等功能

import jieba 
import config
from tqdm import tqdm


class JiebaTokenizer:
    """基于 jieba 的分词器，用于分词、编码和词表管理"""
    
    unk_token='<unk>'
    
    def __init__(self,vocab_list):
        """初始化JiebaTokenizer

        Args:
            vocab_list:词表列表
        """
        self.vocab_list=vocab_list
        self.vocab_size=len(vocab_list)
        self.word2index={word:index for index,word in enumerate(vocab_list)}
        self.index2word={index:word for index,word in enumerate(vocab_list)}
        # self.unk_token='<unk>'   # 不能写作 实例属性，不然类方法没法用，所以需要写作 类属性
        self.unk_token_index=self.word2index[self.unk_token]
    
    
    @staticmethod  
    def tokenize(sentence):
        """对句子进行分词

        Args:
            sentence: 输入句子

        Returns:
            分词后的token列表
        """
        return jieba.lcut(sentence)
    
    
    def encode(self,sentence):
        """将句子编码为索引列表

        Args:
            sentence : 输入句子

        Returns:
            索引列表
        """
        tokens=self.tokenize(sentence)
        return [self.word2index.get(token,self.unk_token_index) for token in tokens]


    @classmethod      # 类方法
    def build_vocab(cls,sentences,vocab_path):
        """
        构建词表并保存到文件
        
        sentences: 句子列表
        vocab_path: 保存词表的文件路径
        """
        # 1、构建词表    ---  循环（切词，去重），最前边加个'<unk>'
        vocab_set=set()
        for sentence in tqdm(sentences,desc="构建词表中"):  # 一个一个处理句子字符串列表的每个句子字符串
            vocab_set.update(jieba.lcut(sentence))  # update() 是集合批量添加元素的方法，将列表中的所有元素添加到集合中。    
        vocab_list = [cls.unk_token] + list(vocab_set)
        print(f"词表大小：{len(vocab_list)}")

        # 2、保存词表
        with open(vocab_path,'w',encoding="utf-8") as f:
            f.write('\n'.join(vocab_list))    
        """
        这是Python中将列表连接成字符串的常用方法，用换行符 \n 连接
        语法格式为：字符串.join(可迭代对象)
        .join()：字符串的连接方法
        
        "\n".join(vocab_list) 的作用：
            将列表中的每个元素用换行符连接
            生成适合写入文本文件的多行字符串
            比循环写入更高效
        """


    @classmethod   # 类似 nn.Embedding.from_pretrained 的 from_pretrained
    def from_vocab(cls,vocab_path):
        """从文件中加载词表，并返回一个 JiebaTokenizer实例

        Args:
            vocab_path 词表文件路径

        Returns:
            JiebaTokenizer实例
        """
        # 1. 读取词汇表文件
        with open(vocab_path,'r',encoding='utf-8') as f:
            
            # 2. 读取所有行，去除换行符和空白
            vocab_list=[line.strip() for line in f.readlines()]   
            # f.readlines() 是 Python 中文件对象的一个方法，用于读取文件的所有行并返回一个列表，
            # 列表中的每个元素是文件的一行内容
            
        # 3. 关键：使用 cls() 创建类的新实例(工厂方法)
        # cls(vocab_list) 等价于 JiebaTokenizer(vocab_list)
        # 这实际上是在调用类的构造函数 __init__()
        return cls(vocab_list)



if __name__=='__main__':
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/'vocab.txt')
    print(f"词表大小：{tokenizer.vocab_size}")
    print(f"特殊符号：{tokenizer.unk_token}")
    print(tokenizer.encode("今天天气不错"))



