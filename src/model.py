"""模型结构定义"""
import torch.nn as nn
import config

class InputMethodModel(nn.Module):
    """输入法预测模型，基于RNN的序列模型"""
    
    def __init__(self,vocab_size):
        """初始化模型
        param vocab_size: 词表大小
        """
        super().__init__()
        
        # 嵌入层   将token索引映射为稠密向量
        self.embedding=nn.Embedding(num_embeddings=vocab_size,embedding_dim=config.EMBEDDING_DIM)
        
        # RNN层   处理序列数据，提取上下文特征
        self.rnn=nn.RNN(
            input_size=config.EMBEDDING_DIM,
            hidden_size=config.HIDDEN_SIZE,
            batch_first=True
        )
        
        # 全连接层   将隐藏层状态映射到词表大小的概率分布
        self.linear=nn.Linear(in_features=config.HIDDEN_SIZE,out_features=vocab_size)
            
    def forward(self,x):
        """前向传播
        x: 输入张量，形状是（batch_size,seq_len）   也就是Dataset里面的input_tensor
        return :模型输出，形状是（batch_size,vocab_size)
        """
        # 嵌入层处理输入序列
        embed=self.embedding(x)   # (batch_size,seq_len.embedding_dim)
        
        # RNN层处理嵌入向量序列
        output,_=self.rnn(embed)   # (batch_size,seq_len,hidden_size)
        
        # 取"最后一个时间步"的输出进行分类
        last_hidden_state=output[:,-1,:]       # (batch_size,hidden_size)   降维了
        result=self.linear(last_hidden_state)  # (batch_size,vocab_size)
        
        return result
        
        
    








