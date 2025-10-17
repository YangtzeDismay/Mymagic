import torch.nn as nn  # PyTorch神经网络模块
import torch.nn.functional as F  # PyTorch函数式接口


class MLP(nn.Module):  # 多层感知机类，继承自PyTorch神经网络模块
    """
    多层感知机(Multi-Layer Perceptron) - 论文中用于特征变换
    两层全连接网络，中间使用ReLU激活和Dropout正则化
    """
    def __init__(self, d_model, d_ff, dropout=0.1):  # 初始化MLP
        super(MLP, self).__init__()  # 调用父类初始化
        self.w_1 = nn.Linear(d_model, d_ff)  # 第一层线性变换：输入维度→隐层维度
        self.w_2 = nn.Linear(d_ff, d_model)  # 第二层线性变换：隐层维度→输出维度
        self.dropout = nn.Dropout(dropout)  # Dropout层，防止过拟合，默认丢弃率0.1

    def forward(self, x):  # 前向传播函数
        """
        MLP前向传播：x → 线性变换 → ReLU → Dropout → 线性变换 → 输出
        实现残差连接中的非线性特征变换
        """
        return self.w_2(self.dropout(F.relu(self.w_1(x))))  # 两层MLP变换：Linear→ReLU→Dropout→Linear
