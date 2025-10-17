import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
from functools import partial  # 函数工具库，用于偏函数
import numpy as np  # 数值计算库
import random  # 随机数生成库
import torch.optim as optim  # PyTorch优化器模块


def create_optimizer(opt, model, lr, weight_decay):  # 创建优化器函数
    """
    创建优化器 - 支持论文中使用的各种优化算法
    Adam优化器在图神经网络中表现最佳
    """
    opt_lower = opt.lower()  # 将优化器名称转为小写
    parameters = model.parameters()  # 获取模型的可训练参数
    
    # 类型检查和转换 - 确保参数类型正确
    if isinstance(lr, str):
        lr = float(lr)  # 将字符串学习率转换为浮点数
    if isinstance(weight_decay, str):
        weight_decay = float(weight_decay)  # 将字符串权重衰减转换为浮点数
    
    opt_args = dict(lr=lr, weight_decay=weight_decay)  # 构建优化器参数字典
    optimizer = None  # 初始化优化器为空
    opt_split = opt_lower.split("_")  # 按下划线分割优化器名称
    opt_lower = opt_split[-1]  # 取最后一部分作为优化器类型
    if opt_lower == "adam":  # Adam优化器 - 论文推荐，自适应学习率
        optimizer = optim.Adam(parameters, **opt_args)  # 创建Adam优化器
    elif opt_lower == "adamw":  # AdamW优化器 - 改进的权重衰减
        optimizer = optim.AdamW(parameters, **opt_args)  # 创建AdamW优化器
    elif opt_lower == "adadelta":  # Adadelta优化器 - 自适应学习率
        optimizer = optim.Adadelta(parameters, **opt_args)  # 创建Adadelta优化器
    elif opt_lower == "radam":  # RAdam优化器 - 修正Adam的方差问题
        optimizer = optim.RAdam(parameters, **opt_args)  # 创建RAdam优化器
    elif opt_lower == "sgd":  # SGD优化器 - 随机梯度下降
        opt_args["momentum"] = 0.9  # 添加动量参数，加速收敛
        return optim.SGD(parameters, **opt_args)  # 创建带动量的SGD优化器
    else:  # 不支持的优化器类型
        assert False and "Invalid optimizer"  # 抛出断言错误
    return optimizer  # 返回创建的优化器


def random_shuffle(x, y):  # 随机打乱数据函数
    """
    随机打乱训练数据，避免批次间的顺序偏置
    提高模型的泛化能力
    """
    idx = list(range(len(x)))  # 创建索引列表
    random.shuffle(idx)  # 随机打乱索引顺序
    return x[idx], y[idx]  # 按打乱的索引返回数据


def set_random_seed(seed):  # 设置随机种子函数
    """
    设置所有随机数生成器的种子，确保实验可重现
    论文实验中需要多次运行取平均值，种子确保一致性
    """
    random.seed(seed)  # 设置Python内置random模块的种子
    np.random.seed(seed)  # 设置NumPy随机数生成器的种子
    torch.manual_seed(seed)  # 设置PyTorch CPU随机数生成器的种子
    torch.cuda.manual_seed(seed)  # 设置当前GPU的随机数生成器种子
    torch.cuda.manual_seed_all(seed)  # 设置所有GPU的随机数生成器种子
    torch.backends.cudnn.determinstic = True  # 设置cuDNN为确定性模式


def create_activation(name):  # 创建激活函数
    """
    创建激活函数 - 影响神经网络的非线性表达能力
    不同激活函数适用于不同的网络层
    """
    if name == "relu":  # ReLU激活函数 - 最常用，解决梯度消失
        return nn.ReLU()  # 返回ReLU激活函数
    elif name == "gelu":  # GELU激活函数 - Transformer中常用
        return nn.GELU()  # 返回GELU激活函数
    elif name == "prelu":  # PReLU激活函数 - 可学习的负斜率
        return nn.PReLU()  # 返回PReLU激活函数
    elif name is None:  # 无激活函数
        return nn.Identity()  # 返回恒等映射
    elif name == "elu":  # ELU激活函数 - 负值时指数形式
        return nn.ELU()  # 返回ELU激活函数
    else:  # 不支持的激活函数
        raise NotImplementedError(f"{name} is not implemented.")  # 抛出未实现异常


def create_norm(name):  # 创建归一化层函数
    """
    创建归一化层 - 稳定训练过程，加速收敛
    不同归一化方法适用于不同的网络结构
    """
    if name == "layernorm":  # 层归一化 - Transformer中常用
        return nn.LayerNorm  # 返回层归一化类
    elif name == "batchnorm":  # 批量归一化 - CNN中常用
        return nn.BatchNorm1d  # 返回一维批量归一化类
    elif name == "graphnorm":  # 图归一化 - 图神经网络专用 自定义
        return partial(NormLayer, norm_type="groupnorm")  # 返回偏函数
    else:  # 无归一化
        return None  # 返回空值


class NormLayer(nn.Module):  # 自定义归一化层
    """
    自定义归一化层 - 支持图数据的归一化
    特别适用于图神经网络中的不规则数据结构
    """
    def __init__(self, hidden_dim, norm_type):  # 初始化归一化层
        super().__init__()  # 调用父类初始化
        if norm_type == "batchnorm":  # 批量归一化
            self.norm = nn.BatchNorm1d(hidden_dim)  # 创建一维批量归一化
        elif norm_type == "layernorm":  # 层归一化
            self.norm = nn.LayerNorm(hidden_dim)  # 创建层归一化
        elif norm_type == "graphnorm":  # 图归一化
            self.norm = norm_type  # 存储归一化类型
            self.weight = nn.Parameter(torch.ones(hidden_dim))  # 可学习的权重参数
            self.bias = nn.Parameter(torch.zeros(hidden_dim))  # 可学习的偏置参数

            self.mean_scale = nn.Parameter(torch.ones(hidden_dim))  # 均值缩放参数
        else:  # 不支持的归一化类型
            raise NotImplementedError  # 抛出未实现异常

    def forward(self, graph, x):  # 前向传播函数
        """
        执行归一化操作
        graph: DGL图对象（用于图归一化）
        x: 输入特征张量
        """
        tensor = x  # 保存输入张量
        if self.norm is not None and type(self.norm) != str:  # 如果使用标准归一化
            return self.norm(tensor)  # 直接应用归一化
        elif self.norm is None:  # 如果无归一化
            return tensor  # 直接返回输入

        batch_list = graph.batch_num_nodes  # 获取批次中每个图的节点数
        batch_size = len(batch_list)  # 获取批次大小
        batch_list = torch.Tensor(batch_list).long().to(tensor.device)  # 转换为张量并移到相应设备
        batch_index = torch.arange(batch_size).to(tensor.device).repeat_interleave(batch_list)  # 创建批次索引
        batch_index = batch_index.view((-1,) + (1,) * (tensor.dim() - 1)).expand_as(tensor)  # 扩展索引维度
        mean = torch.zeros(batch_size, *tensor.shape[1:]).to(tensor.device)  # 初始化均值张量
        mean = mean.scatter_add_(0, batch_index, tensor)  # 按批次累加计算均值
        mean = (mean.T / batch_list).T  # 除以节点数得到真实均值
        mean = mean.repeat_interleave(batch_list, dim=0)  # 扩展均值到所有节点

        sub = tensor - mean * self.mean_scale  # 减去缩放后的均值

        std = torch.zeros(batch_size, *tensor.shape[1:]).to(tensor.device)  # 初始化方差张量
        std = std.scatter_add_(0, batch_index, sub.pow(2))  # 按批次累加计算方差
        std = ((std.T / batch_list).T + 1e-6).sqrt()  # 计算标准差，加小值防止除零
        std = std.repeat_interleave(batch_list, dim=0)  # 扩展标准差到所有节点
        return self.weight * sub / std + self.bias  # 返回归一化后的结果
