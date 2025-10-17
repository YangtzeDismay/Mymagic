import torch.nn as nn  # PyTorch神经网络模块
import torch  # PyTorch深度学习框架
import numpy as np  # 数值计算库


class Pooling(nn.Module):  # 图池化模块，继承自PyTorch神经网络模块
    """
    图池化模块 - 论文第4.2.2节：系统状态嵌入生成
    将节点级别的表示聚合为图级别的表示，生成系统状态嵌入
    """
    def __init__(self, pooler):  # 初始化池化器
        super(Pooling, self).__init__()  # 调用父类初始化
        self.pooler = pooler  # 存储池化方法类型（mean/sum/max）

    def forward(self, graph, feat, n_types=None):  # 前向传播函数
        """
        执行图池化操作
        graph: DGL图对象
        feat: 节点特征矩阵 [N, D]
        n_types: 节点类型数量（如果需要按类型池化）
        """
        # Implement node type-specific pooling  # 实现节点类型特定的池化
        with graph.local_scope():  # 使用图的局部作用域，避免修改原图
            if not n_types:  # 如果不需要按节点类型池化
                if self.pooler == 'mean':  # 平均池化 - 论文4.2.2节推荐方法
                    return feat.mean(0, keepdim=True)  # 对所有节点特征求平均
                elif self.pooler == 'sum':  # 求和池化
                    return feat.sum(0, keepdim=True)  # 对所有节点特征求和
                elif self.pooler == 'max':  # 最大池化
                    return feat.max(0, keepdim=True)  # 取所有节点特征的最大值
                else:  # 不支持的池化方法
                    raise NotImplementedError  # 抛出未实现异常
            else:  # 需要按节点类型进行池化
                result = []  # 存储各类型节点的池化结果
                for i in range(n_types):  # 遍历每种节点类型
                    mask = (graph.ndata['type'] == i)  # 创建类型i的节点掩码
                    if not mask.any():  # 如果该类型没有节点
                        result.append(torch.zeros((1, feat.shape[-1]), device=feat.device))  # 添加零向量
                    elif self.pooler == 'mean':  # 平均池化
                        result.append(feat[mask].mean(0, keepdim=True))  # 对该类型节点求平均
                    elif self.pooler == 'sum':  # 求和池化
                        result.append(feat[mask].sum(0, keepdim=True))  # 对该类型节点求和
                    elif self.pooler == 'max':  # 最大池化
                        result.append(feat[mask].max(0, keepdim=True))  # 对该类型节点取最大值
                    else:  # 不支持的池化方法
                        raise NotImplementedError  # 抛出未实现异常
                result = torch.cat(result, dim=-1)  # 沿特征维度拼接各类型的池化结果
                return result  # 返回拼接后的图级表示
                
