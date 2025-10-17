import dgl  # Deep Graph Library，图神经网络库
import numpy as np  # 数值计算库
from tqdm import tqdm  # 进度条显示库
from utils.loaddata import transform_graph  # 导入图数据变换函数


def batch_level_train(model, graphs, train_loader, optimizer, max_epoch, device, n_dim=0, e_dim=0):  # 批次级别训练函数
    """
    批次级别的模型训练函数 - 论文第5节实现部分
    使用图掩码自编码器进行自监督训练，学习正常系统行为的表示
    
    参数说明：
    model: MAGIC模型实例
    graphs: 图数据列表
    train_loader: 训练数据加载器
    optimizer: 优化器（论文推荐Adam）
    max_epoch: 最大训练轮数
    device: 计算设备（CPU/GPU）
    n_dim: 节点特征维度
    e_dim: 边特征维度
    """
    epoch_iter = tqdm(range(max_epoch))  # 创建带进度条的训练轮次迭代器
    for epoch in epoch_iter:  # 遍历每个训练轮次
        model.train()  # 设置模型为训练模式，启用Dropout和BatchNorm的训练行为
        loss_list = []  # 初始化损失值列表，用于记录每个批次的损失
        for _, batch in enumerate(train_loader):  # 遍历训练数据加载器中的每个批次
            # 将批次中的图索引转换为DGL图对象，并移动到指定设备
            batch_g = [transform_graph(graphs[idx][0], n_dim, e_dim).to(device) for idx in batch]
            batch_g = dgl.batch(batch_g)  # 将多个图批量化为一个大图，便于并行计算
            model.train()  # 再次确保模型处于训练模式
            loss = model.compute_loss(batch_g, store_structural_loss=True)  # 前向传播：输入批次图，计算重构损失（缩放余弦误差），启用结构损失存储

            optimizer.zero_grad()  # 清零梯度缓存，防止梯度累积
            loss.backward()  # 反向传播：计算损失函数对模型参数的梯度
            optimizer.step()  # 优化器更新：根据梯度更新模型参数
            loss_list.append(loss.item())  # 记录当前批次的损失值（转换为Python标量）
            del batch_g  # 删除批次图对象，释放GPU内存
        # 更新进度条显示：显示当前轮次和平均训练损失
        epoch_iter.set_description(f"Epoch {epoch} | train_loss: {np.mean(loss_list):.4f}")
    return model  # 返回训练完成的模型
