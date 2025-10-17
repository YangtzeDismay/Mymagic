import torch.nn.functional as F  # PyTorch函数式接口，提供各种激活函数和损失函数
import torch
import torch.nn as nn
import random
import dgl


def sce_loss(x, y, alpha=3):  # 缩放余弦误差损失函数 - 论文第4.2.3节核心创新
    """
    缩放余弦误差(Scaled Cosine Error)损失函数
    论文第4.2.3节：专门设计用于图掩码自编码器的损失函数
    通过缩放因子α控制难易样本的学习强度，提升异常检测效果
    """
    x = F.normalize(x, p=2, dim=-1)  # L2归一化预测特征，使其位于单位超球面上
    y = F.normalize(y, p=2, dim=-1)  # L2归一化目标特征，使其位于单位超球面上
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)  # 计算1-余弦相似度，并应用α次幂缩放
    # 论文公式(8)：L_sce = (1 - cos(x,y))^α，其中α=3为论文推荐值
    loss = loss.mean()  # 对批次中所有样本取平均，得到最终损失值
    return loss  # 返回缩放余弦误差损失


def htk_gae_loss(g, node_embeddings, mask_nodes, original_features, 
                reconstructed_features, subgraph_embeddings=None, lambda_weight=0.1):
    """
    HTK-GAE总损失函数（替代原有的MAGIC损失函数）
    
    Args:
        g: DGL图对象
        node_embeddings: 节点嵌入
        mask_nodes: 掩码节点
        original_features: 原始特征
        reconstructed_features: 重构特征
        subgraph_embeddings: 子图嵌入（可选）
        lambda_weight: 正则化权重
        
    Returns:
        total_loss: 总损失
        loss_dict: 损失字典
    """
    
    # ========== 1. 掩码特征重构损失 (L_fr) ==========
    # 重构被掩码节点的特征 - 保持MAGIC的核心功能
    x_init = original_features[mask_nodes]    # 原始被掩码节点特征
    x_rec = reconstructed_features[mask_nodes]  # 重构的被掩码节点特征
    feature_recon_loss = sce_loss(x_rec, x_init, alpha=3)
    
    # ========== 2. 基于样本的结构重构损失 (L_sr) ==========
    # 学习图的拓扑结构 - 保持MAGIC的结构学习能力
    threshold = min(10000, g.num_nodes())  # 限制采样数量
    
    # 负样本：不存在边的节点对
    negative_edge_pairs = dgl.sampling.global_uniform_negative_sampling(g, threshold)
    
    # 正样本：存在边的节点对
    positive_edge_pairs = random.sample(range(g.number_of_edges()), threshold)
    positive_edge_pairs = (g.edges()[0][positive_edge_pairs], g.edges()[1][positive_edge_pairs])
    
    # 获取采样节点对的嵌入表示
    sample_src = node_embeddings[torch.cat([positive_edge_pairs[0], negative_edge_pairs[0]])]
    sample_dst = node_embeddings[torch.cat([positive_edge_pairs[1], negative_edge_pairs[1]])]
    
    # 通过MLP预测边存在概率
    edge_recon_fc = nn.Linear(node_embeddings.shape[-1] * 2, 1).to(node_embeddings.device)
    y_pred = edge_recon_fc(torch.cat([sample_src, sample_dst], dim=-1)).squeeze(-1)
    
    # 构建标签：正样本为1，负样本为0
    y = torch.cat([torch.ones(len(positive_edge_pairs[0])), 
                   torch.zeros(len(negative_edge_pairs[0]))]).to(node_embeddings.device)
    
    # 计算结构重构损失
    structure_recon_loss = F.binary_cross_entropy_with_logits(y_pred, y)
    
    # ========== 3. 细粒度子图正则化损失 (HTK-GAE特有) ==========
    if subgraph_embeddings is not None:
        from .subgraph_regularization import SubgraphRegularizer
        subgraph_regularizer = SubgraphRegularizer(
            hidden_dim=node_embeddings.shape[-1],
            temperature=1.0,
            mask_rate=0.5,
            sampling_strategy='mixed'
        )
        subgraph_loss = subgraph_regularizer(
            g, node_embeddings, mask_nodes
        )
    else:
        subgraph_loss = torch.tensor(0.0, device=reconstructed_features.device)
    
    # ========== 4. 总损失 ==========
    # L_total = L_fr + L_sr + λ * L_subgraph
    total_loss = feature_recon_loss + structure_recon_loss + lambda_weight * subgraph_loss
    
    # ========== 5. 损失字典 ==========
    loss_dict = {
        'total_loss': total_loss.item(),
        'feature_recon_loss': feature_recon_loss.item(),
        'structure_recon_loss': structure_recon_loss.item(),
        'subgraph_loss': subgraph_loss.item()
    }
    
    return total_loss, loss_dict


def original_magic_loss(reconstructed_features, original_features, alpha_l=2):
    """
    原有的MAGIC损失函数（用于对比实验）
    
    Args:
        reconstructed_features: 重构特征
        original_features: 原始特征
        alpha_l: 损失函数参数
        
    Returns:
        loss: 重构损失
    """
    return sce_loss(reconstructed_features, original_features, alpha=alpha_l)
