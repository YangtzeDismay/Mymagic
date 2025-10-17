from .gat import GAT  # 导入图注意力网络模块
from utils.utils import create_norm  # 导入归一化层创建函数
from functools import partial  # 偏函数工具，用于固定损失函数参数
from itertools import chain  # 迭代器链接工具，用于组合参数
from .loss_func import sce_loss  # 导入缩放余弦误差损失函数
import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
import dgl  # Deep Graph Library图神经网络库
import random  # 随机数生成库

# HTK-GAE模块导入
from .hierarchical_topology import HierarchicalTopologyMasking
from .subgraph_regularization import SubgraphRegularizer
from .mask_pre_generation import MaskCache


def build_model(args):  # 模型构建函数 main函数中定义
    """
    构建MAGIC模型 - 论文第4节Design Details
    创建图掩码自编码器(Graph Masked Auto-Encoder, GMAE)
    支持HTK-GAE集成
    """
    num_hidden = args.num_hidden    # 隐藏层维度d - 论文第5节超参数设置
    num_layers = args.num_layers    # GAT层数l - 论文推荐2-4层
    negative_slope = args.negative_slope  # LeakyReLU负斜率 - 论文默认0.2
    mask_rate = args.mask_rate      # 节点掩码率r - 论文第4.2.1节，默认0.5
    alpha_l = args.alpha_l          # 缩放余弦损失的幂指数γ - 论文第4.2.3节，推荐值3
    n_dim = args.n_dim             # 节点特征维度 - 数据集依赖
    e_dim = args.e_dim             # 边特征维度 - 数据集依赖

    # HTK-GAE参数（如果存在）
    use_htk_gae = getattr(args, 'use_htk_gae', False)
    mask_view = getattr(args, 'mask_view', 3)
    mask_pre_generation = getattr(args, 'mask_pre_generation', False)
    subgraph_regularization = getattr(args, 'subgraph_regularization', False)
    use_independent_masking = getattr(args, 'use_independent_masking', True)  # 独立掩码生成策略
    subgraph_sampling_strategy = getattr(args, 'subgraph_sampling_strategy', 'mixed')  # 子图正则化采样策略
    subgraph_temperature = getattr(args, 'subgraph_temperature', 1.0)  # 子图正则化温度参数
    subgraph_lambda = getattr(args, 'subgraph_lambda', 0.1)  # 子图正则化权重参数
    dataset_name = getattr(args, 'dataset', None)  # 获取数据集名称
    mask_cache_dir = getattr(args, 'mask_cache_dir', './mask_cache')  # 获取掩码缓存目录

    model = GMAEModel(  # 创建图掩码自编码器实例
        n_dim=n_dim,
        e_dim=e_dim,
        hidden_dim=num_hidden,
        n_layers=num_layers,
        n_heads=args.n_heads,       # GAT注意力头数，从配置文件读取
        activation=args.activation, # 激活函数，从配置文件读取
        feat_drop=args.dropout,    # 特征dropout率，从配置文件读取
        negative_slope=negative_slope,
        residual=args.residual,    # 残差连接，从配置文件读取
        mask_rate=mask_rate,
        norm=args.norm,            # 归一化方法，从配置文件读取
        loss_fn='sce',            # 缩放余弦误差损失 - 论文第4.2.3节核心创新
        alpha_l=alpha_l,
        # HTK-GAE参数
        use_htk_gae=use_htk_gae,
        mask_view=mask_view,
        mask_pre_generation=mask_pre_generation,
        subgraph_regularization=subgraph_regularization,
        use_independent_masking=use_independent_masking,  # 独立掩码生成策略
        subgraph_sampling_strategy=subgraph_sampling_strategy,  # 子图正则化采样策略
        subgraph_temperature=subgraph_temperature,  # 子图正则化温度参数
        subgraph_lambda=subgraph_lambda,  # 子图正则化权重参数
        dataset_name=dataset_name,  # 传递数据集名称
        mask_cache_dir=mask_cache_dir  # 传递掩码缓存目录
    )
    return model  # 返回构建好的模型


class GMAEModel(nn.Module):  # 图掩码自编码器模型类
    """
    MAGIC的核心模型：图掩码自编码器
    实现论文第4.2节Graph Representation Module
    通过掩码-重构机制学习正常系统行为的表示
    """
    def __init__(self, n_dim, e_dim, hidden_dim, n_layers, n_heads, activation,  # 初始化函数
                 feat_drop, negative_slope, residual, norm, mask_rate=0.5, loss_fn="sce", alpha_l=2,
                 # HTK-GAE新增参数
                 use_htk_gae=False,
                 mask_view=3,  # 多视角数量
                 mask_pre_generation=False,  # 掩码预生成
                 subgraph_regularization=False,  # 子图正则化
                 use_independent_masking=True,  # 独立掩码生成策略
                 subgraph_sampling_strategy='mixed',  # 子图正则化采样策略
                 subgraph_temperature=1.0,  # 子图正则化温度参数
                 subgraph_lambda=0.1,  # 子图正则化权重参数
                 dataset_name=None,  # 数据集名称，用于存储结构损失
                 mask_cache_dir='./mask_cache',  # 掩码缓存目录
                 ):
        super(GMAEModel, self).__init__()  # 调用父类初始化
        self._mask_rate = mask_rate              # 掩码率r，论文4.2.1节 - 控制掩码节点比例
        self._output_hidden_size = hidden_dim    # 输出嵌入维度
        self.recon_loss = nn.BCELoss(reduction='mean')  # 结构重构的二元交叉熵损失
        
        # HTK-GAE参数
        self.use_htk_gae = use_htk_gae
        self.mask_view = mask_view
        self.mask_pre_generation = mask_pre_generation
        self.subgraph_regularization = subgraph_regularization
        self.use_independent_masking = use_independent_masking
        self.subgraph_sampling_strategy = subgraph_sampling_strategy
        self.subgraph_temperature = subgraph_temperature
        self.subgraph_lambda = subgraph_lambda
        self.dataset_name = dataset_name  # 存储数据集名称
        self.mask_cache_dir = mask_cache_dir  # 存储掩码缓存目录

        def init_weights(m):  # 权重初始化函数 - Xavier初始化
            """权重初始化函数 - 论文推荐的权重初始化策略"""
            if isinstance(m, nn.Linear):  # 对线性层进行初始化
                nn.init.xavier_uniform(m.weight)  # Xavier均匀初始化 - 保持梯度方差稳定
                nn.init.constant_(m.bias, 0)  # 偏置初始化为0

        # 边重构MLP - 论文4.2.3节基于样本的结构重构
        # 用于预测节点对之间是否存在边，实现结构感知学习 最后的工作
        self.edge_recon_fc = nn.Sequential(  # 边重构全连接网络
            nn.Linear(hidden_dim * n_layers * 2, hidden_dim),  # 拼接源节点和目标节点嵌入
            nn.LeakyReLU(negative_slope),  # LeakyReLU激活 - 缓解梯度消失
            nn.Linear(hidden_dim, 1),  # 输出单个值
            nn.Sigmoid()  # 输出边存在概率 [0,1]
        )
        self.edge_recon_fc.apply(init_weights)  # 应用权重初始化

        assert hidden_dim % n_heads == 0  # 确保隐藏维度能被注意力头数整除
        enc_num_hidden = hidden_dim // n_heads   # 每个注意力头的隐藏维度
        enc_nhead = n_heads  # 编码器注意力头数

        dec_in_dim = hidden_dim  # 解码器输入维度
        dec_num_hidden = hidden_dim  # 解码器隐藏维度

        # 构建编码器 - 论文4.2.2节Graph Encoder
        # 多层GAT网络，用于生成节点嵌入和系统状态嵌入
        self.encoder = GAT(  # 图注意力网络编码器
            n_dim=n_dim,                    # 节点初始特征维度
            e_dim=e_dim,                    # 边特征维度
            hidden_dim=enc_num_hidden,      # 隐藏层维度
            out_dim=enc_num_hidden,         # 输出维度
            n_layers=n_layers,              # GAT层数l - 论文推荐2-4层
            n_heads=enc_nhead,              # 注意力头数 - 多头注意力机制
            n_heads_out=enc_nhead,          # 输出层注意力头数
            concat_out=True,                # 拼接多头输出 - 增强表示能力
            activation=activation,          # 激活函数
            feat_drop=feat_drop,           # 特征dropout - 防止过拟合
            attn_drop=0.0,                 # 注意力dropout
            negative_slope=negative_slope,  # LeakyReLU负斜率
            residual=residual,             # 残差连接 - 论文第4.2.2节
            norm=create_norm(norm),        # 归一化层 - 加速收敛
            encoding=True,                 # 编码模式标志
        )

        # 构建解码器 - 论文4.2.3节Graph Decoder
        # 用于掩码特征重构，学习节点特征的表示
        self.decoder = GAT(                # 图注意力网络解码器
            n_dim=dec_in_dim,              # 解码器输入维度（编码器输出维度）
            e_dim=e_dim,                   # 边特征维度
            hidden_dim=dec_num_hidden,     # 隐藏层维度
            out_dim=n_dim,                 # 输出维度（重构原始特征维度）
            n_layers=1,                    # 解码器只有一层 - 论文设计选择
            n_heads=n_heads,               # 注意力头数
            n_heads_out=1,                 # 输出层单头 - 重构不需要多头
            concat_out=True,
            activation=activation,
            feat_drop=feat_drop,
            attn_drop=0.0,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=False,                # 解码模式标志
        )

        # 掩码令牌 - 论文4.2.1节Feature Masking
        # 用于替换被掩码节点的特征，学习上下文信息
        self.enc_mask_token = nn.Parameter(torch.zeros(1, n_dim))  # 可学习的掩码令牌
        
        # 编码器到解码器的映射层 - 特征维度变换
        self.encoder_to_decoder = nn.Linear(dec_in_dim * n_layers, dec_in_dim, bias=False)

        # 设置损失函数 - 论文4.2.3节的缩放余弦误差
        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)
        
        # ========== HTK-GAE模块初始化 ==========
        if self.use_htk_gae:
            # 1. 层次化拓扑掩码模块（替代原有的随机掩码）
            self.hierarchical_masking = HierarchicalTopologyMasking(
                mask_rate=mask_rate,
                mask_view=mask_view,
                pre_generation=mask_pre_generation
            )
            
            # 2. 细粒度子图正则化模块
            if subgraph_regularization:
                self.subgraph_regularizer = SubgraphRegularizer(
                    hidden_dim=hidden_dim,
                    temperature=self.subgraph_temperature,  # 使用配置文件中的温度参数
                    mask_rate=self._mask_rate,  # 使用配置文件中的掩码率
                    sampling_strategy=self.subgraph_sampling_strategy  # 使用配置的采样策略
                )
            
            # 3. 掩码预生成缓存
            if mask_pre_generation:
                self.mask_cache = MaskCache(cache_dir=self.mask_cache_dir)
        else:
            # 保持原有的随机掩码策略（向后兼容）
            self.hierarchical_masking = None
            self.subgraph_regularizer = None
            self.mask_cache = None

    @property
    def output_hidden_dim(self):  # 输出隐藏维度属性
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):  # 损失函数设置
        """
        设置损失函数 - 论文4.2.3节核心创新
        缩放余弦误差损失：加速难易样本的学习，提升重构质量
        公式：L_sce = (1 - cos(x,y))^α，其中α控制缩放程度
        """
        if loss_fn == "sce":  # 缩放余弦误差损失
            criterion = partial(sce_loss, alpha=alpha_l)  # 固定α参数
        else:
            raise NotImplementedError  # 其他损失函数未实现
        return criterion

    def encoding_mask_noise(self, g, mask_rate=0.3):  # 特征掩码函数
        """
        特征掩码过程 - 论文4.2.1节Feature Masking
        支持HTK-GAE的层次化掩码策略，替代原有的随机掩码
        
        论文依据：HTK-GAE论文第3.3节"Multi-view Subgraph Encoding"
        要求：maintaining correspondence between vertices across different subgraphs
        """
        new_g = g.clone()  # 克隆原图，避免修改原始数据
        num_nodes = g.num_nodes()  # 获取节点总数
        
        # 使用HTK-GAE的层次化掩码策略替代原有的随机掩码
        if self.use_htk_gae and self.hierarchical_masking is not None:
            # 论文策略：使用独立掩码策略，不再基于锚点视角
            # 每种策略都提供独特的图结构视角
            
            if self.mask_pre_generation and self.mask_cache is not None:
                # 使用预生成的多视角掩码 - 线程安全操作
                try:
                    # 获取多视角掩码，使用独立掩码策略
                    multi_view_masks = self.mask_cache.sample_multi_view_masks_independent(
                        strategy='hierarchical'
                    )
                    # 使用全局感知掩码（视角0）
                    mask_nodes = multi_view_masks[0]
                except Exception as e:
                    print(f"多视角掩码采样失败，使用在线生成: {e}")
                    # 在线生成多视角掩码
                    multi_view_masks = self.hierarchical_masking.sample_multi_view_masks_independent(g, mask_rate)
                    mask_nodes = multi_view_masks[0]
            else:
                # 在线生成多视角掩码
                multi_view_masks = self.hierarchical_masking.sample_multi_view_masks_independent(g, mask_rate)
                mask_nodes = multi_view_masks[0]
            
            # 确保mask_nodes是列表格式
            if isinstance(mask_nodes, torch.Tensor):
                mask_nodes = mask_nodes.tolist()
            elif isinstance(mask_nodes, (set, tuple)):
                mask_nodes = list(mask_nodes)

            # 确保mask_nodes是整数列表
            mask_nodes = [int(node) for node in mask_nodes]
            keep_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
        else:
            # 保持原有的随机掩码策略（向后兼容）
            perm = torch.randperm(num_nodes, device=g.device)  # 随机排列节点索引
            num_mask_nodes = int(mask_rate * num_nodes)  # 计算掩码节点数量
            mask_nodes = perm[: num_mask_nodes].tolist()      # 被掩码的节点索引
            keep_nodes = perm[num_mask_nodes:].tolist()       # 保留的节点索引

        # 用掩码令牌替换被掩码节点的特征 - 论文核心操作
        # 确保掩码令牌与图数据在同一设备上 - 多GPU训练兼容性修复
        mask_token_device = self.enc_mask_token.to(new_g.device)
        new_g.ndata["attr"][mask_nodes] = mask_token_device

        return new_g, (mask_nodes, keep_nodes)  # 返回掩码后的图和节点索引

    def encoding_mask_noise_independent(self, g, mask_rate=0.3):
        """
        独立特征掩码过程 - 每种策略完全独立生成
        
        论文依据：HTK-GAE论文第3.2节"Three-level Masking Strategy"
        要求：每种掩码策略都应该能够独立生成掩码
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            new_g: 掩码后的图
            (mask_nodes, keep_nodes): 掩码节点和保留节点的索引
        """
        new_g = g.clone()  # 克隆原图，避免修改原始数据
        num_nodes = g.num_nodes()  # 获取节点总数
        
        # 使用HTK-GAE的独立掩码策略
        if self.use_htk_gae and self.hierarchical_masking is not None:
            if self.mask_pre_generation and self.mask_cache is not None:
                # 使用预生成的独立多视角掩码
                try:
                    multi_view_masks = self.mask_cache.sample_multi_view_masks_independent(
                        strategy='hierarchical'
                    )
                    # 使用全局感知掩码（视角0）
                    mask_nodes = multi_view_masks[0]
                except Exception as e:
                    print(f"独立多视角掩码采样失败，使用在线生成: {e}")
                    # 在线生成独立多视角掩码
                    multi_view_masks = self.hierarchical_masking.sample_multi_view_masks_independent(g, mask_rate)
                    mask_nodes = multi_view_masks[0]
            else:
                # 在线生成独立多视角掩码
                multi_view_masks = self.hierarchical_masking.sample_multi_view_masks_independent(g, mask_rate)
                mask_nodes = multi_view_masks[0]
            
            # 确保mask_nodes是列表格式
            if isinstance(mask_nodes, torch.Tensor):
                mask_nodes = mask_nodes.tolist()
            elif isinstance(mask_nodes, (set, tuple)):
                mask_nodes = list(mask_nodes)

            # 确保mask_nodes是整数列表
            mask_nodes = [int(node) for node in mask_nodes]
            keep_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
        else:
            # 保持原有的随机掩码策略（向后兼容）
            perm = torch.randperm(num_nodes, device=g.device)
            num_mask_nodes = int(mask_rate * num_nodes)
            mask_nodes = perm[: num_mask_nodes].tolist()
            keep_nodes = perm[num_mask_nodes:].tolist()

        # 用掩码令牌替换被掩码节点的特征
        # 确保掩码令牌与图数据在同一设备上 - 多GPU训练兼容性修复
        # 修复设备同步问题：确保掩码令牌在正确的设备上
        if hasattr(self, 'module'):  # DataParallel包装的模型
            # DataParallel模式：掩码令牌应该在主设备上
            main_device = next(self.module.parameters()).device
            mask_token_device = self.module.enc_mask_token.to(main_device)
        else:
            # 单GPU模式：掩码令牌在图数据设备上
            mask_token_device = self.enc_mask_token.to(new_g.device)
        
        new_g.ndata["attr"][mask_nodes] = mask_token_device

        return new_g, (mask_nodes, keep_nodes)

    def forward(self, g):  # 前向传播函数
        """前向传播：计算总损失 - 训练阶段使用"""
        loss = self.compute_loss(g)  # 计算重构损失
        return loss

    def compute_loss(self, g, use_independent_masking=True, store_structural_loss=False):  # 损失计算函数
        """
        计算损失函数 - 论文4.2.3节Graph Decoder
        支持HTK-GAE的细粒度子图正则化
        总损失：L = L_fr + L_sr + λ * L_subgraph (HTK-GAE)
        
        Args:
            g: DGL图对象
            use_independent_masking: 是否使用独立掩码生成，默认True
            store_structural_loss: 是否存储结构重建损失，用于步骤4实现
        """
        # ========== 掩码特征重构 ==========
        # 论文第4.2.1节：通过掩码部分节点特征，学习图的表示
        if self.use_independent_masking and self.use_htk_gae:
            # 使用独立掩码生成（新方法）
            pre_use_g, (mask_nodes, keep_nodes) = self.encoding_mask_noise_independent(g, self._mask_rate)
        else:
            # 使用基于锚点视角的掩码生成（原有方法）
            pre_use_g, (mask_nodes, keep_nodes) = self.encoding_mask_noise(g, self._mask_rate)
        
        pre_use_x = pre_use_g.ndata['attr'].to(pre_use_g.device)  # 掩码后的节点特征
        use_g = pre_use_g  # 使用掩码后的图
        
        # 编码器前向传播：生成节点嵌入 - 论文第4.2.2节
        enc_rep, all_hidden = self.encoder(use_g, pre_use_x, return_hidden=True)
        enc_rep = torch.cat(all_hidden, dim=1).to(g.device)  # 拼接所有层的输出，增强表示，确保设备一致
        rep = self.encoder_to_decoder(enc_rep).to(g.device)  # 映射到解码器输入空间，确保设备一致

        # 解码器重构特征 - 论文第4.2.3节
        recon = self.decoder(pre_use_g, rep).to(g.device)  # 重构节点特征，确保设备一致
        x_init = g.ndata['attr'][mask_nodes].to(g.device)    # 原始被掩码节点特征，确保设备一致
        x_rec = recon[mask_nodes].to(g.device)               # 重构的被掩码节点特征，确保设备一致
        
        # 计算掩码特征重构损失 - 论文公式中的L_fr
        loss = self.criterion(x_rec, x_init).to(g.device)  # 使用缩放余弦误差损失，确保设备一致

        # ========== 基于样本的结构重构 ==========
        # 论文第4.2.3节：通过结构重构学习图的拓扑信息
        threshold = min(10000, g.num_nodes())  # 限制采样数量，控制计算复杂度

        # 负样本：不存在边的节点对 - 用于对比学习
        negative_edge_pairs = dgl.sampling.global_uniform_negative_sampling(g, threshold)
        
        # 正样本：存在边的节点对 - 真实的连接关系
        positive_edge_pairs = random.sample(range(g.number_of_edges()), threshold)
        positive_edge_pairs = (g.edges()[0][positive_edge_pairs], g.edges()[1][positive_edge_pairs])
        
        # 获取采样节点对的嵌入表示
        sample_src = enc_rep[torch.cat([positive_edge_pairs[0], negative_edge_pairs[0]])].to(g.device)
        sample_dst = enc_rep[torch.cat([positive_edge_pairs[1], negative_edge_pairs[1]])].to(g.device)
        
        # 通过MLP预测边存在概率 - 结构感知学习
        y_pred = self.edge_recon_fc(torch.cat([sample_src, sample_dst], dim=-1)).squeeze(-1).to(g.device)
        
        # 构建标签：正样本为1，负样本为0
        y = torch.cat([torch.ones(len(positive_edge_pairs[0])), torch.zeros(len(negative_edge_pairs[0]))]).to(g.device)
        
        # 计算结构重构损失 - 论文公式中的L_sr
        structure_recon_loss = self.recon_loss(y_pred, y).to(g.device)  # 二元交叉熵损失，确保设备一致
        loss += structure_recon_loss
        
        # ========== 步骤4：存储结构重建损失 ==========
        # 如果启用存储模式，计算每个节点的结构重建损失
        if store_structural_loss:
            self._store_structural_losses(g, enc_rep, positive_edge_pairs, negative_edge_pairs, y_pred, y)
        
        # ========== HTK-GAE细粒度子图正则化损失 ==========
        if self.use_htk_gae and self.subgraph_regularization and self.subgraph_regularizer is not None:
            # 计算细粒度子图正则化损失
            subgraph_loss = self.subgraph_regularizer(
                g, enc_rep, mask_nodes
            )
            # 添加子图正则化损失，使用配置文件中的权重参数
            loss += (self.subgraph_lambda * subgraph_loss).to(g.device)
        
        return loss  # 返回总损失 L = L_fr + L_sr + λ * L_subgraph

    def embed(self, g):  # 嵌入生成函数
        """
        生成图嵌入 - 用于检测阶段
        输出节点嵌入，用于后续的异常检测
        不进行掩码，直接编码完整图结构
        """
        x = g.ndata['attr'].to(g.device)  # 获取节点特征
        rep = self.encoder(g, x).to(g.device)  # 编码器生成节点嵌入，不进行掩码，确保设备一致
        return rep  # 返回所有节点嵌入表示 用于knn聚类

    @property
    def enc_params(self):  # 编码器参数属性
        """编码器参数 - 用于参数分组优化"""
        return self.encoder.parameters()

    @property
    def dec_params(self):  # 解码器参数属性
        """解码器参数 - 用于参数分组优化"""
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])
    
    def _store_structural_losses(self, g, enc_rep, positive_edge_pairs, negative_edge_pairs, y_pred, y):
        """
        存储每个节点的结构重建损失 - 步骤4实现
        
        Args:
            g: DGL图对象
            enc_rep: 节点嵌入表示
            positive_edge_pairs: 正样本边对
            negative_edge_pairs: 负样本边对
            y_pred: 预测概率
            y: 真实标签
        """
        import os
        import pickle
        import numpy as np
        
        # 创建存储目录
        os.makedirs('./eval_result', exist_ok=True)
        
        # 计算每个节点的结构重建损失
        node_structural_losses = {}
        
        # 获取所有参与边预测的节点
        all_src_nodes = torch.cat([positive_edge_pairs[0], negative_edge_pairs[0]])
        all_dst_nodes = torch.cat([positive_edge_pairs[1], negative_edge_pairs[1]])
        all_nodes = torch.cat([all_src_nodes, all_dst_nodes]).unique()
        
        # 为每个节点计算结构重建损失
        for node_id in all_nodes:
            # 找到该节点参与的所有边预测
            src_mask = (all_src_nodes == node_id)
            dst_mask = (all_dst_nodes == node_id)
            
            if src_mask.any() or dst_mask.any():
                # 获取该节点相关的预测和标签
                node_preds = []
                node_labels = []
                
                # 作为源节点的边
                if src_mask.any():
                    src_indices = torch.where(src_mask)[0]
                    node_preds.extend(y_pred[src_indices].detach().cpu().numpy())
                    node_labels.extend(y[src_indices].detach().cpu().numpy())
                
                # 作为目标节点的边
                if dst_mask.any():
                    dst_indices = torch.where(dst_mask)[0]
                    node_preds.extend(y_pred[dst_indices].detach().cpu().numpy())
                    node_labels.extend(y[dst_indices].detach().cpu().numpy())
                
                # 计算该节点的平均结构重建损失
                if node_preds:
                    node_preds = np.array(node_preds)
                    node_labels = np.array(node_labels)
                    
                    # 使用二元交叉熵损失
                    from torch.nn.functional import binary_cross_entropy_with_logits
                    node_loss = binary_cross_entropy_with_logits(
                        torch.tensor(node_preds), 
                        torch.tensor(node_labels)
                    ).item()
                    
                    node_structural_losses[node_id.item()] = node_loss
        
        # 存储到文件
        structural_loss_file = './eval_result/{}/structural_losses.pkl'.format(self.dataset_name)
        # 确保目录存在
        os.makedirs(os.path.dirname(structural_loss_file), exist_ok=True)
        if os.path.exists(structural_loss_file):
            with open(structural_loss_file, 'rb') as f:
                existing_losses = pickle.load(f)
        else:
            existing_losses = {}
        
        # 更新存储的损失
        existing_losses.update(node_structural_losses)
        
        with open(structural_loss_file, 'wb') as f:
            pickle.dump(existing_losses, f)
        
        print(f"已存储 {len(node_structural_losses)} 个节点的结构重建损失")
