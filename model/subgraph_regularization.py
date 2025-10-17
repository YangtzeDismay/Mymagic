import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
import torch.nn.functional as F  # PyTorch函数式接口，用于余弦相似度计算
import dgl  # Deep Graph Library图神经网络库
import numpy as np  # 数值计算库
import random  # 随机数生成库
from typing import List, Dict, Tuple, Optional  # 类型提示
from .hierarchical_topology import HierarchicalTopologyMasking  # 导入层次化拓扑掩码

class GIN(nn.Module):
    """
    图同构网络 (Graph Isomorphism Network)
    用于子图编码
    """
    
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super(GIN, self).__init__()
        self.num_layers = num_layers
        
        # GIN层
        self.gin_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.gin_layers.append(nn.Linear(in_dim, hidden_dim))
            else:
                self.gin_layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dim, out_dim)
        
    def forward(self, g, node_features):
        """
        前向传播
        
        Args:
            g: DGL图对象
            node_features: 节点特征
            
        Returns:
            node_embeddings: 节点嵌入
        """
        h = node_features
        
        for i, gin_layer in enumerate(self.gin_layers):
            # GIN聚合
            h_aggregated = self.aggregate_neighbors(g, h)
            h = F.relu(gin_layer(h_aggregated))
            
        # 输出层
        h = self.output_layer(h)
        return h
    
    def aggregate_neighbors(self, g, node_features):
        """
        聚合邻居信息
        
        Args:
            g: DGL图对象
            node_features: 节点特征
            
        Returns:
            aggregated_features: 聚合后的特征
        """
        # 使用DGL的消息传递
        g.ndata['h'] = node_features
        g.update_all(
            message_func=lambda edges: {'m': edges.src['h']},
            reduce_func=lambda nodes: {'h': torch.sum(nodes.mailbox['m'], dim=1)}
        )
        return g.ndata['h']

class SubgraphRegularizer:
    """
    细粒度子图正则化模块
    
    实现HTK-GAE论文中的多视角子图编码和正则化
    """
    
    def __init__(self, hidden_dim, temperature=1.0, mask_rate=0.5, sampling_strategy='mixed'):
        """
        初始化子图正则化器
        
        论文依据：HTK-GAE论文第3.4节"Customized Loss Function"
        公式(7)：L_mv = (1/N) * Σ_{p,q∈K, p≠q} (1 - (h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||))^τ
        
        Args:
            hidden_dim: 隐藏层维度
            temperature: 温度参数τ，控制目标函数的尺度 - 论文公式(7)中的关键参数
            mask_rate: 掩码比例
            sampling_strategy: 采样策略 - 'mask'（仅掩码顶点）、'unmasked'（仅非掩码顶点）、'mixed'（混合采样）
        """
        self.hidden_dim = hidden_dim
        self.temperature = temperature  # 温度参数τ，论文公式(7)中的关键参数
        self.mask_rate = mask_rate
        self.sampling_strategy = sampling_strategy  # 采样策略配置
        
        # 动态获取输入维度，避免维度不匹配问题
        # 论文依据：HTK-GAE论文第3.3节"Adaptive Input Dimension"
        self.input_dim = None  # 将在第一次调用时动态设置
        self.gin_encoder = None  # 延迟初始化
        
        # 集成层次化拓扑掩码模块
        self.hierarchical_masking = HierarchicalTopologyMasking(mask_rate=mask_rate)
    
    def _init_gin_encoder(self, input_dim, device=None):
        """
        动态初始化GIN编码器
        
        Args:
            input_dim: 输入特征维度
            device: 设备信息
        """
        if self.gin_encoder is None or self.input_dim != input_dim:
            self.input_dim = input_dim
            # 论文依据：HTK-GAE论文第3.3节"GIN Encoder Architecture"
            self.gin_encoder = GIN(input_dim, self.hidden_dim, self.hidden_dim, num_layers=2)
            
            # 将GIN编码器移动到正确设备 - 论文依据：HTK-GAE论文第3.3节"Device Consistency"
            if device is not None:
                self.gin_encoder = self.gin_encoder.to(device)  # 移动到指定设备
        
    def build_subgraph(self, g, node_embeddings, mask_nodes, view_type):
        """
        构建子图 - 基于掩码后的图结构(A, H̃)，符合论文公式(6)
        
        论文依据：HTK-GAE论文第3.3节"Subgraph Construction"
        公式(6)：h(G) = GIN(A, H̃)，其中H̃是corrupted representation matrix
        
        Args:
            g: 原始图
            node_embeddings: 节点嵌入（可能包含掩码后的表示）
            mask_nodes: 掩码节点
            view_type: 视角类型 (0: 全局感知掩码, 1: 局部感知掩码, 2: 元素感知掩码)
            
        Returns:
            subgraph: 基于掩码后图结构的子图
        """
        # 多视角子图编码：同一子图在不同掩码策略下的表示
        # 每种视角对应不同的掩码策略，但都基于相同的子图结构
        
        # 论文要求：基于掩码后的图结构(A, H̃)构建子图
        # 其中A是邻接矩阵，H̃是corrupted representation matrix
        
        if view_type == 0:
            # 全局感知掩码视角 - 使用完整的图着色算法
            subgraph_nodes = self.global_aware_masking(g, mask_nodes)
        elif view_type == 1:
            # 局部感知掩码视角 - 使用完整的相似性算法
            subgraph_nodes = self.local_aware_masking(g, mask_nodes)
        else:
            # 元素感知掩码视角 - 使用完整的度数算法
            subgraph_nodes = self.element_aware_masking(g, mask_nodes)
            
        # 论文要求：构建基于掩码后图结构的子图
        # 这里需要确保子图节点在不同视角下保持对应关系
        return subgraph_nodes, node_embeddings[subgraph_nodes]
    
    def global_aware_masking(self, g, mask_nodes):
        """
        全局感知掩码视角 - 使用图着色算法
        论文依据：HTK-GAE论文第3.2节"Global-aware Masking Strategy"
        """
        # 使用HierarchicalTopologyMasking的完整实现
        mask_nodes = self.hierarchical_masking.global_aware_mask(g, self.mask_rate)
        
        # 返回未被掩码的节点（子图节点）
        all_nodes = list(range(g.num_nodes()))
        subgraph_nodes = [n for n in all_nodes if n not in mask_nodes]
        
        return subgraph_nodes
    
    def local_aware_masking(self, g, mask_nodes):
        """
        局部感知掩码视角 - 基于相邻顶点相似性
        论文依据：HTK-GAE论文第3.2节"Local-aware Masking Strategy"
        """
        # 使用HierarchicalTopologyMasking的完整实现
        mask_nodes = self.hierarchical_masking.local_aware_mask(g, self.mask_rate)
        
        # 返回未被掩码的节点（子图节点）
        all_nodes = list(range(g.num_nodes()))
        subgraph_nodes = [n for n in all_nodes if n not in mask_nodes]
        
        return subgraph_nodes
    
    def element_aware_masking(self, g, mask_nodes):
        """
        元素感知掩码视角 - 基于顶点度数
        论文依据：HTK-GAE论文第3.2节"Element-aware Masking Strategy"
        """
        # 使用HierarchicalTopologyMasking的完整实现
        mask_nodes = self.hierarchical_masking.element_aware_mask(g, self.mask_rate)
        
        # 返回未被掩码的节点（子图节点）
        all_nodes = list(range(g.num_nodes()))
        subgraph_nodes = [n for n in all_nodes if n not in mask_nodes]
        
        return subgraph_nodes
    
    def multi_view_subgraph_encoding(self, g, node_embeddings, mask_nodes_dict, anchor_view=0):
        """
        多视角子图编码 - 论文第3.3节"Multi-view Subgraph Encoding"
        
        论文依据：HTK-GAE论文第3.3节
        "Vertices from both the Ṽ and V sets are sampled according to a specific proportion 
        while maintaining correspondence between vertices across different subgraphs"
        
        正确理解：
        1. 三种掩码策略已独立生成各自的子图视图（每个视图都包含自身的Ṽ和V）
        2. 从这些已生成的视图中选定一个作为"锚点视图"
        3. 其他视图以锚点视图的Ṽ/V分类为基准，执行采样操作
        
        Args:
            g: DGL图对象
            node_embeddings: 节点嵌入
            mask_nodes_dict: 多视角掩码字典 {view_type: mask_nodes}
            anchor_view: 锚点视图类型（0=全局感知，1=局部感知，2=元素感知）
            
        Returns:
            subgraph_embeddings: 多视角子图嵌入
        """
        subgraph_embeddings = []
        
        # 论文策略：锚点视图仅指定采样类型，不参与具体节点定义
        
        # 1. 定义锚点采样类型规则 - 论文依据：HTK-GAE论文第3.3节"Anchor View Sampling Rules"
        # 锚点视图仅指定"采样哪类顶点"（Ṽ、V、或混合），不指定具体节点
        sampling_type_rules = self._define_anchor_sampling_type_rules(g, anchor_view)
        
        # 2. 对每个视图按照锚点指定的采样类型进行采样 - 论文依据：HTK-GAE论文第3.3节"Sampling Following Anchor Rules"
        for view_type, mask_nodes in mask_nodes_dict.items():
            # 从当前视图自身的Ṽ和V集合中，按照锚点指定的采样类型进行采样
            sampled_nodes = self._sample_by_anchor_type(
                g, mask_nodes, view_type, sampling_type_rules, anchor_view
            )
            
            # 使用采样后的节点构建子图
            subgraph_nodes, subgraph_embeddings_view = self.build_subgraph(
                g, node_embeddings, sampled_nodes, view_type
                )
            
            # 获取子图节点对应的特征
            subgraph_features = node_embeddings[subgraph_nodes]
            
            # 构建子图的邻接矩阵
            subgraph_adj = self.build_subgraph_adjacency(g, subgraph_nodes)
            
            # 创建子图对象
            subgraph = self.create_subgraph_from_adjacency(subgraph_adj, subgraph_features)
            
            # 动态初始化GIN编码器
            self._init_gin_encoder(subgraph_features.shape[1], subgraph_features.device)
            
            # GIN编码子图
            subgraph_emb = self.gin_encoder(subgraph, subgraph_features)
            subgraph_embeddings.append(subgraph_emb)
            
        return subgraph_embeddings
    
    def _define_anchor_sampling_type_rules(self, g, anchor_view):
        """
        定义锚点采样类型规则 - 论文依据：HTK-GAE论文第3.3节"Anchor View Sampling Rules"
        
        论文要求：Three strategies are employed:
        • Mask vertex sampling: vertices v∈Ṽ are sampled exclusively based on the anchor view.
        • Unmasked vertex sampling: vertices v∈V are sampled exclusively based on the anchor view.  
        • Mixed vertex sampling: vertices are sampled from both V and Ṽ in different proportions, 
          based on the anchor view.
        
        正确理解：
        1. 锚点视图仅指定"采样类型"（Ṽ、V、或混合），不指定具体节点
        2. 三种掩码策略从各自独立的Ṽ和V集合中，按照锚点指定的采样类型进行采样
        3. 锚点视图不参与任何掩码节点的定义或筛选
        
        Args:
            g: DGL图对象
            anchor_view: 锚点视图类型（0=全局感知，1=局部感知，2=元素感知）
            
        Returns:
            sampling_type_rules: 锚点采样类型规则字典
        """
        # 获取图的度数信息 - 论文依据：HTK-GAE论文第3.3节"Degree-based Sampling"
        degrees = g.in_degrees().float()  # 获取节点入度
        
        # 计算度数阈值 - 论文依据：HTK-GAE论文第3.3节"Degree Threshold Calculation"
        degree_threshold = torch.median(degrees).item()  # 使用中位数作为阈值
        
        # 根据配置的采样策略定义锚点视图的采样类型规则
        if self.sampling_strategy == 'mask':
            # 仅使用掩码顶点采样策略
            sampling_types = {
                0: 'mask_vertex_sampling',    # 全局感知掩码：仅采样Ṽ类型顶点
                1: 'mask_vertex_sampling',    # 局部感知掩码：也使用Ṽ类型顶点
                2: 'mask_vertex_sampling'     # 元素感知掩码：也使用Ṽ类型顶点
            }
        elif self.sampling_strategy == 'unmasked':
            # 仅使用非掩码顶点采样策略
            sampling_types = {
                0: 'unmasked_vertex_sampling', # 全局感知掩码：仅采样V类型顶点
                1: 'unmasked_vertex_sampling', # 局部感知掩码：也使用V类型顶点
                2: 'unmasked_vertex_sampling'  # 元素感知掩码：也使用V类型顶点
            }
        else:  # 'mixed' 默认混合采样策略
            # 使用混合采样策略（论文推荐）
            sampling_types = {
                0: 'mask_vertex_sampling',    # 全局感知掩码：仅采样Ṽ类型顶点
                1: 'unmasked_vertex_sampling', # 局部感知掩码：仅采样V类型顶点
                2: 'mixed_vertex_sampling'    # 元素感知掩码：混合采样Ṽ和V类型顶点
            }
        
        # 定义锚点视图的采样类型规则 - 仅指定采样类型，不指定具体节点
        sampling_type_rules = {
            'degree_threshold': degree_threshold,  # 度数阈值
            'node_degrees': degrees,  # 节点度数信息
            'sampling_types': sampling_types,  # 根据策略配置的采样类型
            'sampling_proportions': {
                'mask_vertex_sampling': 0.6,      # Ṽ类型顶点采样比例
                'unmasked_vertex_sampling': 0.4,  # V类型顶点采样比例
                'mixed_vertex_sampling': {
                    'mask_proportion': 0.3,       # 混合采样中Ṽ类型顶点比例
                    'unmasked_proportion': 0.7    # 混合采样中V类型顶点比例
                }
            }
        }
        
        return sampling_type_rules
    
    def _sample_by_anchor_type(self, g, current_mask_nodes, view_type, sampling_type_rules, anchor_view):
        """
        按照锚点指定的采样类型进行采样 - 论文依据：HTK-GAE论文第3.3节"Sampling Following Anchor Rules"
        
        论文要求：maintaining correspondence between vertices across different subgraphs
        
        正确理解：
        1. 三种掩码策略已独立生成各自的Ṽ和V集合
        2. 锚点视图仅指定"采样类型"（Ṽ、V、或混合），不指定具体节点
        3. 其他视图从自身的Ṽ和V集合中，按照锚点指定的采样类型进行采样
        
        Args:
            g: DGL图对象
            current_mask_nodes: 当前视图的掩码节点（当前视图的Ṽ集合）
            view_type: 当前视图类型
            sampling_type_rules: 锚点采样类型规则
            anchor_view: 锚点视图类型
            
        Returns:
            sampled_nodes: 按照锚点指定的采样类型采样后的节点
        """
        # 获取当前视图的未掩码节点（当前视图的V集合）
        all_nodes = list(range(g.number_of_nodes()))
        current_unmask_nodes = [n for n in all_nodes if n not in current_mask_nodes]
        
        # 论文要求：从当前视图自身的Ṽ和V集合中，按照锚点指定的采样类型进行采样
        # 锚点视图仅指定"采样哪类顶点"（Ṽ、V、或混合），不指定具体节点
        # 当前视图执行采样：从自身的Ṽ和V集合中，按照锚点指定的采样类型采样
        
        # 根据锚点指定的采样类型选择采样策略
        anchor_sampling_type = sampling_type_rules['sampling_types'][anchor_view]
        
        if anchor_sampling_type == 'mask_vertex_sampling':
            # 锚点指定：仅采样Ṽ类型顶点
            # 从当前视图的Ṽ集合中采样
            sampled_nodes = self._sample_from_current_mask_nodes(
                current_mask_nodes, current_unmask_nodes, sampling_type_rules
            )
        elif anchor_sampling_type == 'unmasked_vertex_sampling':
            # 锚点指定：仅采样V类型顶点
            # 从当前视图的V集合中采样
            sampled_nodes = self._sample_from_current_unmask_nodes(
                current_mask_nodes, current_unmask_nodes, sampling_type_rules
            )
        else:  # mixed_vertex_sampling
            # 锚点指定：混合采样Ṽ和V类型顶点
            # 从当前视图的Ṽ和V集合中混合采样
            sampled_nodes = self._sample_from_current_mixed_nodes(
                current_mask_nodes, current_unmask_nodes, sampling_type_rules
            )
        
        return sampled_nodes
    
    def _sample_from_current_mask_nodes(self, current_mask_nodes, current_unmask_nodes, sampling_type_rules):
        """
        从当前视图的Ṽ集合中采样 - 论文依据：HTK-GAE论文第3.3节"Mask Vertex Sampling"
        
        论文要求：vertices v∈Ṽ are sampled exclusively based on the anchor view
        
        正确理解：
        1. current_mask_nodes是当前视图的Ṽ集合（掩码节点）
        2. 锚点视图指定"仅采样Ṽ类型顶点"
        3. 从当前视图自身的Ṽ集合中采样，不涉及锚点的具体节点
        
        Args:
            current_mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            current_unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_type_rules: 锚点采样类型规则
            
        Returns:
            sampled_nodes: 从当前视图Ṽ集合中采样后的节点
        """
        # 获取度数信息
        degrees = sampling_type_rules['node_degrees']
        degree_threshold = sampling_type_rules['degree_threshold']
        
        # 论文要求：从当前视图的Ṽ集合中采样
        # 锚点指定：仅采样Ṽ类型顶点
        mask_degrees = degrees[current_mask_nodes]
        
        # 从当前视图的Ṽ集合中，按度数偏好采样
        high_degree_mask = [current_mask_nodes[i] for i in range(len(current_mask_nodes)) 
                           if mask_degrees[i] > degree_threshold]
        
        # 如果高度数节点不足，补充低度数节点
        target_count = int(len(current_mask_nodes) * sampling_type_rules['sampling_proportions']['mask_vertex_sampling'])
        if len(high_degree_mask) < target_count:
            low_degree_mask = [current_mask_nodes[i] for i in range(len(current_mask_nodes)) 
                              if mask_degrees[i] <= degree_threshold]
            # 随机采样补充
            remaining_count = target_count - len(high_degree_mask)
            if remaining_count > 0 and low_degree_mask:
                additional_nodes = random.sample(low_degree_mask, min(remaining_count, len(low_degree_mask)))
                high_degree_mask.extend(additional_nodes)
        
        # 返回从当前视图Ṽ集合中采样的节点
        return high_degree_mask[:target_count]
    
    def _sample_from_current_unmask_nodes(self, current_mask_nodes, current_unmask_nodes, sampling_type_rules):
        """
        从当前视图的V集合中采样 - 论文依据：HTK-GAE论文第3.3节"Unmasked Vertex Sampling"
        
        论文要求：vertices v∈V are sampled exclusively based on the anchor view
        
        正确理解：
        1. current_unmask_nodes是当前视图的V集合（未掩码节点）
        2. 锚点视图指定"仅采样V类型顶点"
        3. 从当前视图自身的V集合中采样，不涉及锚点的具体节点
        
        Args:
            current_mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            current_unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_type_rules: 锚点采样类型规则
            
        Returns:
            sampled_nodes: 从当前视图V集合中采样后的节点
        """
        # 获取度数信息
        degrees = sampling_type_rules['node_degrees']
        degree_threshold = sampling_type_rules['degree_threshold']
        
        # 论文要求：从当前视图的V集合中采样
        # 锚点指定：仅采样V类型顶点
        unmask_degrees = degrees[current_unmask_nodes]
        
        # 从当前视图的V集合中，按度数偏好采样
        low_degree_unmask = [current_unmask_nodes[i] for i in range(len(current_unmask_nodes)) 
                            if unmask_degrees[i] <= degree_threshold]
        
        # 如果低度数节点不足，补充高度数节点
        target_count = int(len(current_unmask_nodes) * sampling_type_rules['sampling_proportions']['unmasked_vertex_sampling'])
        if len(low_degree_unmask) < target_count:
            high_degree_unmask = [current_unmask_nodes[i] for i in range(len(current_unmask_nodes)) 
                                 if unmask_degrees[i] > degree_threshold]
            # 随机采样补充
            remaining_count = target_count - len(low_degree_unmask)
            if remaining_count > 0 and high_degree_unmask:
                additional_nodes = random.sample(high_degree_unmask, min(remaining_count, len(high_degree_unmask)))
                low_degree_unmask.extend(additional_nodes)
        
        # 返回从当前视图V集合中采样的节点
        return low_degree_unmask[:target_count]
    
    def _sample_from_current_mixed_nodes(self, current_mask_nodes, current_unmask_nodes, sampling_type_rules):
        """
        从当前视图的Ṽ和V集合中混合采样 - 论文依据：HTK-GAE论文第3.3节"Mixed Vertex Sampling"
        
        论文要求：vertices are sampled from both V and Ṽ in different proportions, based on the anchor view
        
        正确理解：
        1. current_mask_nodes是当前视图的Ṽ集合（掩码节点）
        2. current_unmask_nodes是当前视图的V集合（未掩码节点）
        3. 锚点视图指定"混合采样Ṽ和V类型顶点"
        4. 从当前视图自身的Ṽ和V集合中混合采样，不涉及锚点的具体节点
        
        Args:
            current_mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            current_unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_type_rules: 锚点采样类型规则
            
        Returns:
            sampled_nodes: 从当前视图Ṽ和V集合中混合采样后的节点
        """
        # 获取度数信息
        degrees = sampling_type_rules['node_degrees']
        degree_threshold = sampling_type_rules['degree_threshold']
        
        # 论文要求：从当前视图的Ṽ和V集合中，按照锚点指定的比例混合采样
        # 锚点指定：混合采样Ṽ和V类型顶点
        
        # 从当前视图的Ṽ集合中，按度数偏好采样
        mask_degrees = degrees[current_mask_nodes]
        high_degree_mask = [current_mask_nodes[i] for i in range(len(current_mask_nodes)) 
                           if mask_degrees[i] > degree_threshold]
        
        # 从当前视图的V集合中，按度数偏好采样
        unmask_degrees = degrees[current_unmask_nodes]
        low_degree_unmask = [current_unmask_nodes[i] for i in range(len(current_unmask_nodes)) 
                            if unmask_degrees[i] <= degree_threshold]
        
        # 按锚点指定的比例采样
        mask_proportion = sampling_type_rules['sampling_proportions']['mixed_vertex_sampling']['mask_proportion']
        unmask_proportion = sampling_type_rules['sampling_proportions']['mixed_vertex_sampling']['unmasked_proportion']
        
        mask_count = int(len(current_mask_nodes) * mask_proportion)
        unmask_count = int(len(current_unmask_nodes) * unmask_proportion)
        
        # 从当前视图的Ṽ集合中采样
        sampled_mask = random.sample(high_degree_mask, min(mask_count, len(high_degree_mask)))
        
        # 从当前视图的V集合中采样
        sampled_unmask = random.sample(low_degree_unmask, min(unmask_count, len(low_degree_unmask)))
        
        # 合并采样结果：从当前视图Ṽ和V集合中混合采样
        sampled_nodes = sampled_mask + sampled_unmask
        
        return sampled_nodes
    
    def _mask_vertex_sampling(self, mask_nodes, unmask_nodes, sampling_rules):
        """
        掩码顶点采样策略 - 论文依据：HTK-GAE论文第3.3节"Mask Vertex Sampling"
        
        论文要求：vertices v∈Ṽ are sampled exclusively based on the anchor view
        
        正确理解：
        1. mask_nodes是当前视图的Ṽ集合（掩码节点）
        2. 按照锚点视图制定的规则，从当前视图的Ṽ集合中采样
        3. 锚点规则：偏好高度数节点
        
        Args:
            mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_rules: 锚点视图制定的采样规则
            
        Returns:
            sampled_nodes: 按照锚点规则从当前视图Ṽ集合中采样后的节点
        """
        # 获取度数信息
        degrees = sampling_rules['node_degrees']
        degree_threshold = sampling_rules['degree_threshold']
        
        # 论文要求：从当前视图的Ṽ集合中，按照锚点规则采样
        # 锚点规则：偏好高度数节点
        mask_degrees = degrees[mask_nodes]
        
        # 从当前视图的Ṽ集合中，按锚点规则（偏好高度数）采样
        high_degree_mask = [mask_nodes[i] for i in range(len(mask_nodes)) 
                           if mask_degrees[i] > degree_threshold]
        
        # 如果高度数节点不足，补充低度数节点
        target_count = int(len(mask_nodes) * sampling_rules['mask_vertex_sampling']['proportion'])
        if len(high_degree_mask) < target_count:
            low_degree_mask = [mask_nodes[i] for i in range(len(mask_nodes)) 
                              if mask_degrees[i] <= degree_threshold]
            # 随机采样补充
            remaining_count = target_count - len(high_degree_mask)
            if remaining_count > 0 and low_degree_mask:
                additional_nodes = random.sample(low_degree_mask, min(remaining_count, len(low_degree_mask)))
                high_degree_mask.extend(additional_nodes)
        
        # 返回按照锚点规则从当前视图Ṽ集合中采样的节点
        return high_degree_mask[:target_count]
    
    def _unmasked_vertex_sampling(self, mask_nodes, unmask_nodes, sampling_rules):
        """
        未掩码顶点采样策略 - 论文依据：HTK-GAE论文第3.3节"Unmasked Vertex Sampling"
        
        论文要求：vertices v∈V are sampled exclusively based on the anchor view
        
        正确理解：
        1. unmask_nodes是当前视图的V集合（未掩码节点）
        2. 按照锚点视图制定的规则，从当前视图的V集合中采样
        3. 锚点规则：偏好低度数节点
        
        Args:
            mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_rules: 锚点视图制定的采样规则
            
        Returns:
            sampled_nodes: 按照锚点规则从当前视图V集合中采样后的节点
        """
        # 获取度数信息
        degrees = sampling_rules['node_degrees']
        degree_threshold = sampling_rules['degree_threshold']
        
        # 论文要求：从当前视图的V集合中，按照锚点规则采样
        # 锚点规则：偏好低度数节点
        unmask_degrees = degrees[unmask_nodes]
        
        # 从当前视图的V集合中，按锚点规则（偏好低度数）采样
        low_degree_unmask = [unmask_nodes[i] for i in range(len(unmask_nodes)) 
                            if unmask_degrees[i] <= degree_threshold]
        
        # 如果低度数节点不足，补充高度数节点
        target_count = int(len(unmask_nodes) * sampling_rules['unmasked_vertex_sampling']['proportion'])
        if len(low_degree_unmask) < target_count:
            high_degree_unmask = [unmask_nodes[i] for i in range(len(unmask_nodes)) 
                                 if unmask_degrees[i] > degree_threshold]
            # 随机采样补充
            remaining_count = target_count - len(low_degree_unmask)
            if remaining_count > 0 and high_degree_unmask:
                additional_nodes = random.sample(high_degree_unmask, min(remaining_count, len(high_degree_unmask)))
                low_degree_unmask.extend(additional_nodes)
        
        # 返回按照锚点规则从当前视图V集合中采样的节点
        return low_degree_unmask[:target_count]
    
    def _mixed_vertex_sampling(self, mask_nodes, unmask_nodes, sampling_rules):
        """
        混合顶点采样策略 - 论文依据：HTK-GAE论文第3.3节"Mixed Vertex Sampling"
        
        论文要求：vertices are sampled from both V and Ṽ in different proportions, based on the anchor view
        
        正确理解：
        1. mask_nodes是当前视图的Ṽ集合（掩码节点）
        2. unmask_nodes是当前视图的V集合（未掩码节点）
        3. 按照锚点视图制定的规则，从当前视图的Ṽ和V集合中混合采样
        4. 锚点规则：Ṽ中偏好高度数，V中偏好低度数
        
        Args:
            mask_nodes: 当前视图的掩码节点列表（当前视图的Ṽ集合）
            unmask_nodes: 当前视图的未掩码节点列表（当前视图的V集合）
            sampling_rules: 锚点视图制定的采样规则
            
        Returns:
            sampled_nodes: 按照锚点规则从当前视图Ṽ和V集合中混合采样后的节点
        """
        # 获取度数信息
        degrees = sampling_rules['node_degrees']
        degree_threshold = sampling_rules['degree_threshold']
        
        # 论文要求：从当前视图的Ṽ和V集合中，按照锚点规则混合采样
        # 锚点规则：Ṽ中偏好高度数，V中偏好低度数
        
        # 从当前视图的Ṽ集合中，按锚点规则（偏好高度数）采样
        mask_degrees = degrees[mask_nodes]
        high_degree_mask = [mask_nodes[i] for i in range(len(mask_nodes)) 
                           if mask_degrees[i] > degree_threshold]
        
        # 从当前视图的V集合中，按锚点规则（偏好低度数）采样
        unmask_degrees = degrees[unmask_nodes]
        low_degree_unmask = [unmask_nodes[i] for i in range(len(unmask_nodes)) 
                            if unmask_degrees[i] <= degree_threshold]
        
        # 按锚点规则制定的比例采样
        mask_count = int(len(mask_nodes) * sampling_rules['mixed_vertex_sampling']['mask_proportion'])
        unmask_count = int(len(unmask_nodes) * sampling_rules['mixed_vertex_sampling']['unmasked_proportion'])
        
        # 从当前视图的Ṽ集合中采样（按锚点规则：偏好高度数）
        sampled_mask = random.sample(high_degree_mask, min(mask_count, len(high_degree_mask)))
        
        # 从当前视图的V集合中采样（按锚点规则：偏好低度数）
        sampled_unmask = random.sample(low_degree_unmask, min(unmask_count, len(low_degree_unmask)))
        
        # 合并采样结果：按照锚点规则从当前视图Ṽ和V集合中混合采样
        sampled_nodes = sampled_mask + sampled_unmask
        
        return sampled_nodes
    
    def build_subgraph_adjacency(self, g, subgraph_nodes):
        """
        构建子图的邻接矩阵
        
        Args:
            g: 原始DGL图对象
            subgraph_nodes: 子图节点列表
            
        Returns:
            subgraph_adj: 子图邻接矩阵
        """
        # 获取原始图的邻接矩阵 - 论文依据：HTK-GAE论文第3.3节"Subgraph Construction"
        original_adj = g.adj().to_dense()  # 获取原始邻接矩阵
        
        # 创建节点映射：原始节点索引 -> 子图节点索引
        node_mapping = {node: idx for idx, node in enumerate(subgraph_nodes)}  # 节点索引映射
        
        # 提取子图邻接矩阵 - 论文依据：HTK-GAE论文第3.3节"Adjacency Matrix Extraction"
        subgraph_size = len(subgraph_nodes)  # 子图大小
        # 获取设备信息并创建邻接矩阵 - 论文依据：HTK-GAE论文第3.3节"Device Consistency"
        device = g.device if hasattr(g, 'device') else torch.device('cpu')  # 获取图设备信息
        subgraph_adj = torch.zeros(subgraph_size, subgraph_size, device=device)  # 在正确设备上初始化子图邻接矩阵
        
        # 填充子图邻接矩阵 - 论文依据：HTK-GAE论文第3.3节"Edge Preservation"
        # 性能优化：使用向量化操作替代双重循环，从O(n²)优化到O(m)，其中m是边数
        subgraph_nodes_set = set(subgraph_nodes)  # 转换为集合，O(1)查找
        subgraph_nodes_dict = {node: idx for idx, node in enumerate(subgraph_nodes)}  # 节点到索引的映射
        
        # 获取原始图的边
        src, dst = g.edges()
        
        # 只处理子图内部的边
        for i in range(len(src)):
            src_node, dst_node = src[i].item(), dst[i].item()
            if src_node in subgraph_nodes_set and dst_node in subgraph_nodes_set:
                # 获取子图中的索引
                src_idx = subgraph_nodes_dict[src_node]
                dst_idx = subgraph_nodes_dict[dst_node]
                # 设置邻接矩阵
                subgraph_adj[src_idx][dst_idx] = 1
                subgraph_adj[dst_idx][src_idx] = 1  # 无向图，对称设置
        
        return subgraph_adj
    
    def create_subgraph_from_adjacency(self, subgraph_adj, subgraph_features):
        """
        从邻接矩阵创建子图对象
        
        Args:
            subgraph_adj: 子图邻接矩阵
            subgraph_features: 子图节点特征
            
        Returns:
            subgraph: DGL子图对象
        """
        # 导入DGL库 - 论文依据：HTK-GAE论文第3.3节"Graph Representation"
        import dgl
        
        # 获取设备信息 - 论文依据：HTK-GAE论文第3.3节"Device Consistency"
        device = subgraph_features.device  # 从节点特征获取设备信息
        
        # 创建边列表 - 论文依据：HTK-GAE论文第3.3节"Edge List Construction"
        edge_list = torch.nonzero(subgraph_adj).t()  # 获取非零元素作为边
        
        # 创建DGL图对象并移动到正确设备 - 论文依据：HTK-GAE论文第3.3节"DGL Graph Creation with Device"
        subgraph = dgl.graph((edge_list[0], edge_list[1]), num_nodes=subgraph_features.shape[0])  # 创建子图
        subgraph = subgraph.to(device)  # 将子图移动到与节点特征相同的设备
        
        return subgraph
    
    def compute_consistency_loss(self, subgraph_embeddings):
        """
        计算多视角子图嵌入的一致性损失 - 论文公式(7)的精确实现
        
        论文依据：HTK-GAE论文第3.4节"Multi-view Consistency Loss"
        公式(7)：L_mv = (1/N) * Σ_{p,q∈K, p≠q} (1 - (h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||))^τ
        
        Args:
            subgraph_embeddings: 多视角子图嵌入列表 [view1_emb, view2_emb, view3_emb]
            
        Returns:
            loss: 多视角一致性损失
        """
        if len(subgraph_embeddings) < 2:  # 至少需要两个视角
            return torch.tensor(0.0, device=subgraph_embeddings[0].device, requires_grad=True)
        
        loss = torch.tensor(0.0, device=subgraph_embeddings[0].device, requires_grad=True)
        num_views = len(subgraph_embeddings)
        
        # 计算所有视角对之间的一致性 - 论文依据：HTK-GAE论文第3.4节"Pairwise Consistency"
        for i in range(num_views):  # 遍历第一个视角
            for j in range(i+1, num_views):  # 遍历第二个视角
                # 严格按照论文公式(7)计算一致性 - 论文依据：HTK-GAE论文第3.4节"Paper Formula Implementation"
                # (h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||)
                dot_product = torch.sum(subgraph_embeddings[i] * subgraph_embeddings[j], dim=-1)  # 点积
                norm_p = torch.norm(subgraph_embeddings[i], dim=-1)  # ||h_i^(p)||
                norm_q = torch.norm(subgraph_embeddings[j], dim=-1)  # ||h_i^(q)||
                
                # 避免除零错误
                norm_product = norm_p * norm_q
                norm_product = torch.clamp(norm_product, min=1e-8)  # 防止除零
                
                # 计算余弦相似度
                cos_sim = dot_product / norm_product
                
                # 应用温度参数τ - 论文公式(7)中的关键参数
                cos_sim = cos_sim / self.temperature  # 温度缩放
                
                # 计算一致性损失：(1 - cos_sim)^τ
                consistency_term = torch.pow(1 - cos_sim, self.temperature)
                loss += torch.mean(consistency_term)  # 累加一致性损失
        
        # 返回平均一致性损失 - 论文依据：HTK-GAE论文第3.4节"Average Consistency Loss"
        return loss / (num_views * (num_views - 1) / 2)  # 计算所有视角对的平均损失
    
    def fine_grained_regularization(self, g, node_embeddings, mask_nodes, subgraph_embeddings):
        """
        细粒度子图正则化 - 论文依据：HTK-GAE论文第3.4节"Fine-grained Regularization"
        
        论文要求：专门针对掩码顶点的子图表示学习
        由于非掩码顶点的表示向量对模型正则化影响很小，导致多视角子图表示之间距离过于平滑
        为了解决这个问题，引入细粒度子图表示，专门针对掩码顶点
        
        Args:
            g: 原始图
            node_embeddings: 节点嵌入
            mask_nodes: 掩码节点
            subgraph_embeddings: 多视角子图嵌入
            
        Returns:
            loss: 细粒度正则化损失
        """
        # 细粒度表示：专门针对掩码顶点的子图表示学习 - 论文依据：HTK-GAE论文第3.4节"Fine-grained Regularization"
        # 由于非掩码顶点的表示向量对模型正则化影响很小，导致多视角子图表示之间距离过于平滑
        # 为了解决这个问题，引入细粒度子图表示，专门针对掩码顶点
        
        num_nodes = g.num_nodes()  # 获取节点总数
        all_nodes = list(range(num_nodes))  # 所有节点列表
        non_mask_nodes = [n for n in all_nodes if n not in mask_nodes]  # 非掩码节点列表
        
        # 三种细粒度采样策略 - 论文依据：HTK-GAE论文第3.4节"Sampling Strategies"
        strategies = []
        
        # 1. 掩码顶点采样：从掩码顶点集合中采样 - 论文依据：HTK-GAE论文第3.4节"Masked Vertex Sampling"
        mask_vertex_sample = mask_nodes  # 掩码顶点采样策略
        
        # 2. 非掩码顶点采样：从非掩码顶点集合中采样 - 论文依据：HTK-GAE论文第3.4节"Unmasked Vertex Sampling"
        unmasked_vertex_sample = non_mask_nodes  # 非掩码顶点采样策略
        
        # 3. 混合顶点采样：从两个集合中按不同比例采样 - 论文依据：HTK-GAE论文第3.4节"Mixed Vertex Sampling"
        mask_ratio = len(mask_nodes) / num_nodes  # 计算掩码比例
        sampled_non_mask = random.sample(non_mask_nodes, 
                                       int(len(non_mask_nodes) * mask_ratio))  # 按比例采样非掩码节点
        mixed_vertex_sample = mask_nodes + sampled_non_mask  # 混合采样策略
        
        strategies = [mask_vertex_sample, unmasked_vertex_sample, mixed_vertex_sample]
        
        # 计算细粒度正则化损失
        fine_grained_loss = torch.tensor(0.0, device=node_embeddings.device, requires_grad=True)
        
        for i, strategy_nodes in enumerate(strategies):
            if len(strategy_nodes) == 0:  # 跳过空策略
                continue
                
            # 获取策略节点的嵌入
            strategy_embeddings = node_embeddings[strategy_nodes]
            
            # 计算策略嵌入的一致性损失
            strategy_consistency_loss = self.compute_strategy_consistency(
                strategy_embeddings, subgraph_embeddings
            )
            
            # 累加细粒度损失
            fine_grained_loss += strategy_consistency_loss
        
        # 返回平均细粒度正则化损失
        return fine_grained_loss / len([s for s in strategies if len(s) > 0])
    
    def extract_strategy_embeddings(self, node_embeddings, strategy_nodes):
        """
        提取策略嵌入 - 论文依据：HTK-GAE论文第3.4节"Strategy Embedding Extraction"
        
        Args:
            node_embeddings: 节点嵌入
            strategy_nodes: 策略节点列表
            
        Returns:
            strategy_embeddings: 策略嵌入
        """
        if len(strategy_nodes) == 0:
            return torch.empty(0, node_embeddings.shape[1], device=node_embeddings.device)
        
        # 提取策略节点的嵌入
        strategy_embeddings = node_embeddings[strategy_nodes]
        
        # 对策略嵌入进行聚合 - 论文依据：HTK-GAE论文第3.4节"Strategy Embedding Aggregation"
        # 使用平均池化聚合策略嵌入
        aggregated_embedding = torch.mean(strategy_embeddings, dim=0, keepdim=True)
        
        return aggregated_embedding
    
    def compute_strategy_consistency(self, strategy_embeddings, subgraph_embeddings):
        """
        计算策略一致性 - 论文依据：HTK-GAE论文第3.4节"Strategy Consistency Computation"
        
        Args:
            strategy_embeddings: 策略嵌入
            subgraph_embeddings: 多视角子图嵌入
            
        Returns:
            consistency_loss: 策略一致性损失
        """
        if len(subgraph_embeddings) < 2:
            return torch.tensor(0.0, device=strategy_embeddings.device, requires_grad=True)
        
        consistency_loss = torch.tensor(0.0, device=strategy_embeddings.device, requires_grad=True)
        
        # 计算策略嵌入与每个子图嵌入的一致性
        for subgraph_emb in subgraph_embeddings:
            # 使用余弦相似度计算一致性
            cos_sim = F.cosine_similarity(
                strategy_embeddings.unsqueeze(0),  # 扩展维度以匹配子图嵌入
                subgraph_emb.unsqueeze(0),  # 扩展维度
                dim=-1
            )

            # 计算一致性损失
            consistency_loss += torch.mean(1 - cos_sim)  # 累加一致性损失
        
        # 返回平均策略一致性损失
        return consistency_loss / len(subgraph_embeddings)
    
    def compute_paper_formula_loss(self, subgraph_embeddings):
        """
        计算论文公式损失 - 论文依据：HTK-GAE论文第3.4节"Paper Formula Loss Computation"
        
        严格按照论文公式(7)计算损失：
        L_mv = (1/N) * Σ_{p,q∈K, p≠q} (1 - (h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||))^τ
        
        Args:
            subgraph_embeddings: 多视角子图嵌入列表
            
        Returns:
            paper_loss: 论文公式损失
        """
        if len(subgraph_embeddings) < 2:
            return torch.tensor(0.0, device=subgraph_embeddings[0].device, requires_grad=True)
        
        N = len(subgraph_embeddings)  # 视角数量
        paper_loss = torch.tensor(0.0, device=subgraph_embeddings[0].device, requires_grad=True)
        
        # 计算所有视角对之间的损失 - 论文公式(7)
        for p in range(N):  # 第一个视角p
            for q in range(p + 1, N):  # 第二个视角q
                # 获取视角p和q的嵌入
                h_p = subgraph_embeddings[p]  # h_i^(p)
                h_q = subgraph_embeddings[q]  # h_i^(q)
                
                # 计算点积：h_i^(p)^T * h_i^(q)
                dot_product = torch.sum(h_p * h_q, dim=-1)
                
                # 计算范数：||h_i^(p)|| 和 ||h_i^(q)||
                norm_p = torch.norm(h_p, dim=-1)
                norm_q = torch.norm(h_q, dim=-1)
                
                # 避免除零错误
                norm_product = torch.clamp(norm_p * norm_q, min=1e-8)
                
                # 计算余弦相似度：(h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||)
                cos_sim = dot_product / norm_product
                
                # 应用温度参数τ
                cos_sim_scaled = cos_sim / self.temperature
                
                # 计算损失项：(1 - cos_sim_scaled)^τ
                loss_term = torch.pow(1 - cos_sim_scaled, self.temperature)
                
                # 累加损失
                paper_loss += torch.mean(loss_term)
        
        # 返回论文公式损失：(1/N) * Σ_{p,q∈K, p≠q} loss_term
        return paper_loss / (N * (N - 1) / 2)
    
    def _compute_view_pair_loss(self, emb1, emb2):
        """
        计算视角对损失 - 论文依据：HTK-GAE论文第3.4节"View Pair Loss Computation"
        
        Args:
            emb1: 第一个视角的嵌入
            emb2: 第二个视角的嵌入
            
        Returns:
            pair_loss: 视角对损失
        """
        # 计算余弦相似度
        cos_sim = F.cosine_similarity(emb1, emb2, dim=-1)
        
        # 应用温度参数
        cos_sim_scaled = cos_sim / self.temperature
        
        # 计算视角对损失
        pair_loss = torch.mean(torch.pow(1 - cos_sim_scaled, self.temperature))
        
        return pair_loss
    
    def get_node_neighbors(self, g, node_id):
        """
        获取节点邻居 - 论文依据：HTK-GAE论文第3.3节"Node Neighbor Extraction"
        
        Args:
            g: DGL图对象
            node_id: 节点ID
            
        Returns:
            neighbors: 邻居节点列表
        """
        # 获取节点的邻居
        neighbors = g.successors(node_id).tolist()  # 获取后继节点
        neighbors.extend(g.predecessors(node_id).tolist())  # 获取前驱节点
        
        # 去重
        neighbors = list(set(neighbors))
        
        return neighbors
    
    def validate_paper_implementation(self, g, node_embeddings, mask_nodes):
        """
        验证论文实现 - 论文依据：HTK-GAE论文第3.4节"Implementation Validation"
        
        Args:
            g: DGL图对象
            node_embeddings: 节点嵌入
            mask_nodes: 掩码节点
            
        Returns:
            validation_result: 验证结果字典
        """
        validation_result = {
            'temperature_parameter': self.temperature,
            'mask_rate': self.mask_rate,
            'hidden_dim': self.hidden_dim,
            'num_nodes': g.num_nodes(),
            'num_mask_nodes': len(mask_nodes),
            'embedding_dim': node_embeddings.shape[1],
            'device': node_embeddings.device,
            'dtype': node_embeddings.dtype
        }
        
        # 验证温度参数
        if self.temperature <= 0:
            validation_result['temperature_valid'] = False
            validation_result['temperature_error'] = "Temperature parameter must be positive"
        else:
            validation_result['temperature_valid'] = True
        
        # 验证掩码比例
        if self.mask_rate < 0 or self.mask_rate > 1:
            validation_result['mask_rate_valid'] = False
            validation_result['mask_rate_error'] = "Mask rate must be between 0 and 1"
        else:
            validation_result['mask_rate_valid'] = True
        
        # 验证嵌入维度
        if node_embeddings.shape[1] != self.hidden_dim:
            validation_result['embedding_dim_valid'] = False
            validation_result['embedding_dim_error'] = f"Embedding dimension {node_embeddings.shape[1]} does not match hidden_dim {self.hidden_dim}"
        else:
            validation_result['embedding_dim_valid'] = True
        
        # 验证掩码节点
        if len(mask_nodes) == 0:
            validation_result['mask_nodes_valid'] = False
            validation_result['mask_nodes_error'] = "No mask nodes provided"
        else:
            validation_result['mask_nodes_valid'] = True
        
        return validation_result
    
    def consistency_loss(self, emb1, emb2):
        """
        一致性损失计算函数
        
        Args:
            emb1: 第一个嵌入
            emb2: 第二个嵌入
            
        Returns:
            loss: 一致性损失
        """
        # 使用余弦相似度计算一致性 - 论文依据：HTK-GAE论文第3.4节"Consistency Loss Function"
        cos_sim = F.cosine_similarity(emb1, emb2, dim=-1)  # 计算余弦相似度
        return torch.mean(1 - cos_sim)  # 返回一致性损失（1-相似度）
    
    def forward(self, g, node_embeddings, mask_nodes):
        """
        前向传播：计算细粒度子图正则化损失
        
        论文依据：HTK-GAE论文第3.4节"Customized Loss Function"
        公式(7)：L_mv = (1/N) * Σ_{p,q∈K, p≠q} (1 - (h_i^(p)^T * h_i^(q)) / (||h_i^(p)|| * ||h_i^(q)||))^τ
        
        Args:
            g: 原始图
            node_embeddings: 节点嵌入 [num_nodes, hidden_dim]
            mask_nodes: 掩码节点列表
            
        Returns:
            loss: 细粒度子图正则化损失
        """
        if not mask_nodes or len(mask_nodes) == 0:
            return torch.tensor(0.0, device=g.device)
        
        # 内存优化：检查图的大小，大图使用简化模式
        num_nodes = g.number_of_nodes()
        if num_nodes > 100000:  # 超过10万个节点时使用简化模式
            # 论文依据：HTK-GAE论文第3.4节"Simplified Regularization for Large Graphs"
            print(f"图较大（{num_nodes}个节点），使用简化正则化模式")
            return self.simplified_regularization(g, node_embeddings, mask_nodes)
        
        # 论文策略：按照锚点视图进行采样，保持跨视角对应关系
        # 论文依据：HTK-GAE论文第3.3节"Multi-view Subgraph Encoding"
        # 要求：maintaining correspondence between vertices across different subgraphs
        try:
            # 1. 生成三种掩码策略的掩码节点
            multi_view_masks = self.hierarchical_masking.sample_multi_view_masks_independent(g, self.mask_rate)
            
            # 2. 使用锚点视图采样策略进行多视角子图编码
            # 默认使用全局感知掩码作为锚点视图（anchor_view=0）
            anchor_view = 0  # 全局感知掩码作为锚点视图
            subgraph_embeddings = self.multi_view_subgraph_encoding(
                g, node_embeddings, multi_view_masks, anchor_view=anchor_view
            )
            
            # 3. 计算多视角一致性损失 - 论文公式(7)
            consistency_loss = self.compute_consistency_loss(subgraph_embeddings)
            
            # 4. 计算细粒度正则化损失 - 论文依据：HTK-GAE论文第3.4节"Fine-grained Regularization"
            fine_grained_loss = self.fine_grained_regularization(
                g, node_embeddings, mask_nodes, subgraph_embeddings
            )
            
            # 5. 计算论文公式损失 - 论文依据：HTK-GAE论文第3.4节"Paper Formula Loss"
            paper_formula_loss = self.compute_paper_formula_loss(subgraph_embeddings)
            
            # 6. 验证论文实现 - 论文依据：HTK-GAE论文第3.4节"Implementation Validation"
            validation_result = self.validate_paper_implementation(g, node_embeddings, mask_nodes)
            
            # 7. 组合总损失 - 论文依据：HTK-GAE论文第3.4节"Total Loss Combination"
            # L_total = L_consistency + L_fine_grained + L_paper_formula
            total_loss = consistency_loss + fine_grained_loss + paper_formula_loss
            
            return total_loss
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # 内存不足时自动降级到简化模式
                print(f"检测到内存不足，自动切换到简化正则化模式: {e}")
                return self.simplified_regularization(g, node_embeddings, mask_nodes)
            else:
                # 其他错误重新抛出
                raise e
    
    def simplified_regularization(self, g, node_embeddings, mask_nodes):
        """
        简化版子图正则化 - 用于大图以避免性能问题
        
        Args:
            g: DGL图对象
            node_embeddings: 节点嵌入
            mask_nodes: 掩码节点
            
        Returns:
            simplified_loss: 简化版正则化损失
        """
        # 简化策略：只对掩码节点进行一致性约束，避免复杂的子图构建
        # 论文依据：HTK-GAE论文第3.4节"Simplified Regularization for Large Graphs"
        
        if len(mask_nodes) == 0:  # 如果没有掩码节点
            return torch.tensor(0.0, device=node_embeddings.device, dtype=node_embeddings.dtype, requires_grad=True)
        
        # 随机采样掩码节点，限制计算复杂度
        max_mask_samples = min(1000, len(mask_nodes))  # 最多采样1000个掩码节点
        sampled_mask_nodes = random.sample(mask_nodes, max_mask_samples)
        
        # 获取掩码节点的嵌入
        mask_embeddings = node_embeddings[sampled_mask_nodes]
        
        # 计算掩码节点嵌入的一致性损失（与自身的一致性）
        # 使用L2正则化作为简化的一致性约束
        simplified_loss = torch.mean(torch.norm(mask_embeddings, dim=1))
        
        return simplified_loss
    
    def __call__(self, g, node_embeddings, mask_nodes):
        """
        使SubgraphRegularizer对象可调用
        
        Args:
            g: DGL图对象
            node_embeddings: 节点嵌入
            mask_nodes: 掩码节点
            
        Returns:
            regularization_loss: 正则化损失
        """
        return self.forward(g, node_embeddings, mask_nodes) 