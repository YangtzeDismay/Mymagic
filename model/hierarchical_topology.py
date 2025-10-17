import torch
import torch.nn.functional as F
import random
from typing import List, Dict, Tuple
import numpy as np

class HierarchicalTopologyMasking:
    """
    层次化拓扑掩码模块
    
    实现HTK-GAE论文中的三种掩码策略：
    1. Global-aware masking: 全局感知掩码
    2. Local-aware masking: 局部感知掩码  
    3. Element-aware masking: 元素感知掩码
    """
    
    def __init__(self, mask_rate=0.5, mask_view=3, pre_generation=True):
        """
        初始化层次化拓扑掩码模块
        
        Args:
            mask_rate: 掩码比例
            mask_view: 多视角数量
            pre_generation: 是否预生成掩码
        """
        self.mask_rate = mask_rate
        self.mask_view = mask_view
        self.pre_generation = pre_generation
        
    def graph_coloring(self, g) -> List[int]:
        """
        图着色算法实现 - 使用分批处理避免内存溢出
        
        Args:
            g: DGL图对象
            
        Returns:
            colors: 每个节点的颜色分配
        """
        num_nodes = g.num_nodes()
        colors = [-1] * num_nodes
        
        # 检查图的大小，如果太大则分批处理
        if num_nodes > 5000:  # 如果节点数超过5000，分批处理
            print(f"图较大（{num_nodes}个节点），使用分批图着色策略")
            return self._batch_graph_coloring(g, colors)
        
        # 对于较小的图，使用原来的逻辑
        try:
            # 获取邻接矩阵
            adj_matrix = g.adj().to_dense()
            
            # 贪心着色算法
            for node in range(num_nodes):
                # 找到可用的最小颜色
                used_colors = set()
                for neighbor in range(num_nodes):
                    if adj_matrix[node][neighbor] == 1 and colors[neighbor] != -1:
                        used_colors.add(colors[neighbor])
                
                # 分配最小可用颜色
                color = 0
                while color in used_colors:
                    color += 1
                colors[node] = color
                
        except RuntimeError as e:
            if "can't allocate memory" in str(e):
                print(f"内存不足，切换到分批处理: {e}")
                return self._batch_graph_coloring(g, colors)
            else:
                raise e
            
        return colors
    
    def _batch_graph_coloring(self, g, colors):
        """
        分批图着色算法 - 避免内存溢出
        
        Args:
            g: DGL图对象
            colors: 颜色数组
            
        Returns:
            colors: 更新后的颜色数组
        """
        num_nodes = g.num_nodes()
        batch_size = 1000  # 每批处理1000个节点
        
        # 分批处理节点
        for start_idx in range(0, num_nodes, batch_size):
            end_idx = min(start_idx + batch_size, num_nodes)
            
            # 为当前批次的节点着色
            for node in range(start_idx, end_idx):
                # 找到可用的最小颜色
                used_colors = set()
                
                # 获取当前节点的邻居
                neighbors = g.successors(node)
                if len(neighbors) > 0:
                    # 检查邻居的颜色
                    for neighbor in neighbors:
                        neighbor_idx = neighbor.item()
                        if colors[neighbor_idx] != -1:
                            used_colors.add(colors[neighbor_idx])
                
                # 分配最小可用颜色
                color = 0
                while color in used_colors:
                    color += 1
                colors[node] = color
                
        return colors
    
    def global_aware_mask(self, g, mask_rate) -> List[int]:
        """
        全局感知掩码 - 使用图着色算法
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        # 实现图着色算法
        colors = self.graph_coloring(g)
        
        # 统计颜色数量
        unique_colors = list(set(colors))
        num_colors = len(unique_colors)
        
        # 计算需要掩码的节点数量
        num_nodes = g.num_nodes()
        num_mask = int(mask_rate * num_nodes)
        
        # 按颜色分组节点
        color_groups = {}
        for i, color in enumerate(colors):
            if color not in color_groups:
                color_groups[color] = []
            color_groups[color].append(i)
        
        # 按颜色组大小排序，优先选择较小的颜色组
        sorted_colors = sorted(color_groups.keys(), key=lambda c: len(color_groups[c]))
        
        # 选择颜色组直到达到目标掩码数量
        mask_nodes = []
        for color in sorted_colors:
            if len(mask_nodes) + len(color_groups[color]) <= num_mask:
                mask_nodes.extend(color_groups[color])
            else:
                # 如果添加整个颜色组会超过目标，则部分添加
                remaining = num_mask - len(mask_nodes)
                mask_nodes.extend(color_groups[color][:remaining])
                break
        
        return mask_nodes
    
    def local_aware_mask(self, g, mask_rate) -> List[int]:
        """
        局部感知掩码 - 基于相邻顶点相似性
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        num_nodes = g.num_nodes()
        num_mask = int(mask_rate * num_nodes)
        
        # 检查图的大小，如果太大则分批处理
        if num_nodes > 5000:
            print(f"图较大（{num_nodes}个节点），使用分批局部掩码策略")
            return self._batch_local_aware_mask(g, mask_rate)
        
        try:
            # 计算顶点对之间的共同邻居数
            adj_matrix = g.adj().to_dense()
            similarity_matrix = torch.mm(adj_matrix, adj_matrix.t())
            
            # 选择相似度最高的顶点对进行掩码
            # 注意：这里需要避免对角线元素（自相似性）
            similarity_matrix.fill_diagonal_(0)
            
            # 选择相似度最高的节点
            _, indices = torch.topk(similarity_matrix.sum(dim=1), num_mask)
            mask_nodes = indices.tolist()
            
        except RuntimeError as e:
            if "can't allocate memory" in str(e):
                print(f"内存不足，切换到分批处理: {e}")
                return self._batch_local_aware_mask(g, mask_rate)
            else:
                raise e
        
        return mask_nodes
    
    def _batch_local_aware_mask(self, g, mask_rate):
        """
        分批局部感知掩码 - 避免内存溢出
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        num_nodes = g.num_nodes()
        num_mask = int(mask_rate * num_nodes)
        batch_size = 1000
        
        # 计算每个节点的度作为相似性指标
        node_scores = torch.zeros(num_nodes)
        
        # 分批计算节点相似性分数
        for start_idx in range(0, num_nodes, batch_size):
            end_idx = min(start_idx + batch_size, num_nodes)
            
            # 计算当前批次节点的度
            for node in range(start_idx, end_idx):
                # 获取节点的邻居数量
                neighbors = g.successors(node)
                node_scores[node] = len(neighbors)
        
        # 选择分数最高的节点
        _, indices = torch.topk(node_scores, num_mask)
        mask_nodes = indices.tolist()
        
        return mask_nodes
    
    def element_aware_mask(self, g, mask_rate) -> List[int]:
        """
        元素感知掩码 - 基于顶点度数
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        degrees = g.in_degrees()
        
        # 优先掩码度数较低的顶点（边缘顶点）
        sorted_indices = torch.argsort(degrees)
        num_mask = int(mask_rate * g.num_nodes())
        
        return sorted_indices[:num_mask].tolist()
    
    def generate_hierarchical_masks(self, g, num_masks) -> Dict[str, List[List[int]]]:
        """
        生成层次化掩码
        
        Args:
            g: DGL图对象
            num_masks: 生成掩码的数量
            
        Returns:
            masks: 包含三种类型掩码的字典
        """
        masks = {
            'global': [],
            'local': [],
            'element': []
        }
        
        for _ in range(num_masks):
            masks['global'].append(self.global_aware_mask(g, self.mask_rate))
            masks['local'].append(self.local_aware_mask(g, self.mask_rate))
            masks['element'].append(self.element_aware_mask(g, self.mask_rate))
            
        return masks
    
    def sample_mask_strategy(self, g) -> List[int]:
        """
        根据论文算法1采样掩码策略（替代原有的随机掩码）
        
        论文依据：HTK-GAE论文第3.3节"Multi-view Subgraph Encoding"
        要求：maintaining correspondence between vertices across different subgraphs
        
        Args:
            g: DGL图对象
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        # 论文策略：使用全局感知掩码作为锚点视角
        # 这样可以确保不同视角下子图节点保持对应关系
        return self.global_aware_mask(g, self.mask_rate)
    
    def sample_multi_view_masks_independent(self, g, mask_rate=None) -> Dict[int, List[int]]:
        """
        独立生成多视角掩码 - 论文第3.2节"Three-level Masking Strategy"
        
        论文要求：三种掩码策略各自提供不同的拓扑视角，完全独立生成
        策略：每种策略基于不同的拓扑特征，不再基于锚点视角
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例，如果为None则使用self.mask_rate（默认0.5）
            
        Returns:
            masks: 多视角掩码字典 {view_type: mask_nodes}
        """
        # 如果没有指定mask_rate，使用类实例的默认值
        if mask_rate is None:
            mask_rate = self.mask_rate  # 使用self.mask_rate（默认0.5）
        
        # 论文策略：三种掩码策略完全独立，各自基于不同的拓扑特征
        # 每种策略都提供独特的图结构视角，不再基于锚点视角
        
        # ========== 策略1：全局感知掩码 ==========
        # 基于全局图结构特征选择掩码节点
        # 考虑：PageRank值、中心性、全局重要性等
        global_mask = self.global_aware_mask(g, mask_rate)
        
        # ========== 策略2：局部感知掩码 ==========  
        # 基于局部邻域结构特征选择掩码节点
        # 考虑：聚类系数、局部密度、邻域模式等
        local_mask = self.local_aware_mask(g, mask_rate)
        
        # ========== 策略3：元素感知掩码 ==========
        # 基于节点自身属性特征选择掩码节点
        # 考虑：度数、特征值、个体属性等
        element_mask = self.element_aware_mask(g, mask_rate)
        
        # 返回三种完全独立的掩码策略
        # 每种策略都基于不同的拓扑特征，提供独特的视角
        return {
            0: global_mask,      # 全局感知掩码
            1: local_mask,       # 局部感知掩码
            2: element_mask      # 元素感知掩码
        }
        """
        独立生成多视角掩码 - 论文第3.2节"Three-level Masking Strategy"
        
        论文要求：三种掩码策略各自提供不同的拓扑视角，完全独立生成
        策略：每种策略基于不同的拓扑特征，不再基于锚点视角
        
        Args:
            g: DGL图对象
            mask_rate: 掩码比例
            
        Returns:
            masks: 多视角掩码字典 {view_type: mask_nodes}
        """
        # 论文策略：三种掩码策略完全独立，各自基于不同的拓扑特征
        # 每种策略都提供独特的图结构视角，不再基于锚点视角
        
        # ========== 策略1：全局感知掩码 ==========
        # 基于全局图结构特征选择掩码节点
        # 考虑：PageRank值、中心性、全局重要性等
        global_mask = self.global_aware_mask(g, mask_rate)
        
        # ========== 策略2：局部感知掩码 ==========  
        # 基于局部邻域结构特征选择掩码节点
        # 考虑：聚类系数、局部密度、邻域模式等
        local_mask = self.local_aware_mask(g, mask_rate)
        
        # ========== 策略3：元素感知掩码 ==========
        # 基于节点自身属性特征选择掩码节点
        # 考虑：度数、特征值、个体属性等
        element_mask = self.element_aware_mask(g, mask_rate)
        
        # 返回三种完全独立的掩码策略
        # 每种策略都基于不同的拓扑特征，提供独特的视角
        return {
            0: global_mask,      # 全局感知掩码
            1: local_mask,       # 局部感知掩码
            2: element_mask      # 元素感知掩码
        }
    
    def sample_multi_view_masks(self, g, anchor_view=0) -> Dict[int, List[int]]:
        """
        兼容性函数 - 保持向后兼容性
        
        注意：此函数已被 sample_multi_view_masks_independent 替代
        建议使用 sample_multi_view_masks_independent 函数
        
        Args:
            g: DGL图对象
            anchor_view: 保留参数以兼容现有代码，但不再使用
            
        Returns:
            masks: 多视角掩码字典 {view_type: mask_nodes}
        """
        # 调用新的独立掩码生成函数
        return self.sample_multi_view_masks_independent(g, self.mask_rate)
    
    def _generate_global_aware_mask_independent(self, g, mask_size):
        """
        独立生成全局感知掩码
        
        论文依据：HTK-GAE论文第3.2节"Global-aware Masking Strategy"
        """
        num_nodes = g.number_of_nodes()
        
        # 使用图着色算法进行掩码
        # 获取邻接矩阵
        adj_matrix = g.adj().to_dense()
        
        # 简化的图着色算法：贪心着色
        colors = self._greedy_graph_coloring(adj_matrix)
        
        # 统计颜色数量
        unique_colors = set(colors.tolist())
        num_colors = len(unique_colors)
        
        # 选择一半的颜色作为掩码
        mask_colors = list(unique_colors)[:num_colors // 2]
        
        # 根据颜色选择掩码节点
        mask_nodes = []
        for i in range(num_nodes):
            if colors[i] in mask_colors:
                mask_nodes.append(i)
        
        # 如果掩码节点数量不够，随机补充
        if len(mask_nodes) < mask_size:
            remaining_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
            additional_nodes = np.random.choice(remaining_nodes, 
                                             size=min(mask_size - len(mask_nodes), len(remaining_nodes)), 
                                             replace=False)
            mask_nodes.extend(additional_nodes.tolist())
        
        # 如果掩码节点数量过多，随机减少
        if len(mask_nodes) > mask_size:
            mask_nodes = np.random.choice(mask_nodes, size=mask_size, replace=False).tolist()
        
        return mask_nodes
    
    def _generate_local_aware_mask_independent(self, g, mask_size):
        """
        独立生成局部感知掩码
        
        论文依据：HTK-GAE论文第3.2节"Local-aware Masking Strategy"
        """
        num_nodes = g.number_of_nodes()
        
        # 计算所有顶点对之间的共同邻居数量
        common_neighbors_matrix = self._compute_common_neighbors_matrix(g)
        
        # 选择共同邻居数量最多的顶点对进行掩码
        # 这样可以最小化冗余信息
        vertex_pairs = []
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                common_count = common_neighbors_matrix[i][j]
                vertex_pairs.append((i, j, common_count))
        
        # 按共同邻居数量排序
        vertex_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # 选择掩码节点
        mask_nodes = set()
        for i, j, _ in vertex_pairs:
            if len(mask_nodes) >= mask_size:
                break
            
            # 优先选择共同邻居较多的顶点
            if i not in mask_nodes:
                mask_nodes.add(i)
            if j not in mask_nodes and len(mask_nodes) < mask_size:
                mask_nodes.add(j)
        
        # 如果掩码节点数量不够，随机补充
        if len(mask_nodes) < mask_size:
            remaining_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
            additional_nodes = np.random.choice(remaining_nodes, 
                                             size=min(mask_size - len(mask_nodes), len(remaining_nodes)), 
                                             replace=False)
            mask_nodes.update(additional_nodes.tolist())
        
        # 如果掩码节点数量过多，随机减少
        if len(mask_nodes) > mask_size:
            mask_nodes = list(np.random.choice(list(mask_nodes), size=mask_size, replace=False))
        
        return list(mask_nodes)
    
    def _generate_element_aware_mask_independent(self, g, mask_size):
        """
        独立生成元素感知掩码
        
        论文依据：HTK-GAE论文第3.2节"Element-aware Masking Strategy"
        """
        num_nodes = g.number_of_nodes()
        
        # 计算所有顶点的度数
        degrees = g.in_degrees() + g.out_degrees()
        
        # 将顶点按度数分组
        core_vertices = []      # 高度数顶点
        peripheral_vertices = [] # 低度数顶点
        
        for i in range(num_nodes):
            degree = degrees[i]
            if degree > 2:  # 度数阈值
                core_vertices.append(i)
            else:
                peripheral_vertices.append(i)
        
        # 论文发现：掩码更多低度数顶点比掩码高度数顶点更有效
        # 优先掩码低度数顶点（Peripheral vertices）
        peripheral_mask_size = int(mask_size * 0.7)  # 70%掩码低度数顶点
        core_mask_size = mask_size - peripheral_mask_size
        
        mask_nodes = []
        
        # 掩码低度数顶点
        if len(peripheral_vertices) >= peripheral_mask_size:
            peripheral_mask = np.random.choice(peripheral_vertices, 
                                            size=peripheral_mask_size, 
                                            replace=False)
            mask_nodes.extend(peripheral_mask.tolist())
        else:
            # 如果低度数顶点不够，全部掩码
            mask_nodes.extend(peripheral_vertices)
            # 从高度数顶点中补充
            remaining_size = peripheral_mask_size - len(peripheral_vertices)
            if remaining_size > 0 and len(core_vertices) > 0:
                core_supplement = np.random.choice(core_vertices, 
                                                size=min(remaining_size, len(core_vertices)), 
                                                replace=False)
                mask_nodes.extend(core_supplement.tolist())
        
        # 掩码高度数顶点
        if len(core_vertices) >= core_mask_size and len(mask_nodes) < mask_size:
            remaining_core = [v for v in core_vertices if v not in mask_nodes]
            if remaining_core:
                core_mask = np.random.choice(remaining_core, 
                                           size=min(core_mask_size, len(remaining_core)), 
                                           replace=False)
                mask_nodes.extend(core_mask.tolist())
        
        # 如果掩码节点数量不够，随机补充
        if len(mask_nodes) < mask_size:
            remaining_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
            additional_nodes = np.random.choice(remaining_nodes, 
                                             size=min(mask_size - len(mask_nodes), len(remaining_nodes)), 
                                             replace=False)
            mask_nodes.extend(additional_nodes.tolist())
        
        # 如果掩码节点数量过多，随机减少
        if len(mask_nodes) > mask_size:
            mask_nodes = np.random.choice(mask_nodes, size=mask_size, replace=False).tolist()
        
        return mask_nodes
    
    def _greedy_graph_coloring(self, adj_matrix):
        """
        贪心图着色算法
        
        Args:
            adj_matrix: 邻接矩阵
            
        Returns:
            colors: 每个顶点的颜色
        """
        num_nodes = adj_matrix.shape[0]
        colors = np.zeros(num_nodes, dtype=int)
        
        # 为每个顶点分配颜色
        for node in range(num_nodes):
            # 找到可用的最小颜色
            available_colors = set(range(num_nodes))
            for neighbor in range(num_nodes):
                if adj_matrix[node][neighbor] == 1:  # 相邻顶点
                    if colors[neighbor] in available_colors:
                        available_colors.remove(colors[neighbor])
            
            # 分配最小可用颜色
            colors[node] = min(available_colors)
        
        return colors
    
    def _compute_common_neighbors_matrix(self, g):
        """
        计算顶点对之间的共同邻居数量矩阵
        
        Args:
            g: DGL图对象
            
        Returns:
            common_neighbors_matrix: 共同邻居数量矩阵
        """
        num_nodes = g.number_of_nodes()
        common_neighbors_matrix = np.zeros((num_nodes, num_nodes))
        
        # 获取所有顶点的邻居
        all_neighbors = []
        for i in range(num_nodes):
            neighbors = self._get_node_neighbors(g, i)
            all_neighbors.append(set(neighbors))
        
        # 计算每对顶点之间的共同邻居数量
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                common_count = len(all_neighbors[i] & all_neighbors[j])
                common_neighbors_matrix[i][j] = common_count
                common_neighbors_matrix[j][i] = common_count
        
        return common_neighbors_matrix
    
    def _adjust_mask_for_correspondence(self, g, reference_mask, target_mask, strategy_type):
        """
        调整目标掩码以保持与参考掩码的对应关系
        
        论文依据：HTK-GAE论文第3.3节"Multi-view Subgraph Encoding"
        要求：maintaining correspondence between vertices across different subgraphs
        
        Args:
            g: DGL图对象
            reference_mask: 参考掩码（通常是全局感知掩码）
            target_mask: 目标掩码（需要调整的掩码）
            strategy_type: 策略类型（'local' 或 'element'）
            
        Returns:
            adjusted_mask: 调整后的掩码，保持与参考掩码的对应关系
        """
        if len(reference_mask) == 0 or len(target_mask) == 0:
            return target_mask
        
        # 计算参考掩码和目标掩码的重叠度
        overlap = set(reference_mask) & set(target_mask)
        overlap_ratio = len(overlap) / len(reference_mask)
        
        # 如果重叠度太低，需要调整目标掩码
        if overlap_ratio < 0.3:  # 重叠度阈值
            if strategy_type == 'local':
                # 局部感知策略：优先选择与参考掩码有共同邻居的节点
                adjusted_mask = self._adjust_local_mask_for_correspondence(
                    g, reference_mask, target_mask
                )
            else:  # element
                # 元素感知策略：优先选择与参考掩码度数相似的节点
                adjusted_mask = self._adjust_element_mask_for_correspondence(
                    g, reference_mask, target_mask
                )
        else:
            # 重叠度足够，直接返回目标掩码
            adjusted_mask = target_mask
        
        return adjusted_mask
    
    def _adjust_local_mask_for_correspondence(self, g, reference_mask, target_mask):
        """
        调整局部感知掩码以保持与参考掩码的对应关系
        
        论文依据：HTK-GAE论文第3.2节"Local-aware Masking Strategy"
        """
        # 计算参考掩码中每个节点的局部特征
        reference_local_features = {}
        for node in reference_mask:
            neighbors = self._get_node_neighbors(g, node)
            reference_local_features[node] = len(neighbors)
        
        # 在目标掩码中优先选择与参考掩码局部特征相似的节点
        adjusted_mask = []
        for node in target_mask:
            if node in reference_mask:
                # 如果节点在参考掩码中，直接保留
                adjusted_mask.append(node)
            else:
                # 如果节点不在参考掩码中，检查局部特征相似性
                node_neighbors = self._get_node_neighbors(g, node)
                node_local_feature = len(node_neighbors)
                
                # 找到参考掩码中局部特征最相似的节点
                most_similar = min(reference_mask, 
                                 key=lambda x: abs(reference_local_features[x] - node_local_feature))
                
                # 如果相似度足够高，则添加到调整后的掩码中
                if abs(reference_local_features[most_similar] - node_local_feature) <= 2:
                    adjusted_mask.append(node)
        
        # 确保调整后的掩码长度与目标掩码相近
        target_length = len(target_mask)
        if len(adjusted_mask) < target_length * 0.8:
            # 如果调整后的掩码太短，从目标掩码中补充
            remaining_nodes = [n for n in target_mask if n not in adjusted_mask]
            adjusted_mask.extend(remaining_nodes[:target_length - len(adjusted_mask)])
        
        return adjusted_mask[:target_length]
    
    def _adjust_element_mask_for_correspondence(self, g, reference_mask, target_mask):
        """
        调整元素感知掩码以保持与参考掩码的对应关系
        
        论文依据：HTK-GAE论文第3.2节"Element-aware Masking Strategy"
        """
        # 计算参考掩码中每个节点的度数特征
        reference_degrees = {}
        for node in reference_mask:
            degree = g.in_degrees()[node] + g.out_degrees()[node]
            reference_degrees[node] = degree
        
        # 在目标掩码中优先选择与参考掩码度数特征相似的节点
        adjusted_mask = []
        for node in target_mask:
            if node in reference_mask:
                # 如果节点在参考掩码中，直接保留
                adjusted_mask.append(node)
            else:
                # 如果节点不在参考掩码中，检查度数特征相似性
                node_degree = g.in_degrees()[node] + g.out_degrees()[node]
                
                # 找到参考掩码中度数特征最相似的节点
                most_similar = min(reference_mask, 
                                 key=lambda x: abs(reference_degrees[x] - node_degree))
                
                # 如果相似度足够高，则添加到调整后的掩码中
                if abs(reference_degrees[most_similar] - node_degree) <= 1:
                    adjusted_mask.append(node)
        
        # 确保调整后的掩码长度与目标掩码相近
        target_length = len(target_mask)
        if len(adjusted_mask) < target_length * 0.8:
            # 如果调整后的掩码太短，从目标掩码中补充
            remaining_nodes = [n for n in target_mask if n not in adjusted_mask]
            adjusted_mask.extend(remaining_nodes[:target_length - len(adjusted_mask)])
        
        return adjusted_mask[:target_length]
    
    def _apply_masking_strategy_to_anchor(self, g, anchor_mask, view_type):
        """
        基于锚点视角应用掩码策略 - 已废弃，使用新的采样规则方法
        
        注意：此方法已被新的采样规则方法替代
        新方法：_define_sampling_rules() 和 _sample_following_rules()
        
        论文依据：HTK-GAE论文第3.3节"Multi-view Subgraph Encoding"
        正确理解：锚点视图制定采样规则，而非定义掩码节点
        
        Args:
            g: DGL图对象
            anchor_mask: 锚点视角的掩码节点（已废弃）
            view_type: 目标视角类型
            
        Returns:
            mask_nodes: 应用掩码策略后的节点列表
        """
        # 警告：此方法已废弃，请使用新的采样规则方法
        print("警告：_apply_masking_strategy_to_anchor方法已废弃")
        print("请使用新的采样规则方法：_define_sampling_rules() 和 _sample_following_rules()")
        
        # 为了向后兼容，返回原始掩码
        return anchor_mask
    
    def _apply_local_masking_to_anchor(self, g, anchor_mask):
        """
        基于锚点视角应用局部感知掩码策略
        
        论文依据：HTK-GAE论文第3.2节"Local-aware Masking Strategy"
        """
        # 在锚点视角的掩码节点上应用局部感知掩码逻辑
        # 保持子图结构不变，但应用局部感知的掩码选择
        
        # 获取锚点视角掩码节点的共同邻居信息
        subgraph_mask_nodes = []
        
        # 在锚点视角的掩码节点中选择局部感知掩码节点
        for node in anchor_mask:
            # 应用局部感知策略：基于共同邻居数量
            neighbors = self._get_node_neighbors(g, node)
            if self._should_mask_by_local_strategy(g, node, neighbors, anchor_mask):
                subgraph_mask_nodes.append(node)
        
        # 返回未被掩码的锚点视角节点
        return [n for n in anchor_mask if n not in subgraph_mask_nodes]
    
    def _apply_element_masking_to_anchor(self, g, anchor_mask):
        """
        基于锚点视角应用元素感知掩码策略
        
        论文依据：HTK-GAE论文第3.2节"Element-aware Masking Strategy"
        """
        # 在锚点视角的掩码节点上应用元素感知掩码逻辑
        # 保持子图结构不变，但应用元素感知的掩码选择
        
        # 获取锚点视角掩码节点的度数信息
        subgraph_mask_nodes = []
        
        # 在锚点视角的掩码节点中选择元素感知掩码节点
        for node in anchor_mask:
            # 应用元素感知策略：基于顶点度数
            degree = g.in_degrees()[node] + g.out_degrees()[node]
            if self._should_mask_by_element_strategy(degree, anchor_mask):
                subgraph_mask_nodes.append(node)
        
        # 返回未被掩码的锚点视角节点
        return [n for n in anchor_mask if n not in subgraph_mask_nodes]
    
    def _get_node_neighbors(self, g, node):
        """
        获取节点的邻居
        
        Args:
            g: 图对象
            node: 节点索引
            
        Returns:
            neighbors: 邻居节点列表
        """
        # 获取节点的入度和出度邻居
        in_neighbors = g.predecessors(node)
        out_neighbors = g.successors(node)
        
        # 合并邻居并去重
        all_neighbors = list(set(list(in_neighbors) + list(out_neighbors)))
        return all_neighbors
    
    def _should_mask_by_local_strategy(self, g, node, neighbors, anchor_mask):
        """
        基于局部感知策略判断是否应该掩码节点
        
        论文依据：HTK-GAE论文第3.2节"Local-aware Masking Strategy"
        """
        # 局部感知策略：基于共同邻居数量
        # 如果节点与锚点视角掩码中其他节点有较多共同邻居，则更可能被掩码
        
        if len(neighbors) == 0:
            return True  # 孤立节点优先掩码
        
        # 计算与锚点视角掩码中其他节点的共同邻居数量
        common_neighbors_count = 0
        for other_node in anchor_mask:
            if other_node != node:
                other_neighbors = self._get_node_neighbors(g, other_node)
                common_count = len(set(neighbors) & set(other_neighbors))
                common_neighbors_count += common_count
        
        # 如果共同邻居数量较多，则更可能被掩码
        # 这是局部感知策略的核心：优先掩码冗余信息较多的节点
        return common_neighbors_count > len(neighbors) * 0.5
    
    def _should_mask_by_element_strategy(self, degree, anchor_mask):
        """
        基于元素感知策略判断是否应该掩码节点
        
        论文依据：HTK-GAE论文第3.2节"Element-aware Masking Strategy"
        """
        # 元素感知策略：基于顶点度数
        # 优先掩码低度数顶点（Peripheral vertices）
        
        # 论文发现：掩码更多低度数顶点比掩码高度数顶点更有效
        # 这里我们使用度数阈值来决定是否掩码
        degree_threshold = 2  # 度数阈值
        
        return degree <= degree_threshold 