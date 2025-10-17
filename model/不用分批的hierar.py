import torch
import torch.nn.functional as F
import random
from typing import List, Dict, Tuple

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
        图着色算法实现
        
        Args:
            g: DGL图对象
            
        Returns:
            colors: 每个节点的颜色分配
        """
        # 获取邻接矩阵
        adj_matrix = g.adj().to_dense()
        num_nodes = adj_matrix.shape[0]
        colors = [-1] * num_nodes
        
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
        # 计算顶点对之间的共同邻居数
        adj_matrix = g.adj().to_dense()
        similarity_matrix = torch.mm(adj_matrix, adj_matrix.t())
        
        # 选择相似度最高的顶点对进行掩码
        num_nodes = adj_matrix.shape[0]
        num_mask = int(mask_rate * num_nodes)
        
        # 获取相似度最高的顶点对
        # 注意：这里需要避免对角线元素（自相似性）
        similarity_matrix.fill_diagonal_(0)
        
        # 选择相似度最高的节点
        _, indices = torch.topk(similarity_matrix.sum(dim=1), num_mask)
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
        
        Args:
            g: DGL图对象
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        # 按论文算法1的采样策略，完全替代原有的随机掩码
        sigma = random.uniform(0, 1)
        
        if sigma < 0.2:
            return self.global_aware_mask(g, self.mask_rate)
        elif sigma > 0.7:
            return self.local_aware_mask(g, self.mask_rate)
        else:
            return self.element_aware_mask(g, self.mask_rate) 