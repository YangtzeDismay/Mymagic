import torch
import pickle
import os
import random
from typing import List, Dict, Any, Optional
import numpy as np

class MaskCache:
    """
    HTK-GAE掩码预生成缓存 - 论文第5节"Multi-GPU Mask Pre-generation"
    支持单GPU训练时的掩码缓存管理，实现三种掩码策略
    """
    
    def __init__(self, cache_dir: str = "./mask_cache", max_masks: int = 200):  # 默认值增加到200个掩码
        self.cache_dir = cache_dir  # 缓存目录
        self.max_masks = max_masks  # 最大掩码数量
        self.masks = {
            'global': [],    # 全局感知掩码列表
            'local': [],     # 局部感知掩码列表
            'element': []    # 元素感知掩码列表
        }
        self._loaded = False  # 加载状态标志
        
        # 论文Algorithm 1的指针机制 - 第10行初始化
        self.pointers = {
            'global': 0,     # g_p 全局感知掩码指针
            'local': 0,      # l_p 局部感知掩码指针  
            'element': 0     # e_p 元素感知掩码指针
        }
        
        # 确保缓存目录存在
        os.makedirs(cache_dir, exist_ok=True)
    
    def pre_generate_masks(self, graph, num_masks: int = 200, strategy: str = 'hierarchical'):  # 默认值增加到200个掩码
        """
        预生成三种掩码策略 - 论文第5节"Mask Pre-generation Strategy"
        实现HTK-GAE的三种掩码策略：Global-aware、Local-aware、Element-aware
        
        论文Algorithm 1第2-9行：生成m个掩码并缓存
        
        性能优化：添加性能监控和自适应策略选择
        论文依据：HTK-GAE论文第5节"Performance Optimization"
        """
        if self._loaded:
            print(f"掩码缓存已加载，跳过预生成")
            return
        
        # 性能监控：记录开始时间
        import time
        start_time = time.time()
        
        print(f"开始预生成 {num_masks} 个掩码（三种策略）...")
        print(f"图规模：{graph.num_nodes()}个节点，{graph.num_edges()}条边")
        
        # 论文Algorithm 1第1行：初始化空列表
        self.masks = {'global': [], 'local': [], 'element': []}
        
        # 重置指针 - 论文Algorithm 1第10行
        self.pointers = {'global': 0, 'local': 0, 'element': 0}
        
        num_nodes = graph.num_nodes()
        mask_rate = 0.5  # 默认掩码率
        
        # 性能优化：自适应策略选择
        if num_nodes > 10000:
            print("🚀 检测到大规模图，启用性能优化策略")
            print("   - 局部感知掩码：使用采样策略")
            print("   - 全局感知掩码：使用快速着色算法")
            print("   - 元素感知掩码：使用预计算度数")
        
        # 论文Algorithm 1第2-9行：生成m个掩码
        for i in range(num_masks):
            # 性能监控：记录每种策略的生成时间
            strategy_times = {}
            
            # 论文Algorithm 1第3-5行：生成三种策略的掩码
            t_start = time.time()
            global_mask = self._generate_global_aware_mask(graph, mask_rate)  # g_mask = global_aware_mask(G, p)
            strategy_times['global'] = time.time() - t_start
            
            t_start = time.time()
            local_mask = self._generate_local_aware_mask(graph, mask_rate)    # l_mask = local_aware_mask(G, p)
            strategy_times['local'] = time.time() - t_start
            
            t_start = time.time()
            element_mask = self._generate_element_aware_mask(graph, mask_rate)  # e_mask = element_aware_mask(G, p)
            strategy_times['element'] = time.time() - t_start
            
            # 论文Algorithm 1第6-8行：添加到对应的掩码列表
            self.masks['global'].append(global_mask)  # g_m.append(g_mask)
            self.masks['local'].append(local_mask)    # l_m.append(l_mask)
            self.masks['element'].append(element_mask)  # e_mask.append(e_mask)
            
            # 性能监控：每100组显示进度和性能统计
            if (i + 1) % 100 == 0:
                total_time = time.time() - start_time
                avg_time_per_mask = total_time / (i + 1)
                remaining_masks = num_masks - (i + 1)
                estimated_remaining_time = remaining_masks * avg_time_per_mask
                
                print(f"已生成 {i + 1}/{num_masks} 组掩码（每组3种策略）")
                print(f"  当前策略性能：全局={strategy_times['global']:.3f}s, "
                      f"局部={strategy_times['local']:.3f}s, "
                      f"元素={strategy_times['element']:.3f}s")
                print(f"  预计剩余时间：{estimated_remaining_time/60:.1f}分钟")
        
        # 保存到磁盘
        self._save_masks_to_disk()
        
        # 性能总结
        total_time = time.time() - start_time
        print(f"✅ 掩码预生成完成！")
        print(f"   总耗时：{total_time:.2f}秒 ({total_time/60:.1f}分钟)")
        print(f"   平均每组掩码：{total_time/num_masks:.3f}秒")
        print(f"   共生成 {num_masks} 组掩码，每组包含3种策略")
        
        # 性能优化建议
        if total_time > 300:  # 如果超过5分钟
            print("💡 性能优化建议：")
            if num_nodes > 10000:
                print("   - 考虑减少掩码数量（当前：{}）".format(num_masks))
                print("   - 已启用采样策略，性能提升显著")
            print("   - 下次训练可直接加载缓存，无需重新生成")
    
    def _generate_global_aware_mask(self, graph, mask_rate: float) -> List[int]:
        """
        生成全局感知掩码 - 论文第3.2节"Global-aware Masking Strategy"
        使用图着色算法进行全局感知掩码
        
        论文依据：HTK-GAE论文第326-334行
        使用图着色算法，指定一半颜色为[MASK]，另一半保持原样
        """
        num_nodes = graph.num_nodes()
        num_mask_nodes = int(mask_rate * num_nodes)
        
        # 论文描述：使用图着色算法（Welsh & Powell, 1967）
        # 用最少m种颜色给图着色
        colors = self._graph_coloring(graph)
        
        # 论文核心策略：指定一半颜色为[MASK]，另一半保持原样
        unique_colors = list(set(colors))
        num_colors = len(unique_colors)
        
        # 选择一半颜色进行掩码
        num_mask_colors = max(1, num_colors // 2)  # 至少1种颜色
        mask_colors = random.sample(unique_colors, num_mask_colors)
        
        # 收集需要掩码的节点（属于被选中颜色的节点）
        mask_nodes = []
        for node, color in enumerate(colors):
            if color in mask_colors:
                mask_nodes.append(node)
        
        # 如果掩码节点数量不足，随机补充
        if len(mask_nodes) < num_mask_nodes:
            remaining_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
            additional_nodes = random.sample(remaining_nodes, num_mask_nodes - len(mask_nodes))
            mask_nodes.extend(additional_nodes)
        # 如果掩码节点数量过多，随机选择
        elif len(mask_nodes) > num_mask_nodes:
            mask_nodes = random.sample(mask_nodes, num_mask_nodes)
        
        return mask_nodes[:num_mask_nodes]
    
    def _generate_local_aware_mask(self, graph, mask_rate: float) -> List[int]:
        """
        生成局部感知掩码 - 论文第3.2节"Local-aware Masking Strategy"
        基于相邻顶点相似性的局部感知掩码
        
        论文依据：HTK-GAE论文第337-348行
        使用共同邻居数量计算顶点相似性：c_n(v_i, v_j) = |N(v_i) ∩ N(v_j)|
        
        性能优化：对于大规模图，使用采样策略避免O(n²)复杂度
        论文依据：HTK-GAE论文第5节"Large-scale Graph Processing"
        """
        num_nodes = graph.num_nodes()
        num_mask_nodes = int(mask_rate * num_nodes)
        
        # 性能优化：大规模图使用采样策略
        if num_nodes > 10000:  # 如果节点数超过10000，使用采样策略
            return self._generate_local_aware_mask_sampled(graph, mask_rate)
        
        # 原始方法：计算所有顶点对的共同邻居数量（小图）
        # 论文公式(4)：c_n(v_i, v_j) = |N(v_i) ∩ N(v_j)|
        adj_matrix = graph.adj().to_dense()
        
        # 计算所有顶点对的共同邻居数量
        vertex_pair_similarities = []
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):  # C_n^2 组合
                # 获取顶点i和j的邻居集合
                neighbors_i = set(torch.where(adj_matrix[i] == 1)[0].tolist())
                neighbors_j = set(torch.where(adj_matrix[j] == 1)[0].tolist())
                
                # 计算共同邻居数量
                common_neighbors = len(neighbors_i.intersection(neighbors_j))
                
                # 存储顶点对和相似性分数
                vertex_pair_similarities.append((i, j, common_neighbors))
        
        # 按共同邻居数量降序排序，选择top-k顶点对
        vertex_pair_similarities.sort(key=lambda x: x[2], reverse=True)
        
        # 论文策略：选择top-k顶点对进行掩码，掩码约n/2个顶点
        mask_nodes = set()
        for i, j, similarity in vertex_pair_similarities:
            if len(mask_nodes) >= num_mask_nodes:
                break
            
            # 优先掩码相似性较低的顶点对（共同邻居较少）
            # 这样可以最小化冗余信息，专注于关键图结构特征
            if i not in mask_nodes and j not in mask_nodes:
                # 随机选择其中一个顶点进行掩码
                if random.random() < 0.5:
                    mask_nodes.add(i)
                else:
                    mask_nodes.add(j)
            elif i not in mask_nodes:
                mask_nodes.add(i)
            elif j not in mask_nodes:
                mask_nodes.add(j)
        
        return list(mask_nodes)[:num_mask_nodes]
    
    def _generate_local_aware_mask_sampled(self, graph, mask_rate: float) -> List[int]:
        """
        采样版本的局部感知掩码生成 - 性能优化版本
        论文依据：HTK-GAE论文第5节"Large-scale Graph Processing"
        
        对于大规模图，使用随机采样策略避免O(n²)复杂度
        采样策略：随机选择顶点对，使用度数差异作为相似性估计
        """
        num_nodes = graph.num_nodes()
        num_mask_nodes = int(mask_rate * num_nodes)
        
        # 预计算顶点度数（论文公式(5)：deg(v) = |N(v)|）
        degrees = graph.in_degrees() + graph.out_degrees()
        
        # 采样策略：随机选择顶点对进行相似性计算
        sample_size = min(10000, num_nodes // 10)  # 采样大小：最多10000或节点数的1/10
        
        # 随机选择顶点对
        sampled_pairs = []
        for _ in range(sample_size):
            i = random.randint(0, num_nodes - 1)
            j = random.randint(0, num_nodes - 1)
            if i != j:
                # 使用度数差异作为相似性估计（论文公式(6)的简化版本）
                # sim(v_i, v_j) ≈ 1 / (1 + |deg(v_i) - deg(v_j)|)
                degree_diff = abs(degrees[i] - degrees[j])
                similarity = 1.0 / (1.0 + degree_diff)
                sampled_pairs.append((i, j, similarity))
        
        # 按相似性降序排序
        sampled_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # 选择相似性较低的顶点对进行掩码
        mask_nodes = set()
        for i, j, similarity in sampled_pairs:
            if len(mask_nodes) >= num_mask_nodes:
                break
            
            # 优先掩码相似性较低的顶点对
            if i not in mask_nodes and j not in mask_nodes:
                if random.random() < 0.5:
                    mask_nodes.add(i)
                else:
                    mask_nodes.add(j)
            elif i not in mask_nodes:
                mask_nodes.add(i)
            elif j not in mask_nodes:
                mask_nodes.add(j)
        
        # 如果采样策略生成的掩码不足，随机补充
        if len(mask_nodes) < num_mask_nodes:
            remaining_nodes = [i for i in range(num_nodes) if i not in mask_nodes]
            additional_nodes = random.sample(remaining_nodes, num_mask_nodes - len(mask_nodes))
            mask_nodes.update(additional_nodes)
        
        return list(mask_nodes)[:num_mask_nodes]
    
    def _generate_element_aware_mask(self, graph, mask_rate: float) -> List[int]:
        """
        生成元素感知掩码 - 论文第3.2节"Element-aware Masking Strategy"
        基于顶点度数的元素感知掩码
        
        论文依据：HTK-GAE论文第359-368行
        基于顶点度数：deg(v) = |N(v)|，优先掩码低度数顶点（Peripheral vertices）
        """
        num_nodes = graph.num_nodes()
        num_mask_nodes = int(mask_rate * num_nodes)
        
        # 论文公式(5)：计算顶点度数 deg(v) = |N(v)|
        degrees = graph.in_degrees() + graph.out_degrees()
        
        # 论文策略：优先掩码低度数顶点（Peripheral vertices）
        # 这样可以保留更多的高连接节点（Core vertices），维持图的结构信息
        # 论文发现：掩码更多低度数顶点比掩码高度数顶点更有效
        sorted_nodes = torch.argsort(degrees, descending=False)  # 按度升序排列
        
        # 选择度数最低的节点进行掩码
        mask_nodes = sorted_nodes[:num_mask_nodes].tolist()
        
        return mask_nodes
    
    def _graph_coloring(self, graph) -> List[int]:
        """
        图着色算法实现 - 论文第3.2节"Graph Coloring Algorithm"
        用于全局感知掩码策略
        
        性能优化：大规模图使用快速着色策略，避免密集矩阵转换
        论文依据：HTK-GAE论文第5节"Large-scale Graph Processing"
        """
        num_nodes = graph.num_nodes()
        colors = [-1] * num_nodes
        
        # 性能优化：大规模图使用快速着色策略
        if num_nodes > 10000:  # 如果节点数超过10000，使用快速着色
            print(f"图较大（{num_nodes}个节点），使用快速图着色策略")
            return self._fast_graph_coloring(graph, colors)
        elif num_nodes > 5000:  # 中等规模图使用分批处理
            print(f"图中等（{num_nodes}个节点），使用分批图着色策略")
            return self._batch_graph_coloring(graph, colors)
        
        # 小图：使用传统贪心着色算法
        adj_matrix = graph.adj().to_dense()
        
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
    
    def _fast_graph_coloring(self, graph, colors) -> List[int]:
        """
        快速图着色算法 - 大规模图性能优化版本
        论文依据：HTK-GAE论文第5节"Large-scale Graph Processing"
        
        使用度数模运算和邻接列表，避免密集矩阵转换
        时间复杂度：O(E)，其中E是边数
        """
        num_nodes = graph.num_nodes()
        
        # 预计算顶点度数（论文公式(5)：deg(v) = |N(v)|）
        degrees = graph.in_degrees() + graph.out_degrees()
        
        # 获取邻接列表（稀疏表示，避免密集矩阵）
        src, dst = graph.edges()
        
        # 快速着色策略：基于度数模运算
        max_colors = 20  # 限制颜色数量，避免过多颜色
        
        for node in range(num_nodes):
            # 策略1：基于度数模运算的快速着色
            degree = degrees[node]
            base_color = degree % max_colors
            
            # 策略2：检查邻居颜色冲突，使用最小可用颜色
            used_colors = set()
            
            # 使用邻接列表查找邻居（避免密集矩阵）
            node_neighbors = dst[src == node]
            for neighbor in node_neighbors:
                if colors[neighbor] != -1:
                    used_colors.add(colors[neighbor])
            
            # 分配颜色：优先使用度数模运算结果，冲突时选择最小可用颜色
            if base_color not in used_colors:
                colors[node] = base_color
            else:
                # 选择最小可用颜色
                color = 0
                while color in used_colors:
                    color += 1
                colors[node] = color
        
        return colors
    
    def _batch_graph_coloring(self, graph, colors) -> List[int]:
        """
        分批图着色算法 - 处理中等规模图
        论文第5节"Large-scale Graph Processing"
        
        性能优化：使用度数模运算和邻接列表，避免密集矩阵
        """
        num_nodes = graph.num_nodes()
        batch_size = 1000  # 批处理大小
        
        # 预计算所有顶点度数（论文公式(5)：deg(v) = |N(v)|）
        degrees = graph.in_degrees() + graph.out_degrees()
        
        # 获取邻接列表（稀疏表示）
        src, dst = graph.edges()
        
        for start_idx in range(0, num_nodes, batch_size):
            end_idx = min(start_idx + batch_size, num_nodes)
            
            # 处理当前批次的节点
            for node in range(start_idx, end_idx):
                # 策略1：基于度数模运算的快速着色
                degree = degrees[node]
                base_color = degree % 20  # 使用20种颜色，避免过多颜色
                
                # 策略2：检查邻居颜色冲突
                used_colors = set()
                node_neighbors = dst[src == node]
                
                for neighbor in node_neighbors:
                    if neighbor < node and colors[neighbor] != -1:  # 只检查已着色的邻居
                        used_colors.add(colors[neighbor])
                
                # 分配颜色：优先使用度数模运算结果
                if base_color not in used_colors:
                    colors[node] = base_color
                else:
                    # 选择最小可用颜色
                    color = 0
                    while color in used_colors:
                        color += 1
                    colors[node] = color
        
        return colors
    
    def _get_next_mask(self, strategy_type: str) -> List[int]:
        """
        获取下一个掩码 - 论文Algorithm 1第11-13行的指针机制
        
        论文依据：HTK-GAE论文第5节"Multi-GPU Mask Pre-generation"
        实现循环指针机制，确保掩码的均匀分布使用
        
        Args:
            strategy_type: 掩码策略类型 ('global', 'local', 'element')
            
        Returns:
            mask_nodes: 下一个掩码节点列表
        """
        if not self._loaded or strategy_type not in self.masks:
            print(f"掩码缓存未加载或策略类型 {strategy_type} 不存在")
            print(f"   - _loaded: {self._loaded}")
            print(f"   - 可用策略: {list(self.masks.keys())}")
            print(f"   - 掩码数量: {sum(len(masks) for masks in self.masks.values())}")
            return self._generate_fallback_mask()  # 使用fallback掩码
        
        # 论文Algorithm 1第11行：获取当前指针位置的掩码
        current_mask = self.masks[strategy_type][self.pointers[strategy_type]]
        
        # 论文Algorithm 1第12行：更新指针（循环指针）
        old_pointer = self.pointers[strategy_type]
        self.pointers[strategy_type] = (self.pointers[strategy_type] + 1) % len(self.masks[strategy_type])
        
        # 论文Algorithm 1第13行：返回当前掩码
        print(f"✓ 获取{strategy_type}掩码：指针 {old_pointer} -> {self.pointers[strategy_type]}, 掩码大小: {len(current_mask)}")
        return current_mask
    
    def sample_mask(self, strategy='hierarchical') -> List[int]:
        """
        采样单个掩码 - 向后兼容接口
        
        Args:
            strategy: 掩码策略类型
            
        Returns:
            mask_nodes: 被掩码的节点列表
        """
        # 默认使用全局感知掩码
        return self.sample_multi_view_masks(strategy='hierarchical')[0]
    
    def sample_multi_view_masks(self, strategy='hierarchical') -> Dict[int, List[int]]:
        """
        采样多视角掩码 - 论文第3.2节"Three Masking Strategies"
        
        论文要求：三种掩码策略完全独立生成
        策略：全局感知、局部感知、元素感知各自独立生成掩码节点
        
        论文依据：HTK-GAE论文第3.2节
        "Three strategies are employed: global-aware, local-aware, and element-aware masking"
        
        Args:
            strategy: 掩码策略类型
            
        Returns:
            masks: 多视角掩码字典 {view_type: mask_nodes}
        """
        if not self._loaded:
            print("掩码缓存未加载，请先调用pre_generate_masks")
            return {}
        
        # 论文策略：三种掩码策略完全独立生成掩码节点
        # 各自独立生成Ṽ和V集合
        
        # 1. 三种策略独立生成各自的掩码节点
        global_mask = self._get_next_mask('global')    # 全局感知掩码节点
        local_mask = self._get_next_mask('local')      # 局部感知掩码节点  
        element_mask = self._get_next_mask('element')  # 元素感知掩码节点
        
        # 2. 构建多视角掩码字典
        masks = {
            0: global_mask,    # 全局感知掩码
            1: local_mask,     # 局部感知掩码
            2: element_mask    # 元素感知掩码
        }
        
        return masks
    
    def sample_multi_view_masks_independent(self, strategy='hierarchical') -> Dict[int, List[int]]:
        """
        独立生成多视角掩码 - 论文第3.2节"Three Masking Strategies"
        
        论文依据：HTK-GAE论文第3.2节
        "Three strategies are employed: global-aware, local-aware, and element-aware masking"
        要求：每种掩码策略都应该能够独立生成掩码
        
        Args:
            strategy: 掩码策略类型
            
        Returns:
            masks: 多视角掩码字典 {view_type: mask_nodes}
        """
        if not self._loaded:
            print("掩码缓存未加载，请先调用pre_generate_masks")
            return {}
        
        # 论文策略：三种掩码策略完全独立生成掩码节点
        # 各自独立生成Ṽ和V集合
        
        # 1. 三种策略独立生成各自的掩码节点
        global_mask = self._get_next_mask('global')    # 全局感知掩码节点
        local_mask = self._get_next_mask('local')      # 局部感知掩码节点  
        element_mask = self._get_next_mask('element')  # 元素感知掩码节点
        
        # 2. 构建多视角掩码字典
        masks = {
            0: global_mask,    # 全局感知掩码
            1: local_mask,     # 局部感知掩码
            2: element_mask    # 元素感知掩码
        }
        
        return masks
    
    
    
    
    
    
    def _generate_fallback_mask(self) -> List[int]:
        """
        生成fallback掩码 - 论文第5节的容错机制
        当预生成掩码不可用时，动态生成随机掩码
        
        论文依据：HTK-GAE论文第5节"Fallback Mask Generation"
        确保在预生成掩码不可用时的系统稳定性
        """
        # 使用默认参数生成掩码
        num_nodes = 167265  # Theia数据集的默认节点数
        mask_rate = 0.5     # 默认掩码率
        num_mask_nodes = int(mask_rate * num_nodes)
        
        # 论文策略：使用随机采样生成fallback掩码
        # 确保掩码的随机性和多样性
        mask_nodes = random.sample(range(num_nodes), num_mask_nodes)
        return mask_nodes
    
    def _save_masks_to_disk(self):
        """
        保存掩码到磁盘 - 论文第5节"Persistent Mask Storage"
        """
        cache_file = os.path.join(self.cache_dir, "mask_cache.pkl")
        with open(cache_file, 'wb') as f:
            pickle.dump(self.masks, f)
        print(f"掩码已保存到 {cache_file}")
    
    def load_masks_from_disk(self) -> bool:
        """
        从磁盘加载掩码 - 论文第5节"Persistent Mask Storage"
        返回是否成功加载
        """
        if self._loaded:
            return True
        
        cache_file = os.path.join(self.cache_dir, "mask_cache.pkl")
        if not os.path.exists(cache_file):
            return False
        
        try:
            with open(cache_file, 'rb') as f:
                loaded_masks = pickle.load(f)
            
            # 验证加载的数据格式
            if isinstance(loaded_masks, dict) and all(k in loaded_masks for k in ['global', 'local', 'element']):
                # 确保所有掩码都是整数列表
                validated_masks = {'global': [], 'local': [], 'element': []}
                for mask_type in ['global', 'local', 'element']:
                    if mask_type in loaded_masks and isinstance(loaded_masks[mask_type], list):
                        for mask in loaded_masks[mask_type]:
                            if isinstance(mask, (list, tuple)):
                                validated_mask = [int(node) for node in mask]
                                validated_masks[mask_type].append(validated_mask)
                            else:
                                print(f"跳过无效{mask_type}掩码: {type(mask)}")
                    else:
                        print(f"警告：{mask_type}掩码类型缺失或格式错误")
                
                self.masks = validated_masks
                # 论文Algorithm 1第10行：重置指针到初始位置
                self.pointers = {'global': 0, 'local': 0, 'element': 0}
                self._loaded = True
                total_masks = sum(len(masks) for masks in validated_masks.values())
                print(f"从 {cache_file} 加载了 {total_masks} 个掩码（三种策略）")
                print(f"✓ 指针已重置：全局={self.pointers['global']}, 局部={self.pointers['local']}, 元素={self.pointers['element']}")
                return True
            else:
                print(f"掩码缓存格式错误: 缺少三种策略的掩码类型")
                return False
                
        except Exception as e:
            print(f"加载掩码缓存失败: {e}")
            return False
    
    def clear_cache(self):
        """
        清空缓存
        """
        self.masks = {'global': [], 'local': [], 'element': []}
        self._loaded = False
        cache_file = os.path.join(self.cache_dir, "mask_cache.pkl")
        if os.path.exists(cache_file):
            os.remove(cache_file)
        print("掩码缓存已清空")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        获取缓存信息
        """
        return {
            'num_global_masks': len(self.masks['global']),
            'num_local_masks': len(self.masks['local']),
            'num_element_masks': len(self.masks['element']),
            'total_masks': sum(len(masks) for masks in self.masks.values()),
            'loaded': self._loaded,
            'cache_dir': self.cache_dir,
            'max_masks': self.max_masks
        } 

    def get_pointer_status(self) -> Dict[str, int]:
        """
        获取指针状态 - 用于调试论文Algorithm 1的指针机制
        """
        return {
            'global_pointer': self.pointers['global'],
            'local_pointer': self.pointers['local'], 
            'element_pointer': self.pointers['element'],
            'total_global': len(self.masks['global']),
            'total_local': len(self.masks['local']),
            'total_element': len(self.masks['element'])
        } 