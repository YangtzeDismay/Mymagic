import networkx as nx  # NetworkX图处理库，用于构建和操作图结构
from tqdm import tqdm  # 进度条显示库
import json  # JSON数据处理库
raw_path = '../data/streamspot/'  # StreamSpot数据集的原始数据路径

NUM_GRAPHS = 600  # StreamSpot数据集总图数量 - 论文第6.1节提到的数据集规模
# 节点类型字典 - StreamSpot数据集中的8种系统实体类型
node_type_dict = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']  # 文件、进程、网络等系统组件
# 边类型字典 - StreamSpot数据集中的20种系统调用关系类型
edge_type_dict = ['i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',  # 读、写、执行等系统操作
                  'q', 't', 'u', 'v', 'w', 'y', 'z', 'A', 'C', 'D', 'E', 'G']
node_type_set = set(node_type_dict)  # 将节点类型转换为集合，用于快速查找
edge_type_set = set(edge_type_dict)  # 将边类型转换为集合，用于快速查找

count_graph = 0  # 初始化图计数器，追踪当前处理的图ID
with open(raw_path + 'all.tsv', 'r', encoding='utf-8') as f:  # 打开StreamSpot原始TSV数据文件
    lines = f.readlines()  # 读取所有数据行
    g = nx.DiGraph()  # 创建有向图对象，表示系统调用流向
    node_map = {}  # 节点映射字典：原始ID → 图内ID
    count_node = 0  # 当前图的节点计数器
    for line in tqdm(lines):  # 遍历每行数据，显示处理进度
        # 解析TSV格式：源节点ID、源节点类型、目标节点ID、目标节点类型、边类型、图ID
        src, src_type, dst, dst_type, etype, graph_id = line.strip('\n').split('\t')
        graph_id = int(graph_id)  # 将图ID转换为整数
        if src_type not in node_type_set or dst_type not in node_type_set:  # 过滤未知节点类型
            continue  # 跳过不在预定义类型集合中的节点
        if etype not in edge_type_set:  # 过滤未知边类型
            continue  # 跳过不在预定义类型集合中的边
        if graph_id != count_graph:  # 检测到新图的开始
            count_graph += 1  # 更新图计数器
            # 将字符类型转换为数值类型，便于神经网络处理
            for n in g.nodes():  # 遍历当前图的所有节点
                g.nodes[n]['type'] = node_type_dict.index(g.nodes[n]['type'])  # 节点类型转为索引
            for e in g.edges():  # 遍历当前图的所有边
                g.edges[e]['type'] = edge_type_dict.index(g.edges[e]['type'])  # 边类型转为索引
            # 将当前图保存为JSON格式文件
            f1 = open(raw_path + str(count_graph) + '.json', 'w', encoding='utf-8')
            json.dump(nx.node_link_data(g), f1)  # 导出图的节点-链接表示
            assert graph_id == count_graph  # 断言确保图ID连续性
            g = nx.DiGraph()  # 为新图创建空的有向图
            count_node = 0  # 重置节点计数器
        if src not in node_map:  # 如果源节点首次出现
            node_map[src] = count_node  # 分配新的节点ID
            g.add_node(count_node, type=src_type)  # 添加节点到图中，保存类型信息
            count_node += 1  # 节点计数器递增
        if dst not in node_map:  # 如果目标节点首次出现
            node_map[dst] = count_node  # 分配新的节点ID
            g.add_node(count_node, type=dst_type)  # 添加节点到图中，保存类型信息
            count_node += 1  # 节点计数器递增
        if not g.has_edge(node_map[src], node_map[dst]):  # 避免重复边
            g.add_edge(node_map[src], node_map[dst], type=etype)  # 添加边到图中，保存类型信息
    count_graph += 1  # 处理最后一个图
    # 处理最后一个图的类型转换
    for n in g.nodes():  # 遍历最后一个图的所有节点
        g.nodes[n]['type'] = node_type_dict.index(g.nodes[n]['type'])  # 节点类型转为索引
    for e in g.edges():  # 遍历最后一个图的所有边
        g.edges[e]['type'] = edge_type_dict.index(g.edges[e]['type'])  # 边类型转为索引
    f1 = open(raw_path + str(count_graph) + '.json', 'w', encoding='utf-8')  # 保存最后一个图
    json.dump(nx.node_link_data(g), f1)  # 导出最后一个图的节点-链接表示
