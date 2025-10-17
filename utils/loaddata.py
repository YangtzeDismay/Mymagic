import pickle as pkl  # Python序列化库，用于保存和加载处理后的数据
import time  # 时间处理库
import torch.nn.functional as F  # PyTorch函数式接口，用于one-hot编码
import dgl  # Deep Graph Library图神经网络库
import networkx as nx  # NetworkX图处理库
import json  # JSON数据处理库
from tqdm import tqdm  # 进度条显示库
import os  # 操作系统接口


class StreamspotDataset(dgl.data.DGLDataset):  # StreamSpot数据集类 - 论文第6.1节评估数据集
    """
    StreamSpot数据集加载器 - 论文第6.1节实验数据集
    包含600个系统调用图，其中100个为恶意图（索引300-399）
    """
    def process(self):  # DGL数据集处理方法（此处为空实现）
        pass

    def __init__(self, name):  # 数据集初始化
        super(StreamspotDataset, self).__init__(name=name)  # 调用父类初始化
        if name == 'streamspot':  # StreamSpot数据集处理
            path = './data/streamspot'  # StreamSpot数据路径
            num_graphs = 600  # 总图数量 - 论文第6.1节提到的数据集规模
            self.graphs = []  # 图列表
            self.labels = []  # 标签列表
            print('Loading {} dataset...'.format(name))  # 加载提示
            for i in tqdm(range(num_graphs)):  # 遍历所有图文件
                idx = i  # 图索引
                # 从JSON文件加载图并转换为DGL图对象
                g = dgl.from_networkx(
                    nx.node_link_graph(json.load(open('{}/{}.json'.format(path, str(idx + 1))))),  # 加载NetworkX图
                    node_attrs=['type'],  # 节点类型属性
                    edge_attrs=['type']  # 边类型属性
                )
                self.graphs.append(g)  # 添加图到列表
                if 300 <= idx <= 399:  # 恶意图标签 - 论文数据集设定
                    self.labels.append(1)  # 恶意标签
                else:
                    self.labels.append(0)  # 正常标签
        else:
            raise NotImplementedError  # 其他数据集未实现

    def __getitem__(self, i):  # 获取单个数据项
        return self.graphs[i], self.labels[i]  # 返回图和对应标签

    def __len__(self):  # 数据集长度
        return len(self.graphs)  # 返回图的数量


class WgetDataset(dgl.data.DGLDataset):  # Wget数据集类 - 另一个评估数据集
    """
    Wget数据集加载器 - 用于模型泛化性能评估
    包含150个图，其中前25个为恶意图
    """
    def process(self):  # DGL数据集处理方法（此处为空实现）
        pass

    def __init__(self, name):  # 数据集初始化
        super(WgetDataset, self).__init__(name=name)  # 调用父类初始化
        if name == 'wget':  # Wget数据集处理
            path = './data/wget/final'  # Wget数据路径
            num_graphs = 150  # 总图数量
            self.graphs = []  # 图列表
            self.labels = []  # 标签列表
            print('Loading {} dataset...'.format(name))  # 加载提示
            for i in tqdm(range(num_graphs)):  # 遍历所有图文件
                idx = i  # 图索引
                # 从JSON文件加载图并转换为DGL图对象
                g = dgl.from_networkx(
                    nx.node_link_graph(json.load(open('{}/{}.json'.format(path, str(idx))))),  # 加载NetworkX图
                    node_attrs=['type'],  # 节点类型属性
                    edge_attrs=['type']  # 边类型属性
                )
                self.graphs.append(g)  # 添加图到列表
                if 0 <= idx <= 24:  # 恶意图标签 - 前25个图为恶意
                    self.labels.append(1)  # 恶意标签
                else:
                    self.labels.append(0)  # 正常标签
        else:
            raise NotImplementedError  # 其他数据集未实现

    def __getitem__(self, i):  # 获取单个数据项
        return self.graphs[i], self.labels[i]  # 返回图和对应标签

    def __len__(self):  # 数据集长度
        return len(self.graphs)  # 返回图的数量


def load_rawdata(name):  # 原始数据加载函数:提供数据集的高效加载机制
    """
    加载原始数据 - 支持数据缓存以提高加载效率
    优先加载已处理的pkl文件，否则重新处理
    """
    if name == 'streamspot':  # StreamSpot数据集
        path = './data/streamspot'  # 数据路径
        if os.path.exists(path + '/graphs.pkl'):  # 如果存在缓存文件
            print('Loading processed {} dataset...'.format(name))  # 加载缓存提示
            raw_data = pkl.load(open(path + '/graphs.pkl', 'rb'))  # 加载缓存数据
        else:  # 首次处理
            raw_data = StreamspotDataset(name)  # 创建数据集对象
            pkl.dump(raw_data, open(path + '/graphs.pkl', 'wb'))  # 保存缓存
    elif name == 'wget':  # Wget数据集
        path = './data/wget'  # 数据路径
        if os.path.exists(path + '/graphs.pkl'):  # 如果存在缓存文件
            print('Loading processed {} dataset...'.format(name))  # 加载缓存提示
            raw_data = pkl.load(open(path + '/graphs.pkl', 'rb'))  # 加载缓存数据
        else:  # 首次处理
            raw_data = WgetDataset(name)  # 创建数据集对象
            pkl.dump(raw_data, open(path + '/graphs.pkl', 'wb'))  # 保存缓存
    else:
        raise NotImplementedError  # 其他数据集未实现
    return raw_data  # 返回加载的数据


def load_batch_level_dataset(dataset_name):  # 批次级数据集加载函数
    """
    加载批次级数据集 - 论文第5节实验设置pkl文件转换
    计算特征维度，分离训练集（只包含正常样本用于自监督学习）
    """
    dataset = load_rawdata(dataset_name)  # 加载原始数据
    graph, _ = dataset[0]  # 获取第一个图（用于维度计算）
    node_feature_dim = 0  # 初始化节点特征维度
    for g, _ in dataset:  # 遍历所有图，计算节点特征最大值
        node_feature_dim = max(node_feature_dim, g.ndata["type"].max().item())
    edge_feature_dim = 0  # 初始化边特征维度
    for g, _ in dataset:  # 遍历所有图，计算边特征最大值
        edge_feature_dim = max(edge_feature_dim, g.edata["type"].max().item())
    node_feature_dim += 1  # 特征维度+1（从0开始索引）
    edge_feature_dim += 1  # 特征维度+1（从0开始索引）
    full_dataset = [i for i in range(len(dataset))]  # 完整数据集索引
    train_dataset = [i for i in range(len(dataset)) if dataset[i][1] == 0]  # 训练集：只包含正常样本
    print('[n_graph, n_node_feat, n_edge_feat]: [{}, {}, {}]'.format(len(dataset), node_feature_dim, edge_feature_dim))

    return {'dataset': dataset,  # 完整数据集
            'train_index': train_dataset,  # 训练集索引（只有正常样本）
            'full_index': full_dataset,  # 完整数据集索引
            'n_feat': node_feature_dim,  # 节点特征维度
            'e_feat': edge_feature_dim}  # 边特征维度


def transform_graph(g, node_feature_dim, edge_feature_dim):  # 图特征变换函数
    """
    图特征变换 - 将离散类型转换为one-hot编码
    论文需要：将节点和边的类型转换为连续特征向量
    """
    new_g = g.clone()  # 克隆原图，避免修改原始数据
    # 节点类型one-hot编码 - 将离散节点类型转换为向量表示
    new_g.ndata["attr"] = F.one_hot(g.ndata["type"].view(-1), num_classes=node_feature_dim).float()
    # 边类型one-hot编码 - 将离散边类型转换为向量表示
    new_g.edata["attr"] = F.one_hot(g.edata["type"].view(-1), num_classes=edge_feature_dim).float()
    return new_g  # 返回变换后的图 仅添加one-hot编码，原语义不变


def preload_entity_level_dataset(path):  # 实体级数据集预加载函数e3
    """
    实体级数据集预处理 - 用于DARPA E3数据集
    将原始数据转换为DGL格式，计算特征维度，保存元数据
    """
    path = './data/' + path  # 数据完整路径
    if os.path.exists(path + '/metadata.json'):  # 如果元数据已存在
        pass  # 跳过预处理
    else:  # 需要预处理
        print('transforming')  # 转换提示
        # 加载训练集图数据并转换为DGL格式
        train_gs = [dgl.from_networkx(
            nx.node_link_graph(g),  # NetworkX图转换
            node_attrs=['type'],  # 节点类型属性
            edge_attrs=['type']  # 边类型属性
        ) for g in pkl.load(open(path + '/train.pkl', 'rb'))] #分批处理图
        print('transforming')  # 转换提示
        # 加载测试集图数据并转换为DGL格式
        test_gs = [dgl.from_networkx(
            nx.node_link_graph(g),  # NetworkX图转换
            node_attrs=['type'],  # 节点类型属性
            edge_attrs=['type']  # 边类型属性
        ) for g in pkl.load(open(path + '/test.pkl', 'rb'))]
        malicious = pkl.load(open(path + '/malicious.pkl', 'rb'))  # 加载恶意实体信息

        node_feature_dim = 0  # 初始化节点特征维度
        for g in train_gs:  # 遍历训练集计算节点特征维度
            node_feature_dim = max(g.ndata["type"].max().item(), node_feature_dim)
        for g in test_gs:  # 遍历测试集计算节点特征维度
            node_feature_dim = max(g.ndata["type"].max().item(), node_feature_dim)
        node_feature_dim += 1  # 特征维度+1
        edge_feature_dim = 0  # 初始化边特征维度
        for g in train_gs:  # 遍历训练集计算边特征维度
            edge_feature_dim = max(g.edata["type"].max().item(), edge_feature_dim)
        for g in test_gs:  # 遍历测试集计算边特征维度
            edge_feature_dim = max(g.edata["type"].max().item(), edge_feature_dim)
        edge_feature_dim += 1  # 特征维度+1
        result_test_gs = []  # 处理后的测试集图列表
        for g in test_gs:  # 变换测试集图
            g = transform_graph(g, node_feature_dim, edge_feature_dim)  # 特征变换
            result_test_gs.append(g)
        result_train_gs = []  # 处理后的训练集图列表
        for g in train_gs:  # 变换训练集图
            g = transform_graph(g, node_feature_dim, edge_feature_dim)  # 特征变换
            result_train_gs.append(g)
        metadata = {  # 构建元数据字典
            'node_feature_dim': node_feature_dim,  # 节点特征维度
            'edge_feature_dim': edge_feature_dim,  # 边特征维度
            'malicious': malicious,  # 恶意实体信息
            'n_train': len(result_train_gs),  # 训练集图数量
            'n_test': len(result_test_gs)  # 测试集图数量
        }
        with open(path + '/metadata.json', 'w', encoding='utf-8') as f:  # 保存元数据
            json.dump(metadata, f)
        for i, g in enumerate(result_train_gs):  # 保存训练集图
            with open(path + '/train{}.pkl'.format(i), 'wb') as f:
                pkl.dump(g, f)
        for i, g in enumerate(result_test_gs):  # 保存测试集图
            with open(path + '/test{}.pkl'.format(i), 'wb') as f:
                pkl.dump(g, f)


def load_metadata(path):  # 元数据加载函数
    """
    加载数据集元数据 - 包含特征维度和恶意实体信息
    """
    preload_entity_level_dataset(path)  # 确保数据预处理完成
    with open('./data/' + path + '/metadata.json', 'r', encoding='utf-8') as f:  # 读取元数据
        metadata = json.load(f)
    return metadata  # 返回元数据


def load_entity_level_dataset(path, t, n):  # 实体级数据集加载函数
    """
    加载单个实体级图数据
    path: 数据集路径
    t: 类型（'train'或'test'）
    n: 图索引
    """
    preload_entity_level_dataset(path)  # 确保数据预处理完成
    with open('./data/' + path + '/{}{}.pkl'.format(t, n), 'rb') as f:  # 加载指定图
        data = pkl.load(f)
    return data  # 返回图数据
