#简化图结构、减少冗余

import argparse  # 命令行参数解析库
import json  # JSON数据处理库
import os  # 操作系统接口
import random  # 随机数生成库
import re  # 正则表达式库

from tqdm import tqdm  # 进度条显示库
import networkx as nx  # NetworkX图处理库
import pickle as pkl  # Python序列化库


node_type_dict = {}  # 节点类型字典：类型名 → 数值ID
edge_type_dict = {}  # 边类型字典：类型名 → 数值ID
node_type_cnt = 0  # 节点类型计数器
edge_type_cnt = 0  # 边类型计数器

# DARPA E3数据集元数据 - 论文第6.1节提到的大规模APT检测数据集
metadata = {
    'trace':{  # Trace数据集文件配置
        'train': ['ta1-trace-e3-official-1.json', 'ta1-trace-e3-official-1.json.1', 'ta1-trace-e3-official-1.json.2', 'ta1-trace-e3-official-1.json.3'],  # 训练集文件
        'test': ['ta1-trace-e3-official-1.json', 'ta1-trace-e3-official-1.json.1', 'ta1-trace-e3-official-1.json.2', 'ta1-trace-e3-official-1.json.3', 'ta1-trace-e3-official-1.json.4']  # 测试集文件
    },
    'theia':{  # Theia数据集文件配置
            'train': ['ta1-theia-e3-official-6r.json', 'ta1-theia-e3-official-6r.json.1', 'ta1-theia-e3-official-6r.json.2', 'ta1-theia-e3-official-6r.json.3'],  # 训练集文件
            'test': ['ta1-theia-e3-official-6r.json.8']  # 测试集文件
    },
    'cadets':{  # Cadets数据集文件配置
            'train': ['ta1-cadets-e3-official.json','ta1-cadets-e3-official.json.1', 'ta1-cadets-e3-official.json.2', 'ta1-cadets-e3-official-2.json.1'],  # 训练集文件
            'test': ['ta1-cadets-e3-official-2.json']  # 测试集文件
    }
}


# 正则表达式模式 - 用于解析DARPA E3 CDM格式的系统调用日志
pattern_uuid = re.compile(r'uuid\":\"(.*?)\"')  # UUID模式：提取实体唯一标识符
pattern_src = re.compile(r'subject\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')  # 源节点UUID模式
pattern_dst1 = re.compile(r'predicateObject\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')  # 目标节点1 UUID模式
pattern_dst2 = re.compile(r'predicateObject2\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')  # 目标节点2 UUID模式
pattern_type = re.compile(r'type\":\"(.*?)\"')  # 实体类型模式
pattern_time = re.compile(r'timestampNanos\":(.*?),')  # 时间戳模式
pattern_file_name = re.compile(r'map\":\{\"path\":\"(.*?)\"')  # 文件路径模式
pattern_process_name = re.compile(r'map\":\{\"name\":\"(.*?)\"')  # 进程名称模式
pattern_netflow_object_name = re.compile(r'remoteAddress\":\"(.*?)\"')  # 网络流对象地址模式


def read_single_graph(dataset, malicious, path, test=False):  # 单个图读取函数
    """
    解析单个DARPA E3数据文件并构建系统调用图
    dataset: 数据集名称
    malicious: 恶意实体集合
    path: 文件路径
    test: 是否为测试模式
    """
    global node_type_cnt, edge_type_cnt  # 使用全局类型计数器
    g = nx.DiGraph()  # 创建有向图 - 表示系统调用的方向性
    print('converting {} ...'.format(path))  # 转换提示
    path = '../data/{}/'.format(dataset) + path + '.txt'  # 构建完整文件路径
    f = open(path, 'r')  # 打开数据文件
    lines = []  # 存储解析后的数据行
    for l in f.readlines():  # 逐行读取文件
        split_line = l.split('\t')  # 按制表符分割
        src, src_type, dst, dst_type, edge_type, ts = split_line  # 解析字段
        ts = int(ts)  # 时间戳转整数
        if not test:  # 如果是训练模式
            # 过滤恶意实体 - 论文中提到只在正常数据上训练
            if src in malicious or dst in malicious:  # 如果涉及恶意实体
                if src in malicious and src_type != 'MemoryObject':  # 除内存对象外过滤恶意源节点
                    continue
                if dst in malicious and dst_type != 'MemoryObject':  # 除内存对象外过滤恶意目标节点
                    continue

        # 构建节点类型映射 - 将字符串类型转换为数值ID
        if src_type not in node_type_dict:  # 如果源节点类型未见过
            node_type_dict[src_type] = node_type_cnt  # 分配新ID
            node_type_cnt += 1  # 计数器递增
        if dst_type not in node_type_dict:  # 如果目标节点类型未见过
            node_type_dict[dst_type] = node_type_cnt  # 分配新ID
            node_type_cnt += 1  # 计数器递增
        if edge_type not in edge_type_dict:  # 如果边类型未见过
            edge_type_dict[edge_type] = edge_type_cnt  # 分配新ID
            edge_type_cnt += 1  # 计数器递增
        # 处理读取类操作 - 反转边方向以正确表示数据流
        if 'READ' in edge_type or 'RECV' in edge_type or 'LOAD' in edge_type:
            lines.append([dst, src, dst_type, src_type, edge_type, ts])  # 反转源和目标
        else:
            lines.append([src, dst, src_type, dst_type, edge_type, ts])  # 保持原方向
    lines.sort(key=lambda l: l[5])  # 按时间戳排序 - 保持事件的时序性

    node_map = {}  # 节点映射：UUID → 图内节点ID
    node_type_map = {}  # 节点类型映射
    node_cnt = 0  # 节点计数器
    node_list = []  # 节点列表
    for l in lines:  # 遍历所有数据行
        src, dst, src_type, dst_type, edge_type = l[:5]  # 提取字段
        src_type_id = node_type_dict[src_type]  # 获取源节点类型ID
        dst_type_id = node_type_dict[dst_type]  # 获取目标节点类型ID
        edge_type_id = edge_type_dict[edge_type]  # 获取边类型ID
        if src not in node_map:  # 如果源节点未在图中
            node_map[src] = node_cnt  # 分配图内节点ID
            g.add_node(node_cnt, type=src_type_id)  # 添加节点到图
            node_list.append(src)  # 添加到节点列表
            node_type_map[src] = src_type  # 记录节点类型
            node_cnt += 1  # 节点计数器递增
        if dst not in node_map:  # 如果目标节点未在图中
            node_map[dst] = node_cnt  # 分配图内节点ID
            g.add_node(node_cnt, type=dst_type_id)  # 添加节点到图
            node_type_map[dst] = dst_type  # 记录节点类型
            node_list.append(dst)  # 添加到节点列表
            node_cnt += 1  # 节点计数器递增
        if not g.has_edge(node_map[src], node_map[dst]):  # 避免重复边
            g.add_edge(node_map[src], node_map[dst], type=edge_type_id)  # 添加边到图
    return node_map, g  # 返回节点映射和构建的图


def preprocess_dataset(dataset):  # 数据集预处理函数
    """
    预处理DARPA E3数据集 - 提取实体信息并转换为TSV格式
    论文中提到的CDM格式到图格式的转换过程
    """
    id_nodetype_map = {}  # UUID到节点类型的映射
    id_nodename_map = {}  # UUID到节点名称的映射
    # 第一遍扫描：提取所有实体的元数据
    for file in os.listdir('../data/{}/'.format(dataset)):  # 遍历数据集目录
        # 过滤JSON文件（排除已处理的文件）
        if 'json' in file and not '.txt' in file and not 'names' in file and not 'types' in file and not 'metadata' in file:
            print('reading {} ...'.format(file))  # 读取提示
            f = open('../data/{}/'.format(dataset) + file, 'r', encoding='utf-8')  # 打开JSON文件
            for line in tqdm(f):  # 逐行读取
                # 跳过事件、主机等非实体记录
                if 'com.bbn.tc.schema.avro.cdm18.Event' in line or 'com.bbn.tc.schema.avro.cdm18.Host' in line: continue
                if 'com.bbn.tc.schema.avro.cdm18.TimeMarker' in line or 'com.bbn.tc.schema.avro.cdm18.StartMarker' in line: continue
                if 'com.bbn.tc.schema.avro.cdm18.UnitDependency' in line or 'com.bbn.tc.schema.avro.cdm18.EndMarker' in line: continue
                if len(pattern_uuid.findall(line)) == 0: print(line)  # 调试：打印无UUID的行
                uuid = pattern_uuid.findall(line)[0]  # 提取UUID
                subject_type = pattern_type.findall(line)  # 提取实体类型

                # 处理特殊类型的实体
                if len(subject_type) < 1:  # 如果没有直接的type字段
                    if 'com.bbn.tc.schema.avro.cdm18.MemoryObject' in line:
                        subject_type = 'MemoryObject'  # 内存对象
                    if 'com.bbn.tc.schema.avro.cdm18.NetFlowObject' in line:
                        subject_type = 'NetFlowObject'  # 网络流对象
                    if 'com.bbn.tc.schema.avro.cdm18.UnnamedPipeObject' in line:
                        subject_type = 'UnnamedPipeObject'  # 匿名管道对象
                else:
                    subject_type = subject_type[0]  # 使用第一个匹配的类型

                # 过滤无效实体
                if uuid == '00000000-0000-0000-0000-000000000000' or subject_type in ['SUBJECT_UNIT']:
                    continue
                id_nodetype_map[uuid] = subject_type  # 记录UUID到类型的映射
                # 提取实体名称信息
                if 'FILE' in subject_type and len(pattern_file_name.findall(line)) > 0:
                    id_nodename_map[uuid] = pattern_file_name.findall(line)[0]  # 文件路径
                elif subject_type == 'SUBJECT_PROCESS' and len(pattern_process_name.findall(line)) > 0:
                    id_nodename_map[uuid] = pattern_process_name.findall(line)[0]  # 进程名
                elif subject_type == 'NetFlowObject' and len(pattern_netflow_object_name.findall(line)) > 0:
                    id_nodename_map[uuid] = pattern_netflow_object_name.findall(line)[0]  # 网络地址
    # 第二遍扫描：提取事件并转换为TSV格式
    for key in metadata[dataset]:  # 遍历训练/测试集
        for file in metadata[dataset][key]:  # 遍历每个文件
            if os.path.exists('../data/{}/'.format(dataset) + file + '.txt'):  # 如果已转换则跳过
                continue
            f = open('../data/{}/'.format(dataset) + file, 'r', encoding='utf-8')  # 打开原始文件
            fw = open('../data/{}/'.format(dataset) + file + '.txt', 'w', encoding='utf-8')  # 创建TSV输出文件
            print('processing {} ...'.format(file))  # 处理提示
            for line in tqdm(f):  # 逐行处理
                if 'com.bbn.tc.schema.avro.cdm18.Event' in line:  # 如果是事件记录
                    edgeType = pattern_type.findall(line)[0]  # 提取事件类型
                    timestamp = pattern_time.findall(line)[0]  # 提取时间戳
                    srcId = pattern_src.findall(line)  # 提取源实体ID

                    if len(srcId) == 0: continue  # 如果没有源实体则跳过
                    srcId = srcId[0]
                    if not srcId in id_nodetype_map:  # 如果源实体不在映射中则跳过
                        continue
                    srcType = id_nodetype_map[srcId]  # 获取源实体类型
                    # 处理第一个目标实体
                    dstId1 = pattern_dst1.findall(line)
                    if len(dstId1) > 0 and dstId1[0] != 'null':
                        dstId1 = dstId1[0]
                        if not dstId1 in id_nodetype_map:
                            continue
                        dstType1 = id_nodetype_map[dstId1]
                        # 构建TSV格式记录：源ID、源类型、目标ID、目标类型、边类型、时间戳
                        this_edge1 = str(srcId) + '\t' + str(srcType) + '\t' + str(dstId1) + '\t' + str(
                            dstType1) + '\t' + str(edgeType) + '\t' + str(timestamp) + '\n'
                        fw.write(this_edge1)  # 写入TSV文件

                    # 处理第二个目标实体（某些事件有两个目标）
                    dstId2 = pattern_dst2.findall(line)
                    if len(dstId2) > 0 and dstId2[0] != 'null':
                        dstId2 = dstId2[0]
                        if not dstId2 in id_nodetype_map.keys():
                            continue
                        dstType2 = id_nodetype_map[dstId2]
                        # 构建TSV格式记录
                        this_edge2 = str(srcId) + '\t' + str(srcType) + '\t' + str(dstId2) + '\t' + str(
                            dstType2) + '\t' + str(edgeType) + '\t' + str(timestamp) + '\n'
                        fw.write(this_edge2)  # 写入TSV文件
            fw.close()  # 关闭输出文件
            f.close()  # 关闭输入文件
    # 保存实体名称和类型映射
    if len(id_nodename_map) != 0:  # 如果有名称映射
        fw = open('../data/{}/'.format(dataset) + 'names.json', 'w', encoding='utf-8')
        json.dump(id_nodename_map, fw)  # 保存名称映射
    if len(id_nodetype_map) != 0:  # 如果有类型映射
        fw = open('../data/{}/'.format(dataset) + 'types.json', 'w', encoding='utf-8')
        json.dump(id_nodetype_map, fw)  # 保存类型映射


def read_graphs(dataset):  # 图数据读取主函数
    """
    读取并处理DARPA E3数据集的主函数
    生成训练集和测试集图，标记恶意实体
    """
    # 加载恶意实体列表
    malicious_entities = '../data/{}/{}.txt'.format(dataset, dataset)
    f = open(malicious_entities, 'r')  # 打开恶意实体文件
    malicious_entities = set()  # 恶意实体集合
    for l in f.readlines():  # 读取每个恶意实体
        malicious_entities.add(l.lstrip().rstrip())  # 去除空白字符并添加到集合

    preprocess_dataset(dataset)  # 预处理数据集
    train_gs = []  # 训练集图列表
    for file in metadata[dataset]['train']:  # 处理训练集文件
        _, train_g = read_single_graph(dataset, malicious_entities, file, False)  # 读取图（过滤恶意实体）
        train_gs.append(train_g)  # 添加到训练集
    test_gs = []  # 测试集图列表
    test_node_map = {}  # 测试集节点映射
    count_node = 0  # 节点计数器
    for file in metadata[dataset]['test']:  # 处理测试集文件
        node_map, test_g = read_single_graph(dataset, malicious_entities, file, True)  # 读取图（保留恶意实体）
        assert len(node_map) == test_g.number_of_nodes()  # 验证节点映射完整性
        test_gs.append(test_g)  # 添加到测试集
        for key in node_map:  # 更新全局节点映射
            if key not in test_node_map:
                test_node_map[key] = node_map[key] + count_node  # 调整节点ID避免冲突
        count_node += test_g.number_of_nodes()  # 更新节点计数

    # 处理恶意实体标记 - 用于实体级异常检测
    if os.path.exists('../data/{}/names.json'.format(dataset)) and os.path.exists('../data/{}/types.json'.format(dataset)):
        # 如果存在名称和类型映射文件
        with open('../data/{}/names.json'.format(dataset), 'r', encoding='utf-8') as f:
            id_nodename_map = json.load(f)  # 加载名称映射
        with open('../data/{}/types.json'.format(dataset), 'r', encoding='utf-8') as f:
            id_nodetype_map = json.load(f)  # 加载类型映射
        f = open('../data/{}/malicious_names.txt'.format(dataset), 'w', encoding='utf-8')  # 恶意实体名称文件
        final_malicious_entities = []  # 最终恶意实体列表
        malicious_names = []  # 恶意实体名称列表
        for e in malicious_entities:  # 遍历恶意实体
            # 过滤有效的恶意实体（在测试集中且不是内存/管道对象）
            if e in test_node_map and e in id_nodetype_map and id_nodetype_map[e] != 'MemoryObject' and id_nodetype_map[e] != 'UnnamedPipeObject':
                final_malicious_entities.append(test_node_map[e])  # 添加节点ID
                if e in id_nodename_map:  # 如果有名称映射
                    malicious_names.append(id_nodename_map[e])
                    f.write('{}\t{}\n'.format(e, id_nodename_map[e]))  # 写入UUID和名称
                else:
                    malicious_names.append(e)
                    f.write('{}\t{}\n'.format(e, e))  # 写入UUID
    else:
        # 如果没有名称和类型映射文件
        f = open('../data/{}/malicious_names.txt'.format(dataset), 'w', encoding='utf-8')
        final_malicious_entities = []
        malicious_names = []
        for e in malicious_entities:
            if e in test_node_map:
                final_malicious_entities.append(test_node_map[e])
                malicious_names.append(e)
                f.write('{}\t{}\n'.format(e, e))

    # 保存处理后的数据
    pkl.dump((final_malicious_entities, malicious_names), open('../data/{}/malicious.pkl'.format(dataset), 'wb'))  # 恶意实体信息
    pkl.dump([nx.node_link_data(train_g) for train_g in train_gs], open('../data/{}/train.pkl'.format(dataset), 'wb'))  # 训练集图
    pkl.dump([nx.node_link_data(test_g) for test_g in test_gs], open('../data/{}/test.pkl'.format(dataset), 'wb'))  # 测试集图


if __name__ == '__main__':  # 主程序入口
    parser = argparse.ArgumentParser(description='CDM Parser')  # 创建命令行解析器
    parser.add_argument("--dataset", type=str, default="trace")  # 数据集参数
    args = parser.parse_args()  # 解析命令行参数
    if args.dataset not in ['trace', 'theia', 'cadets']:  # 验证数据集名称
        raise NotImplementedError  # 不支持的数据集
    read_graphs(args.dataset)  # 执行图读取和处理

