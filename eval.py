#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MAGIC模型评估脚本
使用严格的线程控制和内存管理避免段错误
"""

import os
import torch
import warnings
import numpy as np
import gc
import psutil
import signal
import sys

# 在导入任何数值计算库之前设置环境变量（论文第6.2节实验设置）
# 移除线程数限制，使用系统默认设置

warnings.filterwarnings('ignore')

# 设置信号处理器，在段错误时提供更多信息
def signal_handler(signum, frame):
    print(f"收到信号 {signum}，程序异常退出")
    print(f"当前内存使用: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
    sys.exit(1)

signal.signal(signal.SIGSEGV, signal_handler)

# 现在导入其他库
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from model.autoencoder import build_model
from utils.poolers import Pooling
from utils.utils import set_random_seed
from model.eval import batch_level_evaluation, evaluate_entity_level_using_knn
from utils.config import build_args




def main(main_args):
    """
    MAGIC模型评估主函数
    实现论文第4.3节Detection Module的异常检测流程
    """
    print("开始MAGIC模型评估...")
    
    # 强制垃圾回收
    gc.collect()
    
    # 设备配置
    device = main_args.device if main_args.device >= 0 else "cpu"
    device = torch.device(device)
    dataset_name = main_args.dataset
    
    # 根据数据集设置模型参数（与训练时保持一致）
    # 注意：如果配置文件中指定了num_hidden和num_layers，则使用配置文件的值
    # 否则使用默认值
    if not hasattr(main_args, 'num_hidden') or main_args.num_hidden is None:
        if dataset_name in ['streamspot', 'wget']:
            # 批量级检测数据集
            main_args.num_hidden = 256      # 嵌入维度d=256
            main_args.num_layers = 4        # GAT层数l=4
        elif dataset_name == 'theia':
            # Theia数据集：使用HTK-GAE增强
            main_args.num_hidden = 64       # 嵌入维度d=64（实体级检测，节省资源）
            main_args.num_layers = 3        # GAT层数l=3
            # HTK-GAE参数（必须与训练时保持一致，确保模型结构一致和权重加载兼容性）
            main_args.use_htk_gae = True           # 启用HTK-GAE层次化拓扑掩码
            main_args.mask_view = 3                # 多视角掩码数量
            main_args.mask_pre_generation = True   # 启用掩码预生成
            main_args.subgraph_regularization = True  # 启用细粒度子图正则化
            main_args.mask_rate = 0.5              # 节点掩码率（与训练时保持一致）
        else:
            # 其他实体级检测数据集（trace, cadets）
            main_args.num_hidden = 64       # 嵌入维度d=64（实体级检测，节省资源）
            main_args.num_layers = 3        # GAT层数l=3
    
    set_random_seed(0)  # 确保可重现性

    # ========== 批量级检测评估 ==========
    # 针对StreamSpot和Unicorn Wget数据集
    if dataset_name == 'streamspot' or dataset_name == 'wget':
        print("开始批量级检测评估...")
        # 导入批量级特有的函数
        from utils.loaddata import transform_graph
        
        # 加载数据集
        dataset = load_batch_level_dataset(dataset_name)
        n_node_feat = dataset['n_feat']    # 节点特征维度
        n_edge_feat = dataset['e_feat']    # 边特征维度
        
        # 设置模型参数
        main_args.n_dim = n_node_feat
        main_args.e_dim = n_edge_feat
        
        # 构建并加载训练好的模型
        model = build_model(main_args)
        model.load_state_dict(torch.load("./checkpoints/checkpoint-{}.pt".format(dataset_name), map_location=device))
        
        # 检查CUDA可用性，如果DGL不支持CUDA则使用CPU
        try:
            # 测试DGL CUDA支持 - 使用批量级数据集
            test_data = load_batch_level_dataset(dataset_name)
            test_g = transform_graph(test_data['dataset'][0][0], n_node_feat, n_edge_feat)
            test_g = test_g.to(device)
            del test_g
            # 如果成功，将模型移到指定设备
            model = model.to(device)
            actual_device = device
            print(f"使用设备: {device}")
        except Exception as e:
            print(f"警告：DGL不支持CUDA，切换到CPU模式: {e}")
            model = model.to('cpu')
            actual_device = 'cpu'
        
        # 图池化器 - 论文4.2.2节，用于生成系统状态嵌入 仅限图级数据集
        pooler = Pooling(main_args.pooling)
        
        # 执行批量级检测评估 - 论文第2.3节Multi-granularity Detection
        # 使用KNN异常检测方法评估系统状态嵌入
        test_auc, test_std = batch_level_evaluation(model, pooler, actual_device, ['knn'], args.dataset, main_args.n_dim,
                                                    main_args.e_dim)
    
    # ========== 实体级检测评估 ==========
    # 针对DARPA E3数据集（Trace, THEIA, CADETS）
    else:
        print("开始实体级检测评估...")
        # 加载元数据
        metadata = load_metadata(dataset_name)
        main_args.n_dim = metadata['node_feature_dim']  # 节点特征维度
        main_args.e_dim = metadata['edge_feature_dim']  # 边特征维度
        
        # 构建并加载训练好的模型
        model = build_model(main_args)
        model.load_state_dict(torch.load("./checkpoints/checkpoint-{}.pt".format(dataset_name), map_location=device))
        
        # 检查CUDA可用性，如果DGL不支持CUDA则使用CPU
        try:
            # 测试DGL CUDA支持
            test_g = load_entity_level_dataset(dataset_name, 'train', 0)
            test_g = test_g.to(device)
            del test_g
            # 如果成功，将模型移到指定设备
            model = model.to(device)
            actual_device = device
            print(f"使用设备: {device}")
        except Exception as e:
            print(f"警告：DGL不支持CUDA，切换到CPU模式: {e}")
            model = model.to('cpu')
            actual_device = 'cpu'
        
        model.eval()  # 设置为评估模式
        
        # 获取恶意实体标签和数据集大小
        malicious, _ = metadata['malicious']  # 恶意实体索引
        n_train = metadata['n_train']         # 训练样本数
        n_test = metadata['n_test']           # 测试样本数

        with torch.no_grad():
            # ========== 提取训练集嵌入（良性行为建模）==========
            # 论文4.3节：检测模块需要记忆良性系统行为的嵌入
            print("提取训练集嵌入...")
            x_train = []
            train_types = []
            for i in range(n_train):
                g = load_entity_level_dataset(dataset_name, 'train', i)
                # 将图移动到与模型相同的设备
                g = g.to(actual_device)
                # 使用训练好的编码器生成节点嵌入,只做这一个操作，model(g)进行的是掩码+生成嵌入
                emb = model.embed(g).cpu().numpy()
                x_train.append(emb)
                # 收集类型（与嵌入顺序一致）
                train_types.append(g.ndata["type"].cpu().numpy())
                del g  # 释放内存
            x_train = np.concatenate(x_train, axis=0)  # 所有训练节点嵌入
            train_types = np.concatenate(train_types, axis=0)
            print(f"训练集嵌入形状: {x_train.shape}")
            
            # 强制垃圾回收
            gc.collect()
            
            # ========== 提取测试集嵌入 ==========
            print("提取测试集嵌入...")
            skip_benign = 0  # 跳过的良性节点数（避免训练测试重叠）
            x_test = []
            test_types = []
            for i in range(n_test):
                g = load_entity_level_dataset(dataset_name, 'test', i)
                # 将图移动到与模型相同的设备
                g = g.to(actual_device)
                # 排除训练样本，避免数据泄露
                if i != n_test - 1:
                    skip_benign += g.number_of_nodes() #统计测试集中良性节点的总数 简化操作
                # 生成测试节点嵌入
                emb = model.embed(g).cpu().numpy() #收集单个图的嵌入向量
                x_test.append(emb)
                test_types.append(g.ndata["type"].cpu().numpy())
                del g  # 释放内存
            x_test = np.concatenate(x_test, axis=0)  # 所有测试节点嵌入 （集合中套集合 变成 集合）
            test_types = np.concatenate(test_types, axis=0)
            print(f"测试集嵌入形状: {x_test.shape}")
            
            # 强制垃圾回收
            gc.collect()

            # ========== 构建测试标签 ==========
            print("构建测试标签...")
            n = x_test.shape[0]           # 测试集嵌入向量的总数量
            y_test = np.zeros(n)          # 初始化为良性标签（0）
            y_test[malicious] = 1.0       # 设置恶意实体标签（1） ground truth
            
            malicious_dict = {}#索引与序号
            for i, m in enumerate(malicious):
                malicious_dict[m] = i#将 “恶意实体原始索引 m” 映射到 “序号 i”，形成键值对字典， malicious_dict = {105:0, 312:1, 508:2}。

            # ========== 排除训练样本重叠 ==========
            # 确保测试集不包含训练样本，保证评估公正性
            print("排除训练样本重叠...")
            test_idx = []
            for i in range(x_test.shape[0]):
                if i >= skip_benign or y_test[i] == 1.0:  # 保留测试样本或恶意样本
                    test_idx.append(i)
            
            result_x_test = x_test[test_idx]    # 最终测试嵌入 x_test测试集嵌入
            result_y_test = y_test[test_idx]    # 最终测试标签 从测试集的所有节点中筛选出需重点评估的节点
            result_test_types = test_types[test_idx]
            del x_test, y_test  # 释放内存
            
            print(f"最终测试集形状: {result_x_test.shape}")
            print(f"恶意样本数量: {np.sum(result_y_test)}")
            
            # 强制垃圾回收
            gc.collect()   
            
            # ========== 执行KNN异常检测 ==========
            # 论文4.3节：使用K-D树和KNN方法进行异常检测
            # 计算测试嵌入与训练嵌入（良性行为）的距离，识别异常
            print("执行KNN异常检测...")
            test_auc, test_std, _, _ = evaluate_entity_level_using_knn(
                dataset_name, x_train, result_x_test, result_y_test,
                train_types=train_types, test_types=result_test_types)
    
    # 输出评估结果 - AUC（Area Under Curve）是APT检测的主要评估指标
    print(f"#Test_AUC: {test_auc:.4f}±{test_std:.4f}")
    
    # 最终垃圾回收
    gc.collect()
    return


if __name__ == '__main__':
    args = build_args()
    main(args)
