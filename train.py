import os
import random
import torch
import warnings
from tqdm import tqdm
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from model.autoencoder import build_model
from torch.utils.data.sampler import SubsetRandomSampler
from dgl.dataloading import GraphDataLoader
from model.train import batch_level_train
from utils.utils import set_random_seed, create_optimizer
from utils.config import build_args
# 多GPU相关导入已删除，仅支持单GPU训练
warnings.filterwarnings('ignore')


def extract_dataloaders(entries, batch_size):
    """
    构建数据加载器
    用于批量级检测的训练数据准备
    """
    random.shuffle(entries)  # 随机打乱训练数据
    train_idx = torch.arange(len(entries))
    train_sampler = SubsetRandomSampler(train_idx)
    train_loader = GraphDataLoader(entries, batch_size=batch_size, sampler=train_sampler)
    return train_loader


def main(main_args):
    """
    MAGIC模型训练主函数 - 单GPU训练
    根据论文第3节MAGIC Overview的训练流程实现
    
    Args:
        main_args: 训练参数
    """
    # 单GPU/CPU训练配置
    if isinstance(main_args.device, int) and main_args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{main_args.device}')
        print(f"单GPU训练模式: {device}")
    elif isinstance(main_args.device, str) and main_args.device.lower() == 'cpu':
        device = torch.device('cpu')
        print("使用CPU设备")
    else:
        device = torch.device('cpu')
        print("使用CPU设备")
    
    dataset_name = main_args.dataset
    
    # 根据不同数据集设置超参数
    # 论文第5节Implementation和第6节Evaluation中的设置
    if dataset_name == 'streamspot':
        # StreamSpot数据集：批量级检测，相对简单
        main_args.num_hidden = 256      # 嵌入维度d=256（批量级检测）
        main_args.max_epoch = 5         # 训练轮数较少，数据集较小
        main_args.num_layers = 4        # GAT层数l=4
    elif dataset_name == 'wget':
        # Unicorn Wget数据集：批量级检测，最困难的数据集
        main_args.num_hidden = 256      # 嵌入维度d=256（批量级检测）
        main_args.max_epoch = 2         # 训练轮数很少，数据集很大
        main_args.num_layers = 4        # GAT层数l=4
    elif dataset_name in ['theia', 'trace', 'cadets']:
        # DARPA E3数据集：实体级检测（包括Theia）
        main_args.num_hidden = 64       # 嵌入维度d=64（实体级检测，节省资源）
        main_args.max_epoch = 50        # 训练轮数较多，需要充分学习
        main_args.num_layers = 3        # GAT层数l=3
        # Theia数据集：支持HTK-GAE增强（参数从配置文件或命令行读取）
        if dataset_name == 'theia':
            if not hasattr(main_args, 'use_htk_gae') or not main_args.use_htk_gae:
                main_args.use_htk_gae = True  # 默认使用HTK-GAE
            if not hasattr(main_args, 'mask_view'):
                main_args.mask_view = 3
            if not hasattr(main_args, 'mask_pre_generation'):
                main_args.mask_pre_generation = True
            if not hasattr(main_args, 'subgraph_regularization'):
                main_args.subgraph_regularization = True
            if not hasattr(main_args, 'mask_rate'):
                main_args.mask_rate = 0.5  # HTK-GAE推荐的掩码率
    else:
        # DARPA E3数据集：实体级检测
        main_args.num_hidden = 64       # 嵌入维度d=64（实体级检测，节省资源）
        main_args.max_epoch = 50        # 训练轮数较多，需要充分学习
        main_args.num_layers = 3        # GAT层数l=3
    
    set_random_seed(0)  # 设置随机种子确保可重现性

    # 批量级检测训练流程（StreamSpot和Unicorn Wget）
    if dataset_name in ['streamspot', 'wget']:
        # 设置批大小
        if dataset_name == 'streamspot':
            batch_size = 12  # StreamSpot较小，可以批量处理，同时处理12张图
        else:
            batch_size = 1   # Wget数据集很大，只能单个处理
        
        # 加载批量级数据集
        dataset = load_batch_level_dataset(dataset_name)
        n_node_feat = dataset['n_feat']    # 节点特征维度
        n_edge_feat = dataset['e_feat']    # 边特征维度
        graphs = dataset['dataset']        # 溯源图数据
        train_index = dataset['train_index']  # 训练索引
        
        # 设置模型参数
        main_args.n_dim = n_node_feat #代码内部根据数据集动态计算的参数
        main_args.e_dim = n_edge_feat
        
        # 构建MAGIC模型 - 论文第4节Design Details
        model = build_model(main_args)#初始化模型的各层结构 维度空间等
        model = model.to(device)
        print("单GPU训练模式")
        
        # HTK-GAE掩码预生成（如果启用）
        if hasattr(main_args, 'use_htk_gae') and main_args.use_htk_gae and hasattr(model, 'mask_cache') and model.mask_cache is not None:
            print("检查HTK-GAE掩码缓存...")
            # 先尝试从磁盘加载缓存
            if model.mask_cache.load_masks_from_disk():
                print("✓ 成功加载HTK-GAE掩码缓存")
            else:
                print("缓存不存在，开始HTK-GAE掩码预生成...")
                # 使用第一个图进行掩码预生成
                sample_graph = graphs[train_index[0]]
                model.mask_cache.pre_generate_masks(sample_graph, num_masks=50)  # 从100减少到50
                print("HTK-GAE掩码预生成完成！")
        
        # 创建优化器
        optimizer = create_optimizer(main_args.optimizer, model, main_args.lr, main_args.weight_decay)
        
        # 执行批量级训练 - 论文4.2节图表示模块的自监督学习
        model = batch_level_train(model, graphs, (extract_dataloaders(train_index, batch_size)),#更新模型参数
                                  optimizer, main_args.max_epoch, device, main_args.n_dim, main_args.e_dim)
        
        # 保存训练好的模型参数
        torch.save(model.state_dict(), "./checkpoints/checkpoint-{}.pt".format(dataset_name))
    
    # 实体级检测训练流程（DARPA E3数据集）
    else:  # 包括theia, trace, cadets等E3数据集
        # 加载元数据信息
        metadata = load_metadata(dataset_name)
        main_args.n_dim = metadata['node_feature_dim']  # 节点特征维度
        main_args.e_dim = metadata['edge_feature_dim']  # 边特征维度
        
        # 构建MAGIC模型
        model = build_model(main_args)
        model = model.to(device)
        model.train()
        print("实体级训练 - 单GPU模式")
        
        # HTK-GAE掩码预生成（如果启用）- 论文第5节"Multi-GPU Mask Pre-generation"
        if hasattr(main_args, 'use_htk_gae') and main_args.use_htk_gae and hasattr(model, 'mask_cache') and model.mask_cache is not None:
            print("检查HTK-GAE掩码缓存...")
            
            if model.mask_cache.load_masks_from_disk():
                print("✓ 成功加载HTK-GAE掩码缓存")
            else:
                print("缓存不存在，开始HTK-GAE掩码预生成...")
                # 使用第一个训练图进行掩码预生成
                sample_g = load_entity_level_dataset(dataset_name, 'train', 0)
                
                # 单GPU设备处理
                if torch.cuda.is_available() and device.type == 'cuda':
                    try:
                        sample_g = sample_g.to(device)
                    except Exception as e:
                        print(f"警告：无法将图移动到GPU，使用CPU: {e}")
                        device = torch.device('cpu')
                        model = model.to(device)
                model.mask_cache.pre_generate_masks(sample_g, num_masks=main_args.mask_cache_size)  # 使用配置文件中的掩码缓存大小
                print("HTK-GAE掩码预生成完成！")
        
        # 创建优化器
        optimizer = create_optimizer(main_args.optimizer, model, main_args.lr, main_args.weight_decay)
        
        # 内存优化设置
        if hasattr(main_args, 'memory_optimization') and main_args.memory_optimization:
            print("启用内存优化模式...")
            # 设置梯度检查点
            if hasattr(main_args, 'gradient_checkpointing') and main_args.gradient_checkpointing:
                print("启用梯度检查点，以时间换空间")
                torch.backends.cudnn.benchmark = False  # 禁用cudnn自动优化
            # 设置清理缓存间隔
            clear_cache_interval = getattr(main_args, 'clear_cache_interval', 5)
        
        # 训练循环 - 逐个处理大规模溯源图
        epoch_iter = tqdm(range(main_args.max_epoch))#创建一个可视化的训练进度条，用于直观展示训练过程中 “轮次（epoch）” 的进度。
        n_train = metadata['n_train']  # 训练样本数量
        
        for epoch in epoch_iter:
            epoch_loss = 0.0
            
            # 逐个加载训练图进行训练（内存效率考虑）
            for i in range(n_train):
                g = load_entity_level_dataset(dataset_name, 'train', i)
                
                # 单GPU设备处理
                if torch.cuda.is_available() and device.type == 'cuda':
                    try:
                        g = g.to(device)
                    except Exception as e:
                        print(f"警告：无法将图移动到GPU，使用CPU: {e}")
                        device = torch.device('cpu')
                        model = model.to(device)
                
                model.train()
                
                # 前向传播 - 图掩码自编码器的损失计算
                # 包括掩码特征重构损失和基于样本的结构重构损失
                loss = model.compute_loss(g, store_structural_loss=True)
                loss /= n_train  # 平均损失
                
                # 反向传播和参数更新
                optimizer.zero_grad()
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()
                
                del g  # 释放GPU内存
                
                # 内存优化：定期清理GPU缓存
                if hasattr(main_args, 'memory_optimization') and main_args.memory_optimization:
                    if (i + 1) % getattr(main_args, 'clear_cache_interval', 5) == 0:
                        torch.cuda.empty_cache()  # 单GPU清理
            
            # 内存优化：每个epoch结束后清理缓存
            if hasattr(main_args, 'memory_optimization') and main_args.memory_optimization:
                torch.cuda.empty_cache()  # 单GPU清理
            
            epoch_iter.set_description(f"Epoch {epoch} | train_loss: {epoch_loss:.4f}")
        
        # 保存训练好的模型参数
        torch.save(model.state_dict(), "./checkpoints/checkpoint-{}.pt".format(dataset_name))
        
        # 清理之前的检测结果缓存
        save_dict_path = './eval_result/{}/distance_save_{}.pkl'.format(dataset_name, dataset_name)
        if os.path.exists(save_dict_path):
            os.unlink(save_dict_path)
    return


if __name__ == '__main__':
    args = build_args()
    
    # 单GPU训练
    main(args)
