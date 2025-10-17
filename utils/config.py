import argparse
import yaml  # 添加YAML支持
import os  # 添加路径处理支持


def load_yaml_config(config_path):
    """
    加载YAML配置文件 - 支持HTK-GAE配置文件加载
    
    Args:
        config_path: YAML配置文件路径
        
    Returns:
        config_dict: 配置参数字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return config_dict


def build_args():
    """
    构建MAGIC模型的配置参数
    支持命令行参数和YAML配置文件两种方式
    根据论文第5节Implementation中的超参数设置
    """
    parser = argparse.ArgumentParser(description="MAGIC")
    
    # 添加配置文件参数 - 支持YAML配置文件
    parser.add_argument("--config", type=str, default=None,
                        help="YAML配置文件路径，如configs/htk_gae_theia.yaml")
    
    # 数据集选择 - 支持论文中评估的三类数据集
    parser.add_argument("--dataset", type=str, default="wget",
                        help="数据集选择: wget(Unicorn Wget), streamspot(StreamSpot), trace/theia/cadets(DARPA E3)")
    
    # 设备配置 - GPU加速训练
    parser.add_argument("--device", type=int, default=-1,
                        help="GPU设备ID，-1表示使用CPU，论文显示GPU可提供51倍加速")
    
    # 多GPU训练配置
    parser.add_argument("--use_multi_gpu", action="store_true", default=False,
                        help="启用多GPU训练，支持数据并行和分布式训练")
    
    parser.add_argument("--multi_gpu_strategy", type=str, default="dataparallel",
                        choices=["dataparallel", "distributed", "graph_split", "auto"],
                        help="多GPU并行策略：dataparallel(数据并行), distributed(分布式), graph_split(图分割), auto(自动选择)")
    
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=None,
                        help="指定使用的GPU ID列表，如 --gpu_ids 0 1 2 3")
    
    
    # 优化器学习率 - 论文第5节中设置为0.001
    parser.add_argument("--lr", type=float, default=0.001,
                        help="学习率，用于图表示模块的自监督训练")
    
    # 权重衰减 - L2正则化防止过拟合
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="权重衰减系数，论文中设为5×10^-4")
    
    # GAT网络的LeakyReLU负斜率 - 图注意力网络的激活函数参数
    parser.add_argument("--negative_slope", type=float, default=0.2,
                        help="GAT中LeakyReLU的负斜率，影响注意力机制的敏感性")
    
    # 节点掩码率 - 图掩码自编码器的核心参数
    parser.add_argument("--mask_rate", type=float, default=0.5,
                        help="节点掩码比例，论文4.2.1节，用于掩码特征重构训练")
    
    # 缩放损失函数的幂指数 - 论文4.2.3节的γ参数
    parser.add_argument("--alpha_l", type=float, default=3, 
                        help="缩放余弦损失的幂指数γ，控制难易样本的学习速度")
    
    # 优化器类型
    parser.add_argument("--optimizer", type=str, default="adam",
                        help="优化器选择，Adam适合图神经网络训练")
    
    # 损失函数类型 - 缩放余弦误差
    parser.add_argument("--loss_fn", type=str, default='sce',
                        help="损失函数类型，sce表示缩放余弦误差(Scaled Cosine Error)")
    
    # 图池化方法 - 生成系统状态嵌入
    parser.add_argument("--pooling", type=str, default="mean",
                        help="图池化方法，论文4.2.2节用平均池化生成系统状态嵌入")
    
    # ========== HTK-GAE特定参数 ==========
    # 是否使用HTK-GAE
    parser.add_argument("--use_htk_gae", action='store_true', default=False,
                        help="是否使用HTK-GAE层次化拓扑掩码策略")
    
    # 多视角数量
    parser.add_argument("--mask_view", type=int, default=3,
                        help="HTK-GAE多视角掩码数量")
    
    # 掩码预生成
    parser.add_argument("--mask_pre_generation", action='store_true', default=False,
                        help="是否预生成HTK-GAE掩码")
    
    # 子图正则化
    parser.add_argument("--subgraph_regularization", action='store_true', default=False,
                        help="是否使用HTK-GAE细粒度子图正则化")
    
    # 掩码策略权重
    parser.add_argument("--global_mask_weight", type=float, default=0.2,
                        help="HTK-GAE全局感知掩码权重")
    parser.add_argument("--local_mask_weight", type=float, default=0.3,
                        help="HTK-GAE局部感知掩码权重")
    parser.add_argument("--element_mask_weight", type=float, default=0.5,
                        help="HTK-GAE元素感知掩码权重")
    
    # 子图正则化参数
    parser.add_argument("--subgraph_temperature", type=float, default=1.0,
                        help="HTK-GAE子图正则化温度参数")
    parser.add_argument("--subgraph_lambda", type=float, default=0.1,
                        help="HTK-GAE子图正则化权重")
    
    # 掩码策略选择 - 论文第3.2节"Three-level Masking Strategy"
    parser.add_argument("--use_independent_masking", action='store_true', default=True,
                        help="是否使用独立掩码生成策略，True为独立生成，False为基于锚点视角")
    
    # 掩码缓存参数
    parser.add_argument("--mask_cache_size", type=int, default=100,
                        help="HTK-GAE掩码缓存大小")
    parser.add_argument("--mask_cache_dir", type=str, default="./mask_cache",
                        help="HTK-GAE掩码缓存目录")
    
    # 解析命令行参数
    args = parser.parse_args()
    
    # 如果指定了配置文件，则加载YAML配置并覆盖命令行参数
    if args.config is not None:
        config_dict = load_yaml_config(args.config)
        
        # 智能类型转换和配置应用
        for key, value in config_dict.items():
            if hasattr(args, key):
                # 获取原始参数的类型信息
                original_value = getattr(args, key)
                original_type = type(original_value)
                
                # 智能类型转换
                try:
                    if original_type == bool:
                        # 布尔值转换
                        if isinstance(value, str):
                            converted_value = value.lower() in ('true', '1', 'yes', 'on')
                        else:
                            converted_value = bool(value)
                    elif original_type == int:
                        # 整数转换
                        converted_value = int(value)
                    elif original_type == float:
                        # 浮点数转换
                        converted_value = float(value)
                    elif original_type == str:
                        # 字符串转换
                        converted_value = str(value)
                    elif original_type == list:
                        # 列表转换
                        if isinstance(value, str):
                            # 处理逗号分隔的字符串
                            converted_value = [item.strip() for item in value.split(',')]
                        else:
                            converted_value = list(value) if value is not None else []
                    else:
                        # 其他类型保持原样
                        converted_value = value
                    
                    setattr(args, key, converted_value)
                    print(f"配置覆盖: {key} = {converted_value} (类型: {type(converted_value).__name__})")
                    
                except (ValueError, TypeError) as e:
                    print(f"警告: 配置参数 {key} 类型转换失败 ({value} -> {original_type.__name__}): {e}")
                    print(f"保持原始值: {key} = {original_value}")
            else:
                # 对于新增的参数，动态添加属性
                setattr(args, key, value)
                print(f"新增配置: {key} = {value} (类型: {type(value).__name__})")
    
    return args
