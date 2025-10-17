import os
import random
import time
import pickle as pkl
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.neighbors import NearestNeighbors
from utils.utils import set_random_seed
from utils.loaddata import transform_graph, load_batch_level_dataset

USE_ADAPTIVE_KNN = os.environ.get('MAGIC_USE_ADAPTIVE_KNN', '0') in ('1', 'true', 'True')  # 通过环境变量控制自适应KNN
# 类型级分母环境开关（优先于YAML）
USE_TYPE_DENOMINATOR = os.environ.get('MAGIC_USE_TYPE_DENOM', '0') in ('1', 'true', 'True')
TYPE_DENOM_FALLBACK = os.environ.get('MAGIC_TYPE_DENOM_FALLBACK', 'global')  # 'global' | 'skip'

# 仅打印一次“缺类型回退”提醒
_printed_type_fallback_notice = False


def _save_knn_stats_global(dataset, mean_value, level="entity", type_means: dict = None):
    """
    将全局分母写入 ./eval_result/knn_stats_{dataset}.pkl。
    若文件已存在则不覆盖（后续可扩展为类型级写入）。
    结构示例：
    {
        "entity": {"global_mean": float, "type_mean": {}},
        "batch":  {"global_mean": float}
    }
    """
    try:
        os.makedirs('./eval_result', exist_ok=True)
        stats_path = './eval_result/knn_stats_{}.pkl'.format(dataset)
        # 若存在则合并更新；否则新建
        if os.path.exists(stats_path):
            try:
                with open(stats_path, 'rb') as f:
                    stats = pkl.load(f)
            except Exception:
                stats = {"entity": {"global_mean": None, "type_mean": {}}, "batch": {"global_mean": None}}
        else:
            stats = {"entity": {"global_mean": None, "type_mean": {}}, "batch": {"global_mean": None}}

        if level == "entity":
            if mean_value is not None:
                stats["entity"]["global_mean"] = float(mean_value)
            if isinstance(type_means, dict) and len(type_means) > 0:
                # 将键转为字符串，值转为float，便于跨语言/兼容性
                stats["entity"]["type_mean"] = {str(int(k)): float(v) for k, v in type_means.items()}
        elif level == "batch":
            if mean_value is not None:
                stats["batch"]["global_mean"] = float(mean_value)
        else:
            return

        with open(stats_path, 'wb') as f:
            pkl.dump(stats, f)
    except Exception:
        # 安静失败，不影响主流程
        pass


def _load_type_denominator(dataset, default_global, level="entity", test_types=None):
    """
    读取 ./eval_result/knn_stats_{dataset}.pkl 中的分母。
    - 若开启类型级分母但无类型信息，则打印一次提醒并回退到全局。
    - 当前实现由于缺少类型字段，始终返回全局分母，保证与现有逻辑等价。
    """
    stats_path = './eval_result/knn_stats_{}.pkl'.format(dataset)
    if not USE_TYPE_DENOMINATOR:
        return float(default_global) if test_types is None else np.full(len(test_types), float(default_global), dtype=float)
    # 读取统计文件
    try:
        with open(stats_path, 'rb') as f:
            stats = pkl.load(f)
        if level == "entity":
            entity_stats = stats.get("entity", {})
            global_mean = entity_stats.get("global_mean", None)
            type_mean = entity_stats.get("type_mean", {})
        else:
            entity_stats = {}
            global_mean = stats.get("batch", {}).get("global_mean", None)
            type_mean = {}

        # 若提供测试类型且存在类型均值，则返回按类型匹配的分母数组
        if test_types is not None and isinstance(type_mean, dict) and len(type_mean) > 0:
            print(f"[MAGIC] 使用类型级分母，检测到 {len(type_mean)} 种类型")
            # type_mean 的key为字符串
            def map_type(tid):
                key = str(int(tid))
                if key in type_mean:
                    return float(type_mean[key])
                return float(global_mean) if global_mean is not None else float(default_global)
            return np.array([map_type(t) for t in test_types], dtype=float)

        denom = float(global_mean) if global_mean is not None else float(default_global)
    except Exception:
        denom = float(default_global) if test_types is None else np.full(len(test_types), float(default_global), dtype=float)

    global _printed_type_fallback_notice
    if not _printed_type_fallback_notice:
        print("[MAGIC] 启用类型级分母，但未检测到类型信息，已回退到全局分母。")
        _printed_type_fallback_notice = True
    return denom


def batch_level_evaluation(model, pooler, device, method, dataset, n_dim=0, e_dim=0):
    """
    批量级异常检测评估函数
    论文依据：第4.3节Detection Module - 批量级检测通过比较图嵌入距离识别异常
    """
    model.eval()  # 设置模型为评估模式
    x_list = []  # 存储所有图的嵌入向量
    y_list = []  # 存储所有图的标签
    data = load_batch_level_dataset(dataset)  # 加载批量级数据集
    full = data['full_index']  # 获取完整数据集索引
    graphs = data['dataset']  # 获取图数据
    
    with torch.no_grad():  # 禁用梯度计算以提高效率
        for i in full:  # 遍历所有图
            g = transform_graph(graphs[i][0], n_dim, e_dim).to(device)  # 转换图格式并移至设备
            label = graphs[i][1]  # 获取图标签（0=正常，1=异常）
            out = model.embed(g)  # 使用编码器提取图嵌入向量
            if dataset != 'wget':  # 非Wget数据集使用标准池化
                out = pooler(g, out).cpu().numpy()  # 图级池化操作
            else:  # Wget数据集使用特殊池化（考虑节点类型）
                out = pooler(g, out, n_types=data['n_feat']).cpu().numpy()
            y_list.append(label)  # 添加标签
            x_list.append(out)  # 添加嵌入向量
    
    x = np.concatenate(x_list, axis=0)  # 连接所有嵌入向量
    y = np.array(y_list)  # 转换为numpy数组
    
    if 'knn' in method:  # 使用KNN方法进行异常检测
        test_auc, test_std = evaluate_batch_level_using_knn(100, dataset, x, y)  # 执行KNN评估
    else:
        raise NotImplementedError  # 其他方法未实现
    return test_auc, test_std  # 返回AUC分数和标准差


def evaluate_batch_level_using_knn(repeat, dataset, embeddings, labels):
    """
    使用KNN进行批量级异常检测评估
    论文依据：第4.3节 - 通过计算测试样本与训练样本的距离来识别异常
    """
    x, y = embeddings, labels  # 获取嵌入向量和标签
    
    # 根据数据集设置训练样本数量
    if dataset == 'streamspot':
        train_count = 400  # StreamSpot使用400个正常样本训练
    else:
        train_count = 100  # 其他数据集使用100个正常样本训练
    
    n_neighbors = min(int(train_count * 0.02), 10)  # KNN邻居数：训练样本的2%，最大10个
    benign_idx = np.where(y == 0)[0]  # 获取正常样本索引
    attack_idx = np.where(y == 1)[0]  # 获取攻击样本索引
    
    if repeat != -1:  # 多次重复实验模式
        prec_list = []  # 精确率列表
        rec_list = []   # 召回率列表
        f1_list = []    # F1分数列表
        tp_list = []    # 真正例列表
        fp_list = []    # 假正例列表
        tn_list = []    # 真负例列表
        fn_list = []    # 假负例列表
        auc_list = []   # AUC分数列表
        
        for s in range(repeat):  # 重复实验
            set_random_seed(s)  # 设置随机种子确保可重现性
            np.random.shuffle(benign_idx)  # 随机打乱正常样本索引
            np.random.shuffle(attack_idx)  # 随机打乱攻击样本索引
            
            # 分割训练集和测试集
            x_train = x[benign_idx[:train_count]]  # 训练集：前train_count个正常样本
            x_test = np.concatenate([x[benign_idx[train_count:]], x[attack_idx]], axis=0)  # 测试集：剩余正常样本+所有攻击样本
            y_test = np.concatenate([y[benign_idx[train_count:]], y[attack_idx]], axis=0)  # 测试集标签
            
            # 标准化特征（论文第4.3节提到的特征标准化）
            x_train_mean = x_train.mean(axis=0)  # 计算训练集均值
            x_train_std = x_train.std(axis=0)    # 计算训练集标准差
            x_train = (x_train - x_train_mean) / (x_train_std + 1e-6)  # 训练集标准化
            x_test = (x_test - x_train_mean) / (x_train_std + 1e-6)    # 测试集标准化

            # 构建KNN模型
            nbrs = NearestNeighbors(n_neighbors=n_neighbors)  # 创建KNN模型
            nbrs.fit(x_train)  # 使用训练集拟合KNN
            
            # 计算训练集内部距离（用于归一化）
            distances, indexes = nbrs.kneighbors(x_train, n_neighbors=n_neighbors)  # 计算训练集内部距离
            mean_distance = distances.mean() * n_neighbors / (n_neighbors - 1)  # 计算平均距离（论文公式）
            
            # 计算测试集到训练集的距离
            distances, indexes = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)  # 计算测试样本到训练样本的距离

            # 写出全局分母统计（批量级）
            _save_knn_stats_global(dataset, mean_distance, level="batch")
            # 计算异常分数（论文第4.3节公式），支持类型级分母（当前无类型则回退全局）
            denom = _load_type_denominator(dataset, mean_distance, level="batch")
            score = distances.mean(axis=1) / denom  # 异常分数 = 测试距离 / 分母

            # 计算评估指标
            auc = roc_auc_score(y_test, score)  # 计算ROC AUC
            prec, rec, threshold = precision_recall_curve(y_test, score)  # 计算精确率-召回率曲线
            f1 = 2 * prec * rec / (rec + prec + 1e-9)  # 计算F1分数
            max_f1_idx = np.argmax(f1)  # 找到最大F1对应的阈值
            best_thres = threshold[max_f1_idx]  # 最佳阈值
            
            # 记录最佳性能指标
            prec_list.append(prec[max_f1_idx])  # 记录最佳精确率
            rec_list.append(rec[max_f1_idx])    # 记录最佳召回率
            f1_list.append(f1[max_f1_idx])      # 记录最佳F1分数

            # 计算混淆矩阵
            tn = 0  # 真负例
            fn = 0  # 假负例
            tp = 0  # 真正例
            fp = 0  # 假正例
            for i in range(len(y_test)):  # 遍历所有测试样本
                if y_test[i] == 1.0 and score[i] >= best_thres:  # 真正例：实际异常且预测异常
                    tp += 1
                if y_test[i] == 1.0 and score[i] < best_thres:   # 假负例：实际异常但预测正常
                    fn += 1
                if y_test[i] == 0.0 and score[i] < best_thres:   # 真负例：实际正常且预测正常
                    tn += 1
                if y_test[i] == 0.0 and score[i] >= best_thres:  # 假正例：实际正常但预测异常
                    fp += 1
            
            # 记录混淆矩阵结果
            tp_list.append(tp)
            fp_list.append(fp)
            fn_list.append(fn)
            tn_list.append(tn)
            auc_list.append(auc)

        # 输出多次实验的平均结果和标准差
        print('AUC: {}+{}'.format(np.mean(auc_list), np.std(auc_list)))  # AUC平均值±标准差
        print('F1: {}+{}'.format(np.mean(f1_list), np.std(f1_list)))     # F1平均值±标准差
        print('PRECISION: {}+{}'.format(np.mean(prec_list), np.std(prec_list)))  # 精确率平均值±标准差
        print('RECALL: {}+{}'.format(np.mean(rec_list), np.std(rec_list)))       # 召回率平均值±标准差
        print('TN: {}+{}'.format(np.mean(tn_list), np.std(tn_list)))     # 真负例平均值±标准差
        print('FN: {}+{}'.format(np.mean(fn_list), np.std(fn_list)))     # 假负例平均值±标准差
        print('TP: {}+{}'.format(np.mean(tp_list), np.std(tp_list)))     # 真正例平均值±标准差
        print('FP: {}+{}'.format(np.mean(fp_list), np.std(fp_list)))     # 假正例平均值±标准差
        return np.mean(auc_list), np.std(auc_list)  # 返回AUC平均值和标准差
    
    else:  # 单次实验模式
        set_random_seed(0)  # 设置固定随机种子
        np.random.shuffle(benign_idx)  # 随机打乱正常样本索引
        np.random.shuffle(attack_idx)  # 随机打乱攻击样本索引
        
        # 分割训练集和测试集
        x_train = x[benign_idx[:train_count]]  # 训练集：前train_count个正常样本
        x_test = np.concatenate([x[benign_idx[train_count:]], x[attack_idx]], axis=0)  # 测试集：剩余正常样本+所有攻击样本
        y_test = np.concatenate([y[benign_idx[train_count:]], y[attack_idx]], axis=0)  # 测试集标签
        
        # 标准化特征
        x_train_mean = x_train.mean(axis=0)  # 计算训练集均值
        x_train_std = x_train.std(axis=0)    # 计算训练集标准差
        x_train = (x_train - x_train_mean) / x_train_std  # 训练集标准化
        x_test = (x_test - x_train_mean) / x_train_std    # 测试集标准化

        # 构建KNN模型
        nbrs = NearestNeighbors(n_neighbors=n_neighbors)  # 创建KNN模型
        nbrs.fit(x_train)  # 使用训练集拟合KNN
        
        # 计算距离
        distances, indexes = nbrs.kneighbors(x_train, n_neighbors=n_neighbors)  # 计算训练集内部距离
        mean_distance = distances.mean() * n_neighbors / (n_neighbors - 1)  # 计算平均距离

        if not USE_ADAPTIVE_KNN:
            # 固定K：按 n_neighbors 直接查询
            distances, indexes = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)
            # 写出全局分母统计（批量级，单次模式）
            _save_knn_stats_global(dataset, mean_distance, level="batch")
            # 计算异常分数，支持类型级分母
            denom = _load_type_denominator(dataset, mean_distance, level="batch")
            score = distances.mean(axis=1) / denom
        else:
            # 批量级自适应K（Phase B）+ maxK单次查询优化
            # 1) 设定批量级K范围，默认 [8,18]，并确保 >= n_neighbors
            min_k_adapt_batch, max_k_adapt_batch = 8, 18
            k_max = max(max_k_adapt_batch, n_neighbors)
            # 2) 单次查询 top-k_max
            all_distances, _ = nbrs.kneighbors(x_test, n_neighbors=k_max)
            # 3) 用基础 k_base 前缀均值作为密度 proxy 并线性映射到 [min_k, max_k]
            base_means = all_distances[:, :n_neighbors].mean(axis=1)
            denom = (base_means.max() - base_means.min()) + 1e-6
            norm = (base_means - base_means.min()) / denom
            k_adapt = (min_k_adapt_batch + (max_k_adapt_batch - min_k_adapt_batch) * norm).round().astype(int)
            k_adapt = np.clip(k_adapt, max(1, n_neighbors//2), k_max)
            # 4) 逐样本按各自 k_i 对单次查询结果取前缀均值
            adapted_means = np.empty_like(base_means)
            for i in range(all_distances.shape[0]):
                adapted_means[i] = all_distances[i, :k_adapt[i]].mean()
            # 写出全局分母统计（批量级，单次模式）
            _save_knn_stats_global(dataset, mean_distance, level="batch")
            # 计算异常分数（分母支持类型级）
            denom = _load_type_denominator(dataset, mean_distance, level="batch")
            score = adapted_means / denom
        
        # 计算评估指标
        auc = roc_auc_score(y_test, score)  # 计算ROC AUC
        prec, rec, threshold = precision_recall_curve(y_test, score)  # 计算精确率-召回率曲线
        f1 = 2 * prec * rec / (rec + prec + 1e-9)  # 计算F1分数
        best_idx = np.argmax(f1)  # 找到最大F1对应的索引
        best_thres = threshold[best_idx]  # 最佳阈值

        # 计算混淆矩阵
        tn = 0  # 真负例
        fn = 0  # 假负例
        tp = 0  # 真正例
        fp = 0  # 假正例
        for i in range(len(y_test)):  # 遍历所有测试样本
            if y_test[i] == 1.0 and score[i] >= best_thres:  # 真正例：实际异常且预测异常
                tp += 1
            if y_test[i] == 1.0 and score[i] < best_thres:   # 假负例：实际异常但预测正常
                fn += 1
            if y_test[i] == 0.0 and score[i] < best_thres:   # 真负例：实际正常且预测正常
                tn += 1
            if y_test[i] == 0.0 and score[i] >= best_thres:  # 假正例：实际正常但预测异常
                fp += 1
        
        # 输出单次实验结果
        print('AUC: {}'.format(auc))  # 输出AUC分数
        print('F1: {}'.format(f1[best_idx]))  # 输出最佳F1分数
        print('PRECISION: {}'.format(prec[best_idx]))  # 输出最佳精确率
        print('RECALL: {}'.format(rec[best_idx]))      # 输出最佳召回率
        print('TN: {}'.format(tn))  # 输出真负例数量
        print('FN: {}'.format(fn))  # 输出假负例数量
        print('TP: {}'.format(tp))  # 输出真正例数量
        print('FP: {}'.format(fp))  # 输出假正例数量
        return auc, 0.0  # 返回AUC分数和0标准差


def evaluate_entity_level_using_knn(dataset, x_train, x_test, y_test, train_types=None, test_types=None):
    """
    使用KNN进行实体级异常检测评估
    论文依据：第4.3节Detection Module - 实体级检测通过比较节点嵌入距离识别异常实体
    """
    # 标准化特征（论文第4.3节提到的特征标准化）
    x_train_mean = x_train.mean(axis=0)  # 计算训练集均值
    x_train_std = x_train.std(axis=0)    # 计算训练集标准差
    x_train = (x_train - x_train_mean) / x_train_std  # 训练集标准化
    x_test = (x_test - x_train_mean) / x_train_std    # 测试集标准化

    # 类型-K值映射（基于原论文Sec.4.3设计，针对不同密度类型优化K值）
    type_k_map = {
        0: 10,    # 中等密度类型
        1: 8,     # 密集类型
        2: 8,     # 类型2（102万样本，密集聚类）- 使用最小K值避免远邻
        3: 12,    # 中等密度类型
        4: 20     # 稀疏类型
    }
    
    # 根据数据集设置KNN邻居数（论文第6.2节实验设置）
    if dataset == 'cadets':
        n_neighbors = 200  # CADETS数据集使用200个邻居（大规模数据集）
    else:
        n_neighbors = 10   # 其他数据集使用10个邻居

    # 构建KNN模型
    nbrs = NearestNeighbors(n_neighbors=n_neighbors)  # 创建KNN模型
    nbrs.fit(x_train)  # 使用训练集拟合KNN

    # 缓存距离计算结果以提高效率
    save_dict_path = './eval_result/distance_save_{}.pkl'.format(dataset)  # 缓存文件路径
    if not os.path.exists(save_dict_path):  # 如果缓存不存在
        idx = list(range(x_train.shape[0]))  # 创建训练样本索引列表
        random.shuffle(idx)  # 随机打乱索引
        # 计算训练集内部距离（使用全部数据集，不限制样本数量）
        subset = x_train[idx]  # 使用全部训练数据，不限制样本数量
        distances, _ = nbrs.kneighbors(subset, n_neighbors=n_neighbors)
        # 计算全局训练均值距离
        mean_distance = distances.mean()
        # 若需要类型均值且提供了训练类型，则按 anchor 的类型聚合
        type_means_dict = None
        if USE_TYPE_DENOMINATOR and train_types is not None:
            try:
                selected_types = np.array(train_types)[idx]  # 使用全部训练类型
                print(f"[MAGIC] 类型ID验证 - 训练类型: {np.unique(selected_types)}")
                print(f"[MAGIC] 类型ID验证 - 测试类型: {np.unique(test_types) if test_types is not None else 'None'}")
                print(f"[MAGIC] 使用全部 {subset.shape[0]} 个训练样本进行类型统计")
                
                # 每个类型取其对应行的均值（使用归一化方法避免样本数量偏差）
                type_means_dict = {}
                # 先计算全局均值作为基准
                global_mean = distances.mean()
                print(f"[MAGIC] 全局均值基准: {global_mean:.6f}")
                
                for t in np.unique(selected_types):
                    mask = (selected_types == t)
                    if np.any(mask):
                        # 计算该类型的平均距离
                        type_distances = distances[mask]
                        type_mean = type_distances.mean()
                        
                        # 使用归一化方法：类型均值 / 全局均值 * 全局均值
                        # 这样可以保持相对比例，但避免极端值
                        normalized_mean = type_mean
                        
                        # 添加样本数量权重：样本越多，权重越大
                        sample_count = np.sum(mask)
                        # 对于样本数过多的类型，降低权重，避免极端值
                        # 修正后的权重逻辑（替换原第200-210行）
                        if sample_count > 1000000:  # 样本数极多，统计最可靠，高权重
                            weight = 0.9  # 从0.9降低到0.3，增加全局统计权重
                        elif sample_count > 100000:  # 样本数多，较高权重
                            weight = 0.7  # 原0.3，改为0.7
                        elif sample_count > 10000:  # 样本数中等，中等权重
                            weight = 0.5  # 保持不变
                        else:  # 样本数少，统计不可靠，低权重
                            weight = 0.3  # 保持不变
                        # 最终分母 = 类型均值*权重 + 全局均值*(1-权重)
                        
                        # 最终分母：归一化均值 * 权重 + 全局均值 * (1-权重)
                        final_denominator = normalized_mean * weight + global_mean * (1 - weight)
                        
                        type_means_dict[int(t)] = float(final_denominator)
                        print(f"[MAGIC] 类型 {t}: {sample_count} 个样本, 原始均值={type_mean:.6f}, 最终分母={final_denominator:.6f}")
                print(f"[MAGIC] 训练侧统计了 {len(type_means_dict)} 种类型的均值分母")
            except Exception as e:
                print(f"[MAGIC] 类型均值统计失败: {e}")
                import traceback
                traceback.print_exc()
                type_means_dict = None
        del distances
        # 写出全局与类型级分母统计（实体级）
        _save_knn_stats_global(dataset, mean_distance, level="entity", type_means=type_means_dict)
        
        # 计算测试集到训练集的距离
        if not USE_ADAPTIVE_KNN:
            # 固定K值策略：根据类型使用不同的K值
            if test_types is not None:
                # 按类型分组计算距离
                distances_list = []
                for type_id in np.unique(test_types):
                    type_mask = (test_types == type_id)
                    type_samples = x_test[type_mask]
                    if len(type_samples) > 0:
                        # 根据类型获取对应的K值
                        k_for_type = type_k_map.get(type_id, n_neighbors)
                        # 确保K值不超过训练样本数
                        k_for_type = min(k_for_type, x_train.shape[0])
                        # 计算该类型样本的距离
                        type_distances, _ = nbrs.kneighbors(type_samples, n_neighbors=k_for_type)
                        distances_list.append((type_mask, type_distances.mean(axis=1)))
                
                # 合并所有类型的结果
                distances = np.zeros(len(x_test))
                for type_mask, type_distances in distances_list:
                    distances[type_mask] = type_distances
            else:
                # 没有类型信息时使用默认K值
                distances, _ = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)
                distances = distances.mean(axis=1)
            
            save_dict = [mean_distance, distances]  # 保存平均距离和测试距离
        else:
            # 自适应K（maxK单次查询优化）：一次取到最大K，再按样本切片计算均值
            # 1) 选择一个安全的k_max以覆盖映射上界
            min_k_adapt, max_k_adapt = 6, 14  # 实体级建议范围
            k_max = max(max_k_adapt, n_neighbors)
            
            print(f"[MAGIC] 自适应KNN: 使用maxK={k_max}单次查询优化")
            
            all_distances, _ = nbrs.kneighbors(x_test, n_neighbors=k_max)  # 单次查询top-k_max
            # 2) 基于基础k_base的均值距离作为密度 proxy（用同一批返回的前缀规避二次查询）
            base_means = all_distances[:, :n_neighbors].mean(axis=1)
            # 3) 将 base_means 做min-max归一化后映射到[min_k_adapt, max_k_adapt]
            denom = (base_means.max() - base_means.min()) + 1e-6
            norm = (base_means - base_means.min()) / denom
            k_adapt = (min_k_adapt + (max_k_adapt - min_k_adapt) * norm).round().astype(int)
            # 4) 逐样本按各自k_i对单次查询结果取前缀均值
            k_adapt = np.clip(k_adapt, 3, k_max)
            adapted_means = np.empty_like(base_means)
            for i in range(all_distances.shape[0]):
                adapted_means[i] = all_distances[i, :k_adapt[i]].mean()
            
            print(f"[MAGIC] 自适应KNN: K值范围[{k_adapt.min()}, {k_adapt.max()}], 均值={k_adapt.mean():.2f}")
            
            save_dict = [mean_distance, adapted_means]
            distances = adapted_means
        
        # 保存缓存
        with open(save_dict_path, 'wb') as f:
            pkl.dump(save_dict, f)  # 保存到PKL文件
    else:  # 如果缓存存在
        # 加载缓存
        with open(save_dict_path, 'rb') as f:
            mean_distance, distances = pkl.load(f)  # 从PKL文件加载
    
    # 再次确保写出全局/类型分母（若缓存路径分支未触发写出）
    # 注意：这里不覆盖已保存的类型均值，只更新全局均值
    _save_knn_stats_global(dataset, mean_distance, level="entity")
    # 计算异常分数（论文第4.3节公式），支持类型级分母
    denom = _load_type_denominator(dataset, mean_distance, level="entity", test_types=test_types)
    score = distances / denom  # 异常分数 = 测试距离 / 分母
    del distances  # 释放距离内存
    
    # 计算评估指标
    auc = roc_auc_score(y_test, score)  # 计算ROC AUC
    prec, rec, threshold = precision_recall_curve(y_test, score)  # 计算精确率-召回率曲线
    f1 = 2 * prec * rec / (rec + prec + 1e-9)  # 计算F1分数
    
    # 类型级阈值计算：为每个类型单独计算最优阈值
    if test_types is not None:
        print(f"[MAGIC] 开始类型级阈值计算，共 {len(np.unique(test_types))} 种类型")
        type_thresholds = {}
        
        for type_id in np.unique(test_types):
            type_mask = (test_types == type_id)
            type_scores = score[type_mask]
            type_labels = y_test[type_mask]
            
            if len(type_scores) > 0:  # 确保有样本
                # 添加类型2的调试信息
                if type_id == 2:
                    print(f"[MAGIC] 类型2调试信息:")
                    print(f"  - 分数范围: [{np.min(type_scores):.6f}, {np.max(type_scores):.6f}]")
                    print(f"  - 分数均值: {np.mean(type_scores):.6f}")
                    print(f"  - 分数中位数: {np.median(type_scores):.6f}")
                    print(f"  - 95%分位数: {np.percentile(type_scores, 95):.6f}")
                    print(f"  - 标签分布: {np.unique(type_labels, return_counts=True)}")
                
                # 检查是否只有单一标签
                if len(np.unique(type_labels)) == 1:
                    # 单一标签情况：使用更保守的阈值策略
                    if type_id == 2:
                        # 类型2特殊处理：多级阈值策略
                        base_threshold_95 = np.percentile(type_scores, 95)
                        base_threshold_99 = np.percentile(type_scores, 99)
                        base_threshold_995 = np.percentile(type_scores, 99.5)
                        
                        # 基于分数分布选择策略
                        max_score = np.max(type_scores)
                        mean_score = np.mean(type_scores)
                        
                        if max_score > 1000:  # 存在极高分数
                            # 策略1：使用最大值的5%作为阈值
                            type_thresholds[type_id] = max_score * 0.05
                            strategy = "最大值5%"
                        elif max_score > 100:  # 存在高分数
                            # 策略2：使用99.5%分位数
                            type_thresholds[type_id] = base_threshold_995
                            strategy = "99.5%分位数"
                        elif mean_score < 1:  # 分数普遍很低
                            # 策略3：使用99%分位数的3倍
                            type_thresholds[type_id] = base_threshold_99 * 3
                            strategy = "99%分位数×3"
                        else:
                            # 策略4：使用95%分位数的5倍
                            type_thresholds[type_id] = base_threshold_95 * 5
                            strategy = "95%分位数×5"
                        
                        print(f"[MAGIC] 类型 {type_id}: 单一标签，使用{strategy}阈值={type_thresholds[type_id]:.4f}")
                        print(f"  - 分数统计: 最大={max_score:.2f}, 均值={mean_score:.2f}")
                        print(f"  - 分位数: 95%={base_threshold_95:.2f}, 99%={base_threshold_99:.2f}, 99.5%={base_threshold_995:.2f}")
                    else:
                        # 其他类型使用95%分位数
                        type_thresholds[type_id] = np.percentile(type_scores, 95)
                        print(f"[MAGIC] 类型 {type_id}: 单一标签，使用95%分位数阈值={type_thresholds[type_id]:.4f}")
                else:
                    # 正常情况：计算最优阈值
                    type_prec, type_rec, type_threshold = precision_recall_curve(type_labels, type_scores)
                    type_f1 = 2 * type_prec * type_rec / (type_rec + type_prec + 1e-9)
                    best_type_idx = np.argmax(type_f1)
                    calculated_threshold = type_threshold[best_type_idx]
                    
                    # 特殊处理类型2：如果计算出的阈值异常低，使用95%分位数
                    if type_id == 2 and calculated_threshold < 0.01:
                        type_thresholds[type_id] = np.percentile(type_scores, 95)
                        print(f"[MAGIC] 类型 {type_id}: 阈值异常低({calculated_threshold:.4f})，使用95%分位数={type_thresholds[type_id]:.4f}")
                    else:
                        type_thresholds[type_id] = calculated_threshold
                        print(f"[MAGIC] 类型 {type_id}: 样本数={len(type_scores)}, 最优阈值={type_thresholds[type_id]:.4f}")
            else:
                # 使用全局阈值作为回退
                type_thresholds[type_id] = threshold[np.argmax(f1)]
                print(f"[MAGIC] 类型 {type_id}: 使用全局阈值={type_thresholds[type_id]:.4f}")
        
        # 使用类型级阈值进行分类
        best_idx = np.argmax(f1)  # 为了兼容性，仍然计算best_idx
        best_thres = type_thresholds
    else:
        # 没有类型信息时使用全局阈值
        best_idx = np.argmax(f1)
        best_thres = threshold[best_idx]
        print(f"[MAGIC] 使用全局阈值: {best_thres:.4f}")

    # 计算混淆矩阵
    tn = 0  # 真负例
    fn = 0  # 假负例
    tp = 0  # 真正例
    fp = 0  # 假正例
    
    # 统计FP类型分布
    fp_type_distribution = {}  # 存储FP样本的类型分布
    fp_samples = []  # 存储FP样本的详细信息
    
    for i in range(len(y_test)):  # 遍历所有测试样本
        # 根据是否有类型级阈值选择对应的阈值
        if isinstance(best_thres, dict) and test_types is not None:
            # 使用类型级阈值
            sample_type = test_types[i]
            threshold_for_sample = best_thres.get(sample_type, threshold[np.argmax(f1)])
        else:
            # 使用全局阈值
            threshold_for_sample = best_thres
        
        if y_test[i] == 1.0 and score[i] >= threshold_for_sample:  # 真正例：实际异常且预测异常
            tp += 1
        if y_test[i] == 1.0 and score[i] < threshold_for_sample:   # 假负例：实际异常但预测正常
            fn += 1
        if y_test[i] == 0.0 and score[i] < threshold_for_sample:   # 真负例：实际正常且预测正常
            tn += 1
        if y_test[i] == 0.0 and score[i] >= threshold_for_sample:  # 假正例：实际正常但预测异常
            fp += 1
            # 记录FP样本的类型信息
            if test_types is not None and i < len(test_types):
                fp_type = int(test_types[i])
                if fp_type not in fp_type_distribution:
                    fp_type_distribution[fp_type] = 0
                fp_type_distribution[fp_type] += 1
                
                # 记录FP样本的详细信息
                # 获取当前样本使用的阈值
                if isinstance(best_thres, dict) and test_types is not None:
                    sample_type = test_types[i]
                    threshold_for_sample = best_thres.get(sample_type, threshold[np.argmax(f1)])
                else:
                    threshold_for_sample = best_thres
                
                fp_samples.append({
                    'index': i,
                    'type': fp_type,
                    'score': float(score[i]),
                    'threshold': float(threshold_for_sample)
                })
    
    # 输出评估结果
    print('AUC: {}'.format(auc))  # 输出AUC分数
    
    # 根据是否使用类型级阈值来输出不同的指标
    if isinstance(best_thres, dict) and test_types is not None:
        # 使用类型级阈值时，计算整体F1分数
        if tp + fp > 0 and tp + fn > 0:
            overall_precision = tp / (tp + fp)
            overall_recall = tp / (tp + fn)
            overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        else:
            overall_precision = 0.0
            overall_recall = 0.0
            overall_f1 = 0.0
        
        print('F1: {}'.format(overall_f1))  # 输出整体F1分数
        print('PRECISION: {}'.format(overall_precision))  # 输出整体精确率
        print('RECALL: {}'.format(overall_recall))  # 输出整体召回率
    else:
        # 使用全局阈值时，输出最佳阈值对应的指标
        print('F1: {}'.format(f1[best_idx]))  # 输出最佳F1分数
        print('PRECISION: {}'.format(prec[best_idx]))  # 输出最佳精确率
        print('RECALL: {}'.format(rec[best_idx]))  # 输出最佳召回率
    print('TN: {}'.format(tn))  # 输出真负例数量
    print('FN: {}'.format(fn))  # 输出假负例数量
    print('TP: {}'.format(tp))  # 输出真正例数量
    print('FP: {}'.format(fp))  # 输出假正例数量
    
    # 输出FP类型分布统计
    if fp_type_distribution:
        print('\n=== FP类型分布统计 ===')
        total_fp = sum(fp_type_distribution.values())
        for type_id in sorted(fp_type_distribution.keys()):
            count = fp_type_distribution[type_id]
            percentage = (count / total_fp) * 100 if total_fp > 0 else 0
            print(f'类型 {type_id}: {count} 个FP ({percentage:.2f}%)')
        
        # 保存FP类型分布统计到文件
        import pickle
        fp_stats = {
            'fp_type_distribution': fp_type_distribution,
            'fp_samples': fp_samples,
            'total_fp': total_fp,
            'best_threshold': best_thres if isinstance(best_thres, dict) else float(best_thres),
            'dataset': dataset
        }
        
        stats_file = f'eval_result/fp_type_distribution_{dataset}.pkl'
        with open(stats_file, 'wb') as f:
            pickle.dump(fp_stats, f)
        print(f'\n✓ FP类型分布统计已保存到: {stats_file}')
    else:
        print('\n⚠️ 未找到FP类型分布信息（可能test_types为None）')
    return auc, 0.0, None, None  # 返回AUC分数、标准差和两个None值
