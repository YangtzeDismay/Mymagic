#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析FP类型分布统计
"""

import pickle
import numpy as np
import os

def analyze_fp_types(dataset='theia'):
    """分析FP类型分布统计"""
    
    print(f"=== 分析 {dataset.upper()} 数据集的FP类型分布 ===")
    
    # 1. 检查FP类型分布文件是否存在
    stats_file = f'eval_result/fp_type_distribution_{dataset}.pkl'
    
    if not os.path.exists(stats_file):
        print(f"❌ 未找到FP类型分布文件: {stats_file}")
        print("请先运行评估脚本生成FP类型分布统计")
        return
    
    # 2. 加载FP类型分布统计
    try:
        with open(stats_file, 'rb') as f:
            fp_stats = pickle.load(f)
        
        print(f"✓ 成功加载FP类型分布统计")
        
        # 3. 显示基本信息
        print(f"\n=== 基本信息 ===")
        print(f"数据集: {fp_stats.get('dataset', 'unknown')}")
        print(f"总FP数量: {fp_stats.get('total_fp', 0)}")
        print(f"最佳阈值: {fp_stats.get('best_threshold', 0):.6f}")
        
        # 4. 显示FP类型分布
        fp_type_dist = fp_stats.get('fp_type_distribution', {})
        if fp_type_dist:
            print(f"\n=== FP类型分布详情 ===")
            total_fp = sum(fp_type_dist.values())
            
            # 按类型排序显示
            for type_id in sorted(fp_type_dist.keys()):
                count = fp_type_dist[type_id]
                percentage = (count / total_fp) * 100 if total_fp > 0 else 0
                print(f"类型 {type_id}: {count:6d} 个FP ({percentage:6.2f}%)")
            
            # 5. 分析FP类型分布特征
            print(f"\n=== FP类型分布分析 ===")
            
            # 找出产生最多FP的类型
            max_fp_type = max(fp_type_dist.keys(), key=lambda x: fp_type_dist[x])
            max_fp_count = fp_type_dist[max_fp_type]
            max_fp_percentage = (max_fp_count / total_fp) * 100
            
            print(f"产生最多FP的类型: 类型 {max_fp_type} ({max_fp_count} 个, {max_fp_percentage:.2f}%)")
            
            # 计算FP类型分布的均匀性
            counts = list(fp_type_dist.values())
            if len(counts) > 1:
                cv = np.std(counts) / np.mean(counts)  # 变异系数
                print(f"FP类型分布变异系数: {cv:.3f} (越小越均匀)")
                
                # 判断分布是否均匀
                if cv < 0.5:
                    print("FP类型分布相对均匀")
                elif cv < 1.0:
                    print("FP类型分布中等不均匀")
                else:
                    print("FP类型分布严重不均匀")
            
            # 6. 分析FP样本的异常分数分布
            fp_samples = fp_stats.get('fp_samples', [])
            if fp_samples:
                print(f"\n=== FP样本异常分数分析 ===")
                
                # 按类型分析异常分数
                type_scores = {}
                for sample in fp_samples:
                    type_id = sample['type']
                    score = sample['score']
                    if type_id not in type_scores:
                        type_scores[type_id] = []
                    type_scores[type_id].append(score)
                
                print("各类型FP样本的异常分数统计:")
                for type_id in sorted(type_scores.keys()):
                    scores = type_scores[type_id]
                    print(f"  类型 {type_id}:")
                    print(f"    样本数: {len(scores)}")
                    print(f"    分数范围: {min(scores):.6f} - {max(scores):.6f}")
                    print(f"    平均分数: {np.mean(scores):.6f}")
                    print(f"    中位数分数: {np.median(scores):.6f}")
                    print(f"    标准差: {np.std(scores):.6f}")
                
                # 7. 分析FP样本与阈值的关系
                print(f"\n=== FP样本与阈值关系分析 ===")
                threshold = fp_stats.get('best_threshold', 0)
                
                # 计算超过阈值的程度
                over_threshold = []
                for sample in fp_samples:
                    over_ratio = sample['score'] / threshold
                    over_threshold.append(over_ratio)
                
                print(f"FP样本超过阈值的程度:")
                print(f"  最小倍数: {min(over_threshold):.3f}")
                print(f"  最大倍数: {max(over_threshold):.3f}")
                print(f"  平均倍数: {np.mean(over_threshold):.3f}")
                print(f"  中位数倍数: {np.median(over_threshold):.3f}")
                
                # 分析哪些类型的FP样本更容易超过阈值
                print(f"\n各类型FP样本超过阈值的程度:")
                for type_id in sorted(type_scores.keys()):
                    type_over_ratios = []
                    for sample in fp_samples:
                        if sample['type'] == type_id:
                            over_ratio = sample['score'] / threshold
                            type_over_ratios.append(over_ratio)
                    
                    if type_over_ratios:
                        print(f"  类型 {type_id}:")
                        print(f"    平均倍数: {np.mean(type_over_ratios):.3f}")
                        print(f"    中位数倍数: {np.median(type_over_ratios):.3f}")
                        print(f"    最大倍数: {max(type_over_ratios):.3f}")
            
            # 8. 保存详细分析结果
            analysis_result = {
                'dataset': dataset,
                'fp_type_distribution': fp_type_dist,
                'total_fp': total_fp,
                'best_threshold': fp_stats.get('best_threshold', 0),
                'type_scores': type_scores if 'type_scores' in locals() else {},
                'over_threshold_ratios': over_threshold if 'over_threshold' in locals() else []
            }
            
            analysis_file = f'eval_result/fp_type_analysis_{dataset}.pkl'
            with open(analysis_file, 'wb') as f:
                pickle.dump(analysis_result, f)
            print(f"\n✓ 详细分析结果已保存到: {analysis_file}")
            
        else:
            print("❌ 未找到FP类型分布数据")
    
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    import sys
    
    # 支持命令行参数指定数据集
    if len(sys.argv) > 1:
        dataset = sys.argv[1]
    else:
        dataset = 'theia'  # 默认分析theia数据集
    
    print(f"开始分析 {dataset.upper()} 数据集的FP类型分布...")
    analyze_fp_types(dataset)

if __name__ == "__main__":
    main()
