# MAGIC - 基于掩码图表示学习的高级持续性威胁检测

这是USENIX Security 24论文的官方代码：

**MAGIC: 通过掩码图表示学习检测高级持续性威胁**

![](./figs/model.png)

## 📋 项目概述

在本论文中，我们提出了MAGIC，一种新颖且灵活的自监督多粒度APT检测方法。MAGIC利用掩码图表示学习来建模良性系统实体和行为，在溯源图上执行高效的深度特征提取和结构抽象。通过异常检测方法识别异常系统行为，MAGIC能够同时执行系统实体级和批量日志级检测。MAGIC专门设计用于通过模型适应机制处理概念漂移，并成功应用于通用条件和检测场景。

**论文依据：第1节Introduction - MAGIC的核心创新点和应用场景**

## 🔧 环境依赖

* Python 3.8
* PyTorch 1.12.1  # 深度学习框架
* DGL 1.0.0       # 图神经网络库
* Scikit-learn 1.2.2  # 机器学习库

## 📊 数据集准备流程

### 🎯 数据集概览

我们使用以下数据集进行评估：
- **批量日志级检测**：`StreamSpot` 和 `Unicorn Wget`
- **系统实体级检测**：`E3-Trace`、`E3-THEIA` 和 `E3-CADETS`

**论文依据：第6.1节Datasets - 实验数据集的详细描述**

### 📁 数据预处理步骤

由于数据集规模巨大，我们在`data/`文件夹中提供了**预处理的**数据集。每个子目录下都有一个`.zip`文件，需要解压生成`graphs.pkl`文件。

#### 🔍 步骤1：StreamSpot数据集处理

```
1. 下载数据
   ↓
   从 https://github.com/sbustreamspot/sbustreamspot-data 下载 all.tar.gz
   ↓
   解压得到 all.tsv 文件
   ↓
   复制到 data/streamspot/ 目录

2. 解析数据
   ↓
   进入 utils/ 目录
   ↓
   运行 python streamspot_parser.py
   ↓
   生成 600 个 JSON 格式的图文件

3. 自动处理
   ↓
   训练时 load_batch_level_dataset() 自动读取
   ↓
   存储为 graphs.pkl 压缩文件
```



#### 🌐 步骤2：Unicorn Wget数据集处理

```
1. 下载数据
   ↓
   从 https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IA8UOS 下载
   ↓
   解压 attack_baseline.tar.gz 和 benign.tar.gz
   ↓
   将所有 .log 文件复制到 data/wget/raw/
   ↓
   忽略 base 和 stream 目录内容

2. 解析数据
   ↓
   进入 utils/ 目录
   ↓
   运行 python wget_parser.py
   ↓
   生成 150 个 JSON 格式的图文件

3. 自动处理
   ↓
   训练时 load_batch_level_dataset() 自动读取
   ↓
   存储为 graphs.pkl 压缩文件
```

**论文依据：第6.1节Datasets - Unicorn Wget数据集的CamFlow日志处理**

#### 🎯 步骤3：DARPA TC E3数据集处理

```
1. 下载数据
   ↓
   访问 https://github.com/darpa-i2o/Transparent-Computing
   ↓
   下载并解压以下文件：
   - ta1-trace-e3-official-1.json.tar.gz → data/trace/
   - ta1-theia-e3-official-6r.json.tar.gz → data/theia/
   - ta1-cadets-e3-official-2.json.tar.gz → data/cadets/
   - ta1-cadets-e3-official.json.tar.gz → data/cadets/

2. 重要提醒
   ↓
   不要删除 ta1-theia-e3-official-6r.4-7.json 等文件
   ↓
   这些文件提供实体定义，包括恶意实体定义

3. 解析数据
   ↓
   进入 utils/ 目录
   ↓
   运行 python trace_parser.py --dataset [trace|theia|cadets]

4. 获取标签
   ↓
   访问 https://github.com/threaTrace-detector/threaTrace
   ↓
   从 "groundtruth" 文件夹下载 .txt 标签文件
   ↓
   放入对应数据集文件夹（如 theia.txt → data/theia/theia.txt）
```

**论文依据：第6.1节Datasets - DARPA E3数据集的CDM格式处理和ThreaTrace标签使用**

## 🚀 运行流程指南

### 📋 三种运行模式对比

| 模式 | 需要文件 | 训练内容 | 适用场景 |
|------|----------|----------|----------|
| 快速评估 | checkpoints/ + eval_result/ | 无 | 快速验证结果 |
| 标准评估 | checkpoints/ | 检测模块 | 正常实验 |
| 从头训练 | 无 | 全部模块 | 完整复现 |

### ⚡ 模式1：快速评估

**适用场景**：已有训练好的模型，想快速验证结果

```
准备文件
   ↓
   确保 checkpoints/ 中有模型参数
   确保 eval_result/ 中有KNN距离
   ↓
   运行命令
   ↓
   python eval.py --dataset [trace|theia|cadets|streamspot|wget]
   ↓
   直接输出评估结果
```

**论文依据：第6.2节Experimental Setup - 快速评估的实验设置**

### 📊 模式2：标准评估

**适用场景**：有预训练模型，但需要重新训练检测模块

```
准备文件
   ↓
   保留 checkpoints/ 中的模型参数
   删除 eval_result/ 中的KNN距离
   ↓
   运行命令
   ↓
   python eval.py --dataset [trace|theia|cadets|streamspot|wget]
   ↓
   重新训练检测模块并输出结果
```

**论文依据：第6.2节Experimental Setup - 标准评估的训练和检测流程**

### 🎓 模式3：从头训练

**适用场景**：完整复现论文结果

```
准备环境
   ↓
   删除 checkpoints/ 中的模型参数
   删除 eval_result/ 中的KNN距离
   ↓
   训练图表示模块
   ↓
   python train.py --dataset [trace|theia|cadets|streamspot|wget]
   ↓
   训练检测模块
   ↓
   python eval.py --dataset [trace|theia|cadets|streamspot|wget]
   ↓
   输出完整评估结果
```

**论文依据：第3节MAGIC Overview - 完整的训练和评估流程**

## 🔧 配置选项

更多运行选项请参考 `utils/config.py`，包括：
- 学习率设置
- 批次大小
- 训练轮数
- 模型参数
- 设备选择（CPU/GPU）


# MAGIC

This is official code for the USENIX Security 24 paper:

**MAGIC: Detecting Advanced Persistent Threats via Masked Graph Representation Learning**

![](./figs/model.png)

In this paper, we introduce MAGIC, a novel and flexible self-supervised approach for multi-granularity APT detection. MAGIC leverages masked graph representation learning to model benign system entities and behaviors, performing efficient deep feature extraction and structure abstraction on provenance graphs. By ferreting out anomalous system behaviors via outlier detection methods, MAGIC is able to perform both system entity level and batched log level detection. MAGIC is specially designed to handle concept drift with a model adaption mechanism and successfully applies to universal conditions and detection scenarios.

## Dependencies

* Python 3.8
* PyTorch 1.12.1
* DGL 1.0.0
* Scikit-learn 1.2.2

## Datasets

We use two public datasets for evaluation on *batched log level detection*: `StreamSpot` and `Unicorn Wget`.
We use the DARPA Transparent Computing Engagement 3 sub-datasets `E3-Trace`, `E3-THEIA` and `E3-CADETS` for evaluation on *system entity level detection*.
Due to the enormous size of these datasets, we include our **pre-processed** datasets in the `data/` folder. In each sub-directory under the `.data` folder, there is a `.zip` file. You need to **unzip** these `.zip` files into one `graphs.pkl` for each dataset. 

To pre-process these datasets from scratch, do as the follows:

- **StreamSpot Dataset**
  - Download and unzip `all.tar.gz` from [StreamSpot](https://github.com/sbustreamspot/sbustreamspot-data), which includes a single data file `all.tsv`. Copy `all.tsv` to `data/streamspot`.
  - Go to directory `utils` and run `streamspot_parser.py`. This will result in 600 graph data files in the JSON format. 
  - During training and evaluation, function `load_batch_level_dataset` in `utils/loaddata.py` will automatically read and label these graphs and store them into the compressed data archive `graphs.pkl` for efficient data loading.
- **Unicorn Wget Dataset**
  - Download and unzip `attack_baseline.tar.gz` and `benign.tar.gz` from [Wget](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IA8UOS). Copy all `.log` files into `data/wget/raw/`. Ignore contents in `base` and `stream`.
  - Go to directory `utils` and run `wget_parser.py`. This will result in 150 graph data files in the JSON format.
  - During training and evaluation, function `load_batch_level_dataset` in `utils/loaddata.py` will automatically read and label these graphs and store them into the compressed data archive `graphs.pkl` for efficient data loading.
- **DARPA TC E3 Sub-datasets**
  - Go to [DAPRA TC Engagement 3 data release](https://github.com/darpa-i2o/Transparent-Computing).
  - Download and unzip `ta1-trace-e3-official-1.json.tar.gz` into `data/trace/`.
  - Download and unzip `ta1-theia-e3-official-6r.json.tar.gz` into `data/theia/`.
  - Download and unzip `ta1-cadets-e3-official-2.json.tar.gz` and `ta1-cadets-e3-official.json.tar.gz` into `data/cadets/`.
  - **Do not delete log files that are not directly used for training and test purpose (e.g. ta1-theia-e3-official-6r.4-7.json). These files provide entity definitions for subsequent event records, including definitions for malicious entities.**
  - Go to directory `utils` and run `trace_parser.py` with argument `--dataset`. Valid choices are `trace`, `theia`, and `cadets`.
  - MAGIC is evaluated on the DARPA TC datasets using the ThreaTrace label. Go to [ThreaTrace](https://github.com/threaTrace-detector/threaTrace), download the .txt groundtruth files from the folder "groundtruth" and put them into the corresponding dataset folder of MAGIC. For example, `theia.txt` into `data/theia/theia.txt`. 

Meanwhile, we elaborated an alternative labeling methodology on the DARPA TC datasets in our paper(Appendix G). We also provided the corresponding ground truth labels in the same appendix section for sub-datasets E3-Trace, E3-THEIA and E3-CADETS.


## Run

This is a guildline on reproducing MAGIC's evaluations. There are three options: **Quick Evaluation**, **Standard Evaluation** and **Training from Scratch**.

### Quick Evaluation

Make sure you have MAGIC's parameters saved in `checkpoints/` and KNN distances saved in `eval_result/`. Then execute `eval.py` and assign the evaluation dataset using the following command:
```
  python eval.py --dataset *your_dataset*
```
### Standard Evaluation

Standard evaluation trains the detection module from scratch, so the KNN distances saved in `eval_result/` need to be removed. MAGIC's parameters in `checkpoints/` are still needed. Execute `eval.py` with the same command to run standard evaluation:
```
  python eval.py --dataset *your_dataset*
```
### Training from Scratch

Namely, everything, including MAGIC's graph representation module and its detection module, are going to be trained from raw data. Remove model parameters from `checkpoints/` and saved KNN distances from `eval_result/` and execute `train.py` to train the graph representation module. 
```
  python train.py --dataset *your_dataset*
```
Then execute `eval.py` the same as in standard evaluation:
```
  python eval.py --dataset *your_dataset*
```
For more running options, please refer to `utils/config.py`


## Cite 
 
If you make advantage of MAGIC in your research, please cite the following in your manuscript:

```
@inproceedings{jia2024magic,
  title        = {MAGIC: Detecting Advanced Persistent Threats via Masked Graph Representation Learning},
  author       = {Zian Jia and
                  Yun Xiong and
                  Yuhong Nan and
                  Yao Zhang and
                  Jinjing Zhao and
                  Mi Wen},
  booktitle    = {33rd USENIX Security Symposium, USENIX Security 2024},
  year         = {2024},
}
```
