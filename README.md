# 早期儿童龋代谢组学机器学习分析

**Early Childhood Caries Metabolomics & Machine Learning Analysis Pipeline**

---

## 📋 项目简介

本项目旨在通过**机器学习**和**代谢组学**技术，从唾液样本中识别早期儿童龋（ECC）的生物标志物，并为开发**居家快速检测试纸**（类似验孕棒）提供科学依据。

### 核心目标
1. 🔬 从高维代谢组数据中筛选出**3-5个核心生���标志物**
2. 🤖 构建高性能机器学习诊断模型 (目标AUC > 0.85)
3. 🔍 通过SHAP/PDP分析**识别临床阈值**，直接指导试纸开发
4. 📊 生成符合**顶刊标准**的可视化图表和分析报告

---

## 🗂️ 项目结构

```
ECC_Metabolomics_ML/
│
├── data/                          # 数据文件夹
│   ├── raw/                       # 原始数据
│   │   ├── OMIX004759-01.xlsx    # 代谢组数据
│   │   └── ST1_Sample_Info.xlsx  # 样本信息
│   └── processed/                 # 预处理后的数据
│
├── src/                           # 核心代码模块
│   ├── config.py                  # 全局配置
│   ├── data_loader.py             # 数据加载
│   ├── preprocessing.py           # 数据预处理
│   ├── feature_selection.py       # 特征选择
│   ├── model_training.py          # 模型训练
│   ├── model_interpretation.py    # 模型解释
│   └── visualization.py           # 可视化
│
├── results/                       # 结果输出
│   ├── figures/                   # 论文图表
│   ├── tables/                    # 论文表格
│   └── models/                    # 训练好的模型
│
├── main.py                        # 主执行脚本
├── requirements.txt               # 依赖包
└── README.md                      # 项目说明
```

---

## 🚀 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境 (推荐)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 准备数据

将以下文件放入 `data/raw/` 文件夹:
- `OMIX004759-01.xlsx` - 代谢组学数据
- `ST1_Sample_Info.xlsx` - 样本信息表

### 3. 运行分析

#### 方式1: 完整流程 (一键执行)
```bash
python main.py --mode full
```

#### 方式2: 使用嵌套交叉验证 (更严格)
```bash
python main.py --mode full --nested-cv
```

#### 方式3: 自定义特征数量
```bash
python main.py --mode full --max-features 3
```

#### 方式4: 分步执行
```bash
# 仅数据加载
python main.py --mode load

# 加载+预处理
python main.py --mode preprocess

# 加载+预处理+特征选择
python main.py --mode feature

# 加载+预处理+特征选择+模型训练
python main.py --mode model

# 完整流程至模型解释
python main.py --mode interpret

# 完整流程至可视化
python main.py --mode visualize

# 完整流程+生成报告
python main.py --mode report
```

---

## 📊 核心功能模块

### 1️⃣ 数据预处理 (`preprocessing.py`)
- ✅ 缺失值处理 (KNN填补/Half-minimum)
- ✅ QC样本质控 (RSD筛选)
- ✅ 数据归一化 (Log + Pareto Scaling)
- ✅ 批次效应校正 (Combat/LOESS)
- ✅ 混杂因素检验 (年龄/性别/糖摄入)

### 2️⃣ 特征选择 (`feature_selection.py`)
- ✅ 单变量统计筛选 (Mann-Whitney U + FDR校正)
- ✅ 多变量分析 (OPLS-DA + VIP筛选)
- ✅ 机器学习选择 (ElasticNet / Boruta / LASSO)
- ✅ 特征稳定性评估 (Bootstrap重抽样)
- ✅ 共识特征选择 (综合多种方法)

### 3️⃣ 模型训练 (`model_training.py`)
- ✅ 支持模型:
  - Logistic Regression (ElasticNet正则化)
  - Random Forest (限制深度防过拟合)
- ✅ 嵌套交叉验证 (Nested CV, 防止过拟合的金标准)
- ✅ 分层抽样 (保证样本分布一致)
- ✅ 全面评估指标 (AUC, 敏感性, 特异性, PPV, NPV)

### 4️⃣ 模型解释 (`model_interpretation.py`)
- ✅ **SHAP分析** (揭示特征贡献方向)
  - 蜂巢图 (Summary Plot)
  - 瀑布图 (Waterfall Plot)
  - 依赖图 (Dependence Plot)
- ✅ **PDP分析** (识别浓度阈值拐点)
- ✅ **特征交互分析** (2D热图)
- ✅ **临床阈值识别** (直接用于试纸开发)

### 5️⃣ 可视化 (`visualization.py`)
- ✅ PCA/t-SNE降维图
- ✅ ROC曲线对比
- ✅ 混淆矩阵热图
- ✅ 火山图 (Volcano Plot)
- ✅ 代谢物热图 (Heatmap)
- ✅ 箱线图/小提琴图
- ✅ 相关性网络图
- ✅ **论文级综合图** (多子图组合)

---

## 📈 输出结果

### 表格文件 (`results/tables/`)
- `univariate_filter_results.csv` - 单变量统计分析结果
- `consensus_feature_selection.csv` - 共识特征选择结果
- `final_selected_features.txt` - 最终选中的特征列表
- `model_evaluation_results.csv` - 模型性能评估
- `nested_cv_results.csv` - 嵌套交叉验证结果
- `clinical_thresholds.csv` - **临床阈值表 (试纸开发关键)**
- `confounder_analysis.csv` - 混杂因素检验结果

### 图表文件 (`results/figures/`)
- `pca_plot.pdf` - PCA降维图
- `volcano_plot.pdf` - 火山图
- `shap_summary_dot.pdf` - SHAP蜂巢图
- `shap_summary_bar.pdf` - SHAP特征重要性
- `pdp_plots.pdf` - 部分依赖图 (含阈值标注)
- `roc_curves.pdf` - ROC曲线对比
- `metabolite_heatmap.pdf` - 代谢物热图
- `boxplots.pdf` - 箱线图组合
- `publication_figure.pdf` - **论文级综合图**

### 模型文件 (`results/models/`)
- `LogisticRegression.pkl` - 训练好的逻辑回归模型
- `RandomForest.pkl` - 训练好的随机森林模型

### 报告文件 (`results/`)
- `final_analysis_report.txt` - 完整分析报告
- `interpretation_report.txt` - 模型解释报告
- `analysis.log` - 运行日志

---

## ⚙️ 关键参数配置

在 `src/config.py` 中可修改以下参数:

```python
# 预处理参数
MISSING_THRESHOLD = 0.20        # 缺失率阈值
QC_RSD_THRESHOLD = 0.30         # QC RSD阈值
NORMALIZATION_METHOD = "log_pareto"  # 归一化方法

# 特征选择参数
P_THRESHOLD = 0.01              # P值阈值
FOLD_CHANGE_THRESHOLD = 2.0     # FC阈值
MAX_FEATURES = 5                # 最大特征数

# 模型训练参数
TEST_SIZE = 0.30                # 测试集比例
NESTED_CV = True                # 是否使用嵌套CV
OUTER_CV_FOLDS = 5              # 外层CV折数

# 随机种子 (可复现性)
RANDOM_SEED = 42
```

---

## 🎯 临床转化路径

```mermaid
graph LR
    A[唾液代谢组数据] --> B[AI特征选择]
    B --> C[识别3-5个标志物]
    C --> D[SHAP揭示方向性]
    D --> E[PDP识别阈值]
    E --> F[试纸显色标准]
    F --> G[居家快速检测]
```

### 试纸开发关键输出
1. **标志物列表**: `final_selected_features.txt`
2. **浓度阈值**: `clinical_thresholds.csv` 中的 `Recommended_Threshold`
3. **方向性判断**: SHAP分析确定"浓度升高/降低"与患龋风险的关系
4. **组合逻辑**: 当≥3个标志物超过阈值时,判定为高风险

---

## 📚 方法学参考

本流程参考以下顶刊标准方法学:
- 数据预处理: *Nature Protocols* (代谢组学标准流程)
- 特征选择: *Bioinformatics* (ElasticNet/Boruta)
- 模型验证: *Nature Methods* (嵌套交叉验证)
- 可解释性: *Nature Machine Intelligence* (SHAP)
- 临床转化: *Clinical Chemistry* (生物标志物验证)

---

## ⚠️ 注意事项

### 1. 样本量问题
- ⚠️ 当前数据集样本量较小 (~50例)
- ✅ 已采用嵌套CV和严格特征选择防止过拟合
- 🔔 建议后续扩大样本量至200+进行外部验证

### 2. 批次效应
- ⚠️ 确保两组样本在同批次检测
- ✅ 使用QC样本进行批次校正
- 🔔 必须检查PCA图是否有明显批次聚类

### 3. 代谢物注释
- ⚠️ 仅使用已注释的代谢物 (试纸开发要求)
- ✅ 已自动筛选Name列非空的特征
- 🔔 未知化合物无法开发化学试剂

---

## 🆘 常见问题

### Q1: 如何修改特征数量?
```bash
python main.py --mode full --max-features 3
```

### Q2: 如何加快运行速度?
```bash
# 不使用嵌套CV (不推荐用于正式分析)
python main.py --mode full --no-nested-cv
```

### Q3: 如何更改随机种子?
```bash
python main.py --mode full --seed 123
```

### Q4: 如何只重新生成图表?
```bash
python main.py --mode visualize
```

### Q5: 运行出错怎么办?
查看 `results/analysis.log` 日志文件，定位错误原因。

---

## 📧 联系方式

如有问题，请联系:
- 项目负责人: [您的姓名]
- 邮箱: [您的邮箱]
- 导师: 郭老师

---

## 📄 引用

如果本代码对您的研究有帮助，请引用:

```bibtex
@software{ecc_metabolomics_ml,
  author = {Your Name},
  title = {Early Childhood Caries Metabolomics Machine Learning Pipeline},
  year = {2026},
  url = {https://github.com/yourusername/ecc-metabolomics-ml}
}
```

---

## 📜 许可证

本项目采用 MIT 许可证。详见 LICENSE 文件。

---

**最后更新**: 2026-02-15