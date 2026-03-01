"""
全局配置文件
用途: 集中管理所有超参数、路径、随机种子
优点: 修改参数无需改动主代码,便于敏感性分析
"""

import os
from pathlib import Path

class Config:
    """配置类 - 所有参数集中管理"""
    
    # ============ 路径配置 ============
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    RESULTS_DIR = BASE_DIR / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"
    TABLES_DIR = RESULTS_DIR / "tables"
    MODELS_DIR = RESULTS_DIR / "models"

    # 创建必要的文件夹
    for dir_path in [PROCESSED_DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # ============ 数据文件路径 ============
    METABOLOMICS_FILE = RAW_DATA_DIR / "data.tsv"
    SAMPLE_INFO_FILE = RAW_DATA_DIR / "s_MTBLS4569.tsv"
    
    # ============ 随机种子(可复现性) ============
    RANDOM_SEED = 42
    
    # ============ 数据预处理参数 ============
    class Preprocessing:
        """预处理相关参数"""
        MISSING_THRESHOLD = 0.20        # 缺失率阈值 (>20%的特征删除)
        QC_RSD_THRESHOLD = 0.30         # QC样本RSD阈值 (>30%的特征删除)
        MIN_VALUE_FOR_IMPUTATION = 1e-6 # 缺失值填补最小值
        NORMALIZATION_METHOD = "log_pareto"  # 归一化方法: log_pareto / zscore / quantile
        BATCH_CORRECTION = True         # 是否进行批次校正
        
    # ============ 统计筛选参数 ============
    class StatFilter:
        """统计学筛选参数"""
        P_THRESHOLD = 0.05              # P值阈值 (更严格)
        FDR_METHOD = "fdr_bh"           # FDR校正方法: fdr_bh / bonferroni
        FOLD_CHANGE_THRESHOLD = 1.2     # 倍数变化阈值 (FC > 2 或 < 0.5)
        VIP_THRESHOLD = 1.0             # OPLS-DA VIP阈值
        OPLS_DA_PERMUTATION = 200       # OPLS-DA置换检验次数
        
    # ============ 特征选择参数 ============
    class FeatureSelection:
        """特征选择相关参数"""
        METHOD = "boruta"           # 方法: elasticnet / boruta / lasso
        ELASTICNET_ALPHA = 0.1          # ElasticNet正则化强度
        ELASTICNET_L1_RATIO = 0.5       # L1/L2比例 (0.5=等权重)
        MAX_FEATURES = 10               # 最终保留的最大特征数
        CV_FOLDS = 5                    # 交叉验证折数

    # ============ 模型训练参数 ============
    class ModelTraining:
        """模型训练参数"""
        TEST_SIZE = 0.30  # 测试集比例
        STRATIFY = True  # 是否分层抽样

        # 模型列表 (按优先级排序)
        MODELS = {
            "LogisticRegression": {
                "penalty": "elasticnet",
                "l1_ratio": 0.5,
                "solver": "saga",
                "max_iter": 5000,
                "class_weight": "balanced"  # 处理样本不平衡
            },
            "RandomForest": {
                "n_estimators": 300,
                "max_depth": 5,  # 限制深度防止过拟合
                "min_samples_leaf": 2,
                "max_features": "sqrt",  # 明确指定，随机性更好
                "class_weight": "balanced"
                # 注意: 此处删除了 "random_state": RANDOM_SEED
                # 因为在 model_training.py 中已经显式传入了 cfg.RANDOM_SEED
            },
            "XGBoost": {
                "n_estimators": 200,
                "max_depth": 3,  # 极其严格的深度限制防过拟合
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "eval_metric": "logloss",
                "min_child_weight": 3,  # 新增：防过拟合
                "gamma": 0.1  # 新增：最小分裂增益
            }
        }

        # 嵌套交叉验证
        NESTED_CV = True
        OUTER_CV_FOLDS = 10  # 外层CV折数
        INNER_CV_FOLDS = 5  # 内层CV折数 (超参数调优)

        # 评估指标
        SCORING_METRICS = ["roc_auc", "accuracy", "sensitivity", "specificity"]
    # ============ 模型解释参数 ============
    class Interpretation:
        """模型解释参数"""
        SHAP_SAMPLE_SIZE = None         # SHAP计算样本数 (None=全部)
        PDP_RESOLUTION = 50             # PDP曲线分辨率
        FEATURE_IMPORTANCE_PLOT = True  # 是否绘制特征重要性图
        
    # ============ 可视化参数 ============
    class Visualization:
        """可视化参数"""
        DPI = 300                       # 图像分辨率 (论文标准)
        FIGURE_FORMAT = "pdf"           # 图像格式: pdf / svg / png
        COLOR_PALETTE = "Set2"          # 色板: Set2 / Paired / tab10
        FONT_SIZE = 12
        FIGURE_SIZE = (8, 6)
        
    # ============ 临床转化参数 ============
    class Clinical:
        """临床转化相关"""
        TARGET_SENSITIVITY = 0.85       # 目标敏感性 (试纸设计)
        TARGET_SPECIFICITY = 0.80       # 目标特异性
        COST_ANALYSIS = True            # 是否进行成本效益分析
        
    # ============ 日志配置 ============
    LOGGING_LEVEL = "INFO"              # DEBUG / INFO / WARNING / ERROR
    LOG_FILE = RESULTS_DIR / "analysis.log"


# 实例化全局配置对象
cfg = Config()


# ============ 辅助函数 ============
def set_random_seed(seed=None):
    """设置全局随机种子,确保结果可复现"""
    import random
    import numpy as np
    
    if seed is None:
        seed = cfg.RANDOM_SEED
    
    random.seed(seed)
    np.random.seed(seed)
    
    # 如果使用深度学习框架
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    print(f"✅ 随机种子已设置: {seed}")


def get_config_summary():
    """打印当前配置摘要(用于论文Methods部分)"""
    summary = f"""
    ========================================
    实验配置摘要
    ========================================
    数据预处理:
      - 缺失值阈值: {cfg.Preprocessing.MISSING_THRESHOLD}
      - QC RSD阈值: {cfg.Preprocessing.QC_RSD_THRESHOLD}
      - 归一化方法: {cfg.Preprocessing.NORMALIZATION_METHOD}
    
    统计筛选:
      - P值阈值: {cfg.StatFilter.P_THRESHOLD}
      - FDR校正: {cfg.StatFilter.FDR_METHOD}
      - FC阈值: {cfg.StatFilter.FOLD_CHANGE_THRESHOLD}
    
    特征选择:
      - 方法: {cfg.FeatureSelection.METHOD}
      - 最大特征数: {cfg.FeatureSelection.MAX_FEATURES}
    
    模型训练:
      - 测试集比例: {cfg.ModelTraining.TEST_SIZE}
      - 嵌套CV: {cfg.ModelTraining.NESTED_CV}
      - 模型: {list(cfg.ModelTraining.MODELS.keys())}
    
    随机种子: {cfg.RANDOM_SEED}
    ========================================
    """
    print(summary)
    return summary


if __name__ == "__main__":
    # 测试配置
    get_config_summary()
    set_random_seed()