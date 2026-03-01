"""
数据预处理模块
功能:
  1. 质控样本筛选
  2. 缺失值处理
  3. 数据归一化 (Log + Pareto Scaling)
  4. 批次效应校正 (Combat/LOESS)
  5. 混杂因素检验
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu, chi2_contingency
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import logging
from typing import Tuple, Optional
from config import cfg

logger = logging.getLogger(__name__)


class MetabolomicsPreprocessor:
    """代谢组学数据预处理器"""
    
    def __init__(self, X_bio: pd.DataFrame, X_qc: Optional[pd.DataFrame] = None):
        """
        初始化预处理器
        
        Parameters:
        -----------
        X_bio : pd.DataFrame
            生物样本特征矩阵
        X_qc : pd.DataFrame, optional
            QC样本特征矩阵
        """
        self.X_bio = X_bio.copy()
        self.X_qc = X_qc.copy() if X_qc is not None else None
        self.removed_features = []
        
        logger.info("预处理器初始化完成")
    
    
    def filter_by_missing_rate(self, threshold: float = None) -> pd.DataFrame:
        """
        根据缺失率筛选特征
        
        Parameters:
        -----------
        threshold : float
            缺失率阈值 (默认从config读取)
        
        Returns:
        --------
        X_filtered : pd.DataFrame
            筛选后的特征矩阵
        """
        if threshold is None:
            threshold = cfg.Preprocessing.MISSING_THRESHOLD
        
        # 计算每个特征的缺失率
        missing_rate = self.X_bio.isnull().sum() / len(self.X_bio)
        
        # 筛选
        keep_features = missing_rate[missing_rate <= threshold].index
        removed_features = missing_rate[missing_rate > threshold].index
        
        self.X_bio = self.X_bio[keep_features]
        self.removed_features.extend(removed_features.tolist())
        
        logger.info(f"✅ 缺失率筛选 (阈值={threshold}):")
        logger.info(f"   - 保留特征: {len(keep_features)}")
        logger.info(f"   - 移除特征: {len(removed_features)}")
        
        return self.X_bio
    
    
    def filter_by_qc_rsd(self, threshold: float = None) -> pd.DataFrame:
        """
        根据QC样本RSD筛选特征
        
        Parameters:
        -----------
        threshold : float
            RSD阈值 (默认从config读取)
        
        Returns:
        --------
        X_filtered : pd.DataFrame
            筛选后的特征矩阵
        """
        if self.X_qc is None or len(self.X_qc) < 3:
            logger.warning("⚠️ QC样本不足,跳过RSD筛选")
            return self.X_bio
        
        if threshold is None:
            threshold = cfg.Preprocessing.QC_RSD_THRESHOLD
        
        # 计算RSD (Relative Standard Deviation)
        qc_mean = self.X_qc.mean()
        qc_std = self.X_qc.std()
        rsd = qc_std / (qc_mean + 1e-10)  # 避免除零
        
        # 筛选
        keep_features = rsd[rsd <= threshold].index
        removed_features = rsd[rsd > threshold].index
        
        # 仅保留在X_bio中存在的特征
        keep_features = keep_features.intersection(self.X_bio.columns)
        
        self.X_bio = self.X_bio[keep_features]
        self.removed_features.extend(removed_features.tolist())
        
        logger.info(f"✅ QC RSD筛选 (阈值={threshold}):")
        logger.info(f"   - 保留特征: {len(keep_features)}")
        logger.info(f"   - 移除特征: {len(removed_features)}")
        
        return self.X_bio
    
    
    def impute_missing_values(self, method: str = 'knn', n_neighbors: int = 5) -> pd.DataFrame:
        """
        缺失值填补
        
        Parameters:
        -----------
        method : str
            填补方法: 'knn' / 'half_min' / 'median'
        n_neighbors : int
            KNN邻居数
        
        Returns:
        --------
        X_imputed : pd.DataFrame
            填补后的特征矩阵
        """
        n_missing = self.X_bio.isnull().sum().sum()
        if n_missing == 0:
            logger.info("✅ 无缺失值,跳过填补")
            return self.X_bio
        
        logger.info(f"缺失值填补 (方法={method}, 总缺失数={n_missing})")
        
        if method == 'knn':
            imputer = KNNImputer(n_neighbors=n_neighbors)
            X_imputed_values = imputer.fit_transform(self.X_bio)
            self.X_bio = pd.DataFrame(X_imputed_values, 
                                      index=self.X_bio.index, 
                                      columns=self.X_bio.columns)
        
        elif method == 'half_min':
            # 用每个特征最小值的一半填补 (代谢组学常用)
            for col in self.X_bio.columns:
                min_val = self.X_bio[col].min()
                if pd.isna(min_val):
                    min_val = cfg.Preprocessing.MIN_VALUE_FOR_IMPUTATION
                self.X_bio[col].fillna(min_val / 2, inplace=True)
        
        elif method == 'median':
            self.X_bio.fillna(self.X_bio.median(), inplace=True)
        
        logger.info(f"✅ 缺失值填补完成")
        
        return self.X_bio


    def normalize_data(self, method: str = None) -> pd.DataFrame:
        """
        数据归一化

        Parameters:
        -----------
        method : str
            归一化方法: 'log_pareto' / 'zscore' / 'quantile'

        Returns:
        --------
        X_normalized : pd.DataFrame
            归一化后的���征矩阵
        """
        if method is None:
            method = cfg.Preprocessing.NORMALIZATION_METHOD

        logger.info(f"数据归一化 (方法={method})")

        if method == 'log_pareto':
            # Step 1: Log转换 (纠正偏态分布)
            X_log = np.log10(self.X_bio + 1)  # +1避免log(0)

            # Step 2: Pareto Scaling (保留方差结构)
            X_mean = X_log.mean()
            X_std = X_log.std()
            self.X_bio = (X_log - X_mean) / np.sqrt(X_std)

        elif method == 'zscore':
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(self.X_bio)
            self.X_bio = pd.DataFrame(X_scaled,
                                      index=self.X_bio.index,
                                      columns=self.X_bio.columns)

        elif method == 'quantile':
            from sklearn.preprocessing import QuantileTransformer
            qt = QuantileTransformer(output_distribution='normal', random_state=cfg.RANDOM_SEED)
            X_transformed = qt.fit_transform(self.X_bio)
            self.X_bio = pd.DataFrame(X_transformed,
                                      index=self.X_bio.index,
                                      columns=self.X_bio.columns)

        logger.info(f"✅ 归一化完成")

        return self.X_bio

    # 在 MetabolomicsPreprocessor 类中，normalize_data 函数之后，增加以下两个方法

    def fit_preprocessing(self, y=None, covariates=None):
        """
        只在训练集上拟合预处理参数（修复版：含协变量校正）
        """
        # 缺失率筛选
        missing_rate = self.X_bio.isnull().sum() / len(self.X_bio)
        self._keep_features_missing = missing_rate[
            missing_rate <= cfg.Preprocessing.MISSING_THRESHOLD].index

        # QC RSD筛选
        if self.X_qc is not None and len(self.X_qc) >= 3:
            qc_mean = self.X_qc.mean()
            qc_std = self.X_qc.std()
            rsd = qc_std / (qc_mean + 1e-10)
            self._keep_features_rsd = rsd[
                rsd <= cfg.Preprocessing.QC_RSD_THRESHOLD
                ].index.intersection(self._keep_features_missing)
        else:
            self._keep_features_rsd = self._keep_features_missing

        X_filtered = self.X_bio[self._keep_features_rsd].copy()

        # KNN填补（只fit训练集）
        from sklearn.impute import KNNImputer
        self._imputer = KNNImputer(n_neighbors=5)
        X_imputed_arr = self._imputer.fit_transform(X_filtered)
        X_imputed = pd.DataFrame(X_imputed_arr,
                                 index=X_filtered.index,
                                 columns=X_filtered.columns)

        # Log + Pareto Scaling（记录训练集均值和标准差）
        X_log = np.log10(X_imputed + 1)
        self._norm_mean = X_log.mean()
        self._norm_std = X_log.std()

        # ── 协变量校正参数（新增）──────────────────────────────
        # 在训练集上fit协变量回归系数
        self._covariate_regressors = {}
        if covariates is not None:
            X_normed = (X_log - self._norm_mean) / np.sqrt(self._norm_std)
            cov_to_correct = self._build_correction_covariates(covariates)
            if cov_to_correct is not None:
                common_idx = X_normed.index.intersection(cov_to_correct.index)
                cov_enc = pd.get_dummies(
                    cov_to_correct.loc[common_idx], drop_first=True
                ).astype(float)
                from sklearn.linear_model import LinearRegression
                for col in X_normed.columns:
                    lr = LinearRegression()
                    lr.fit(cov_enc.values,
                           X_normed.loc[common_idx, col].values)
                    self._covariate_regressors[col] = (lr, cov_enc.columns.tolist())
                self._cov_categories = cov_enc.columns.tolist()
                logger.info(f"✅ fit_preprocessing完成（含协变量校正），"
                            f"保留特征数: {len(self._keep_features_rsd)}")
                return self

        logger.info(f"✅ fit_preprocessing完成，"
                    f"保留特征数: {len(self._keep_features_rsd)}")
        return self

    def transform_preprocessing(self, X_new: pd.DataFrame,
                                covariates=None) -> pd.DataFrame:
        """
        用训练集参数transform新数据（修复版：含协变量校正）
        """
        cols = self._keep_features_rsd
        X_filtered = X_new.reindex(columns=cols, fill_value=0).copy()

        # KNN填补
        X_imputed_arr = self._imputer.transform(X_filtered)
        X_imputed = pd.DataFrame(X_imputed_arr,
                                 index=X_filtered.index,
                                 columns=X_filtered.columns)

        # Log + Pareto Scaling
        X_log = np.log10(X_imputed + 1)
        X_transformed = (X_log - self._norm_mean) / np.sqrt(self._norm_std)

        # ── 协变量校正（新增）──────────────────────────────────
        if self._covariate_regressors and covariates is not None:
            cov_to_correct = self._build_correction_covariates(covariates)
            if cov_to_correct is not None:
                common_idx = X_transformed.index.intersection(cov_to_correct.index)
                cov_enc = pd.get_dummies(
                    cov_to_correct.loc[common_idx], drop_first=True
                ).reindex(columns=self._cov_categories, fill_value=0).astype(float)

                for col in X_transformed.columns:
                    if col not in self._covariate_regressors:
                        continue
                    lr, _ = self._covariate_regressors[col]
                    pred = lr.predict(cov_enc.values)
                    X_transformed.loc[common_idx, col] -= pred

        return X_transformed

    def transform_preprocessing(self, X_new: pd.DataFrame) -> pd.DataFrame:
        """
        用训练集拟合的参数transform新数据（测试集/验证集）
        """
        # 只保留训练集选出的特征（测试集中没有的列用0填充）
        cols = self._keep_features_rsd
        X_filtered = X_new.reindex(columns=cols, fill_value=0).copy()

        # KNN填补（用训练集fit的imputer）
        X_imputed = self._imputer.transform(X_filtered)
        X_imputed = pd.DataFrame(X_imputed,
                                 index=X_filtered.index,
                                 columns=X_filtered.columns)

        # Log + Pareto Scaling（用训练集的均值和标准差）
        X_log = np.log10(X_imputed + 1)
        X_transformed = (X_log - self._norm_mean) / np.sqrt(self._norm_std)

        return X_transformed


    
    def batch_correction_combat(self, batch_labels: pd.Series) -> pd.DataFrame:
        """
        使用Combat进行批次校正
        
        Parameters:
        -----------
        batch_labels : pd.Series
            每个样本的批次标签
        
        Returns:
        --------
        X_corrected : pd.DataFrame
            批次校正后的特征矩阵
        """
        try:
            from combat.pycombat import pycombat
            
            logger.info("正在进行Combat批次校正...")
            
            # Combat需要转置矩阵 (特征×样本)
            X_transposed = self.X_bio.T
            
            # 执行批次校正
            X_corrected = pycombat(X_transposed, batch_labels)
            
            # 转回样本×特征
            self.X_bio = X_corrected.T
            
            logger.info("✅ Combat批次校正完成")
            
        except ImportError:
            logger.warning("⚠️ 未安装pycombat,跳过批次校正")
            logger.info("   安装命令: pip install pycombat")
        
        return self.X_bio
    
    
    def check_confounders(self, y: pd.Series, covariates: pd.DataFrame) -> pd.DataFrame:
        """
        检验混杂因素在两组间的分布
        
        Parameters:
        -----------
        y : pd.Series
            疾病标签
        covariates : pd.DataFrame
            混杂因素 (年龄、性别等)
        
        Returns:
        --------
        results : pd.DataFrame
            统计检验结果表
        """
        logger.info("检验混杂因素分布...")
        
        results = []
        
        for col in covariates.columns:
            if covariates[col].dtype in ['int64', 'float64']:
                # 连续变量: t检验或Mann-Whitney U检验
                group0 = covariates.loc[y == 0, col].dropna()
                group1 = covariates.loc[y == 1, col].dropna()
                
                # 正态性检验
                _, p_norm0 = stats.shapiro(group0)
                _, p_norm1 = stats.shapiro(group1)
                
                if p_norm0 > 0.05 and p_norm1 > 0.05:
                    # 正态分布: t检验
                    stat, p_val = stats.ttest_ind(group0, group1)
                    test = "t-test"
                else:
                    # 非正态: Mann-Whitney U
                    stat, p_val = mannwhitneyu(group0, group1, alternative='two-sided')
                    test = "Mann-Whitney U"
                
                results.append({
                    'Variable': col,
                    'Type': 'Continuous',
                    'Group0_mean': group0.mean(),
                    'Group1_mean': group1.mean(),
                    'Test': test,
                    'Statistic': stat,
                    'P_value': p_val,
                    'Significant': '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
                })
            
            else:
                # 分类变量: 卡方检验
                contingency_table = pd.crosstab(y, covariates[col])
                chi2, p_val, dof, expected = chi2_contingency(contingency_table)
                
                results.append({
                    'Variable': col,
                    'Type': 'Categorical',
                    'Group0_mode': covariates.loc[y == 0, col].mode()[0],
                    'Group1_mode': covariates.loc[y == 1, col].mode()[0],
                    'Test': 'Chi-square',
                    'Statistic': chi2,
                    'P_value': p_val,
                    'Significant': '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
                })
        
        results_df = pd.DataFrame(results)
        
        # 保存结果
        output_file = cfg.TABLES_DIR / "confounder_analysis.csv"
        results_df.to_csv(output_file, index=False)
        logger.info(f"✅ 混杂因素检验完成,结果已保存: {output_file}")
        
        # 打印结果
        print("\n" + "="*70)
        print("混杂因素分布检验结果")
        print("="*70)
        print(results_df.to_string(index=False))
        print("="*70)
        
        return results_df

    # >>> 替换代码块 START: src/preprocessing.py 中的 run_full_preprocessing 函数
    def run_full_preprocessing(self, y: Optional[pd.Series] = None,
                               covariates: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """执行完整预处理流程"""
        logger.info("=" * 70)
        logger.info("开始完整预处理流程")
        logger.info("=" * 70)

        # 1. 缺失率筛选
        self.filter_by_missing_rate()

        # 2. QC RSD筛选
        self.filter_by_qc_rsd()

        # 3. 缺失值填补 (将 'half_min' 替换为更稳健的 'knn')
        self.impute_missing_values(method='knn', n_neighbors=5)

        # 4. 数据归一化
        self.normalize_data()

        # 5. 混杂因素检验
        if y is not None and covariates is not None:
            self.check_confounders(y, covariates)

        logger.info("=" * 70)
        logger.info(f"✅ 预处理完成! 最终特征数: {self.X_bio.shape[1]}")
        logger.info("=" * 70)

        return self.X_bio

    def correct_covariates(self, y: pd.Series,
                           covariates: pd.DataFrame) -> pd.DataFrame:
        """
        用线性回归从每个代谢物中去除已知混杂变量（性别等）的线性效应
        必须在特征选择之前调用，否则特征选择会同时选出龋病信号和性别信号

        Parameters:
        -----------
        y : pd.Series
            疾病标签（只用于日志，不参与回归）
        covariates : pd.DataFrame
            混杂变量矩阵（如性别、氟化物牙膏使用情况）

        Returns:
        --------
        X_corrected : pd.DataFrame
            协变量校正后的特征矩阵
        """
        from sklearn.linear_model import LinearRegression
        import pandas as pd
        import numpy as np

        logger.info("协变量校正：回归掉混杂变量的线性效应...")

        if covariates is None or covariates.shape[1] == 0:
            logger.warning("⚠️ 无协变量信息，跳过协变量校正")
            return self.X_bio

        # 只取与 X_bio 样本对齐的协变量行
        common_idx = self.X_bio.index.intersection(covariates.index)
        if len(common_idx) < len(self.X_bio):
            logger.warning(f"⚠️ 协变量样本数({len(common_idx)})少于特征矩阵({len(self.X_bio)})，仅校正共有样本")
        X_aligned = self.X_bio.loc[common_idx].copy()
        cov_aligned = covariates.loc[common_idx].copy()

        # 对分类变量做 One-Hot 编码
        cov_encoded = pd.get_dummies(cov_aligned, drop_first=True).astype(float)

        logger.info(f"   协变量: {cov_encoded.columns.tolist()}")
        logger.info(f"   影响的样本数: {len(common_idx)}")

        # 对每个代谢物回归掉协变量
        X_corrected = X_aligned.copy()
        n_corrected = 0

        for col in X_aligned.columns:
            feat_vals = X_aligned[col].values
            if np.std(feat_vals) < 1e-10:
                continue  # 方差为零，跳过

            lr = LinearRegression()
            lr.fit(cov_encoded.values, feat_vals)
            residuals = feat_vals - lr.predict(cov_encoded.values)

            # 残差 + 截距（保留量纲中心）
            X_corrected[col] = residuals + lr.intercept_
            n_corrected += 1

        self.X_bio = X_corrected
        logger.info(f"✅ 协变量校正完成：{n_corrected}个代谢物已校正")
        logger.info(f"   校正变量: {cov_encoded.columns.tolist()}")

        return self.X_bio

    def run_full_preprocessing(self, y=None, covariates=None) -> pd.DataFrame:
        """执行完整预处理流程（含协变量校正）"""
        logger.info("=" * 70)
        logger.info("开始完整预处理流程")
        logger.info("=" * 70)

        # 1. 缺失率筛选
        self.filter_by_missing_rate()

        # 2. QC RSD筛选
        self.filter_by_qc_rsd()

        # 3. 缺失值填补
        self.impute_missing_values(method='knn', n_neighbors=5)

        # 4. 数据归一化
        self.normalize_data()

        # 5. 协变量校正（新增，在特征选择之前）
        if y is not None and covariates is not None:
            # 构建需要校正的协变量：性别 + 氟化物牙膏
            cov_to_correct = self._build_correction_covariates(covariates)
            if cov_to_correct is not None:
                self.correct_covariates(y, cov_to_correct)

        # 6. 混杂因素检验（报告用）
        if y is not None and covariates is not None:
            self.check_confounders(y, covariates)

        logger.info("=" * 70)
        logger.info(f"✅ 预处理完成! 最终特征数: {self.X_bio.shape[1]}")
        logger.info("=" * 70)

        return self.X_bio

    def _build_correction_covariates(self, covariates: pd.DataFrame):
        """
        从 covariates 中提取需要校正的变量
        目前校正：性别、氟化物牙膏使用
        """
        import pandas as pd

        cols_to_use = []

        # 性别（显著混杂，p<0.0001）
        gender_col = None
        for col in covariates.columns:
            if 'gender' in col.lower() or 'sex' in col.lower():
                gender_col = col
                break
        if gender_col:
            cols_to_use.append(gender_col)
            logger.info(f"   将校正性别变量: {gender_col}")

        # 氟化物牙膏（p=0.028）
        fluoride_col = None
        for col in covariates.columns:
            if 'fluoride' in col.lower() or 'toothpaste' in col.lower():
                fluoride_col = col
                break
        if fluoride_col:
            cols_to_use.append(fluoride_col)
            logger.info(f"   将校正氟化物牙膏变量: {fluoride_col}")

        if not cols_to_use:
            logger.warning("⚠️ 未找到性别/氟化物牙膏协变量列，跳过协变量校正")
            return None

        return covariates[cols_to_use].copy()

    # <<< 替换代码块 END

# ============ 测试代码 ============
if __name__ == "__main__":
    from data_loader import load_processed_data
    
    # 加载数据
    data = load_processed_data()
    X_bio = data['X_bio']
    X_qc = data['X_qc']
    y = data['y']
    covariates = data['covariates']
    
    # 预处理
    preprocessor = MetabolomicsPreprocessor(X_bio, X_qc)
    X_preprocessed = preprocessor.run_full_preprocessing(y, covariates)
    
    print(f"\n预处理后的数据形状: {X_preprocessed.shape}")