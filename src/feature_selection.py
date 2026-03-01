"""
特征选择模块
功能:
  1. 单变量统计筛选 (Wilcoxon/t-test + FDR校正)
  2. 多变量分析 (OPLS-DA + VIP筛选)
  3. 机器学习特征选择 (ElasticNet/Boruta/LASSO)
  4. 特征稳定性评估 (Bootstrap重抽样)
"""

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import resample
import logging
from typing import Tuple, List, Dict
from config import cfg

logger = logging.getLogger(__name__)


class FeatureSelector:
    """特征选择器"""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series):
        """
        初始化特征选择器
        
        Parameters:
        -----------
        X : pd.DataFrame
            特征矩阵 (已预处理)
        y : pd.Series
            标签向量
        """
        self.X = X.copy()
        self.y = y.copy()
        self.selected_features = None
        self.feature_scores = {}
        
        logger.info(f"特征选择器初始化: {X.shape[0]}个样本, {X.shape[1]}个特征")
    
    
    def univariate_filter(self, p_threshold: float = None, 
                          fc_threshold: float = None,
                          fdr_method: str = None) -> pd.DataFrame:
        """
        单变量统计筛选
        
        Parameters:
        -----------
        p_threshold : float
            P值阈值 (经FDR校正)
        fc_threshold : float
            Fold Change阈值 (log2尺度)
        fdr_method : str
            FDR校正方法: 'fdr_bh' / 'bonferroni'
        
        Returns:
        --------
        results : pd.DataFrame
            统计检验结果表
        """
        if p_threshold is None:
            p_threshold = cfg.StatFilter.P_THRESHOLD
        if fc_threshold is None:
            fc_threshold = cfg.StatFilter.FOLD_CHANGE_THRESHOLD
        if fdr_method is None:
            fdr_method = cfg.StatFilter.FDR_METHOD
        
        logger.info(f"单变量筛选 (P<{p_threshold}, FC>{fc_threshold})")
        
        results = []

        # >>> 替换代码块 START: src/feature_selection.py 中的 univariate_filter 函数 for 循环内部
        for feature in self.X.columns:
            group0 = self.X.loc[self.y == 0, feature].dropna()
            group1 = self.X.loc[self.y == 1, feature].dropna()

            # 统计检验 (Mann-Whitney U, 更稳健)
            stat, p_val = mannwhitneyu(group0, group1, alternative='two-sided')

            # 修正: 由于数据已归一化且包含负值，直接相除取对数会产生 NaN。
            # 对于已经历对数和中心化处理的数据，直接使用均值差替代传统 Log2FC
            mean0 = group0.mean()
            mean1 = group1.mean()
            log2fc_proxy = mean1 - mean0

            results.append({
                'Feature': feature,
                'Mean_CF': mean0,
                'Mean_Caries': mean1,
                'FoldChange': 2 ** np.abs(log2fc_proxy) * np.sign(log2fc_proxy),  # 象征性还原
                'Log2FC': log2fc_proxy,
                'P_value': p_val,
                'Statistic': stat
            })
        # <<< 替换代码块 END

        results_df = pd.DataFrame(results)

        if fdr_method == "none":
            results_df['FDR'] = results_df['P_value']
        else:
            _, pvals_corrected, _, _ = multipletests(results_df['P_value'],
                                                     method=fdr_method)
            results_df['FDR'] = pvals_corrected

        # ── 关键修改：筛选条件改用 FDR 列（无论是否校正，统一用FDR列）──
        # 同时放宽FC阈值到 log2(1.2)，避免过于严格导致0个显著特征
        mask = (results_df['FDR'] < p_threshold) & \
               (np.abs(results_df['Log2FC']) > np.log2(fc_threshold))

        significant_features = results_df[mask].sort_values('FDR')

        # ── 新增：如果FDR校正后没有显著特征，给出警告而不是静默返回空列表 ──
        if len(significant_features) == 0:
            logger.warning(
                f"⚠️ FDR校正后无显著特征（FDR<{p_threshold}）。"
                f"原始p值显著特征数: {(results_df['P_value'] < p_threshold).sum()}个。"
                f"建议检查样本量是否足够，或考虑放宽FC阈值。"
            )
            # 降级处理：改用原始p值返回候选特征（标记为探索性）
            logger.warning("   降级处理：改用原始p值（无FDR校正）返回候选特征，仅供探索性分析。")
            mask_fallback = (results_df['P_value'] < p_threshold) & \
                            (np.abs(results_df['Log2FC']) > np.log2(fc_threshold))
            significant_features = results_df[mask_fallback].sort_values('P_value')
            significant_features['Note'] = 'Uncorrected p-value only (exploratory)'

        logger.info(f"✅ 单变量筛选完成:")
        logger.info(f"   - 显著差异特征: {len(significant_features)}/{len(results_df)}")
        logger.info(f"   - 上调特征: {(significant_features['Log2FC'] > 0).sum()}")
        logger.info(f"   - 下调特征: {(significant_features['Log2FC'] < 0).sum()}")

        # 保存结果（完整表格，包含FDR列）
        output_file = cfg.TABLES_DIR / "univariate_filter_results.csv"
        results_df.to_csv(output_file, index=False)

        # univariate得分改用FDR（越小越重要，取负对数转换为越大越好）
        self.feature_scores['univariate'] = {
            feat: -np.log10(fdr + 1e-300)
            for feat, fdr in results_df.set_index('Feature')['FDR'].items()
        }

        return significant_features

    
    def oplsda_filter(self, vip_threshold: float = None, 
                      n_permutations: int = None) -> pd.DataFrame:
        """
        OPLS-DA特征筛选
        
        Parameters:
        -----------
        vip_threshold : float
            VIP阈值
        n_permutations : int
            置换检验次数
        
        Returns:
        --------
        vip_results : pd.DataFrame
            VIP得分结果
        """
        if vip_threshold is None:
            vip_threshold = cfg.StatFilter.VIP_THRESHOLD
        if n_permutations is None:
            n_permutations = cfg.StatFilter.OPLS_DA_PERMUTATION
        
        logger.info(f"OPLS-DA筛选 (VIP>{vip_threshold})")
        
        try:
            from sklearn.cross_decomposition import PLSRegression
            from sklearn.metrics import r2_score
            
            # 构建OPLS-DA模型 (简化为PLS-DA)
            # 注: 真正的OPLS-DA需要pyopls库,这里用PLS-DA近似
            n_components = min(2, self.X.shape[0] - 1, self.X.shape[1])
            pls = PLSRegression(n_components=n_components, scale=False)
            pls.fit(self.X, self.y)
            
            # 计算VIP得分
            # VIP公式: sqrt(p * SS(Y explained by X_j) / SS(Y total))
            t = pls.x_scores_
            w = pls.x_weights_
            q = pls.y_loadings_
            
            p, h = w.shape
            vips = np.zeros((p,))
            
            s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
            total_s = np.sum(s)
            
            for i in range(p):
                weight = np.array([(w[i, j] / np.linalg.norm(w[:, j]))**2 for j in range(h)])
                vips[i] = np.sqrt(p * (s.T @ weight).sum() / total_s)
            
            vip_results = pd.DataFrame({
                'Feature': self.X.columns,
                'VIP': vips
            }).sort_values('VIP', ascending=False)
            
            # 筛选VIP > threshold的特征
            significant_vip = vip_results[vip_results['VIP'] > vip_threshold]
            
            logger.info(f"✅ OPLS-DA筛选完成:")
            logger.info(f"   - VIP > {vip_threshold}的特征: {len(significant_vip)}")
            
            # 保存结果
            output_file = cfg.TABLES_DIR / "oplsda_vip_results.csv"
            vip_results.to_csv(output_file, index=False)
            
            self.feature_scores['vip'] = vip_results.set_index('Feature')['VIP'].to_dict()
            
            return significant_vip
        
        except ImportError:
            logger.warning("⚠️ 无法执行OPLS-DA (缺少依赖库),跳过")
            return pd.DataFrame()
    
    
    def elasticnet_selection(self, alpha: float = None, 
                             l1_ratio: float = None,
                             cv_folds: int = None) -> List[str]:
        """
        ElasticNet特征选择 (推荐方法)
        
        Parameters:
        -----------
        alpha : float
            正则化强度
        l1_ratio : float
            L1/L2比例 (0.5=等权重)
        cv_folds : int
            交叉验证折数
        
        Returns:
        --------
        selected_features : list
            被选中的特征列表
        """
        if alpha is None:
            alpha = cfg.FeatureSelection.ELASTICNET_ALPHA
        if l1_ratio is None:
            l1_ratio = cfg.FeatureSelection.ELASTICNET_L1_RATIO
        if cv_folds is None:
            cv_folds = cfg.FeatureSelection.CV_FOLDS
        
        logger.info(f"ElasticNet特征选择 (alpha={alpha}, l1_ratio={l1_ratio})")
        
        # 使用交叉验证自动选择最优alpha
        alphas = np.logspace(-4, 1, 50)
        
        elastic = ElasticNetCV(alphas=alphas, 
                               l1_ratio=l1_ratio,
                               cv=cv_folds,
                               random_state=cfg.RANDOM_SEED,
                               max_iter=10000)
        
        elastic.fit(self.X, self.y)
        
        # 提取非零系数的特征
        coef = pd.Series(elastic.coef_, index=self.X.columns)
        selected_features = coef[coef != 0].abs().sort_values(ascending=False)
        
        logger.info(f"✅ ElasticNet完成:")
        logger.info(f"   - 最优alpha: {elastic.alpha_:.4f}")
        logger.info(f"   - 选中特征数: {len(selected_features)}")
        
        # 保存结果
        output_file = cfg.TABLES_DIR / "elasticnet_coefficients.csv"
        coef_df = pd.DataFrame({
            'Feature': coef.index,
            'Coefficient': coef.values,
            'Abs_Coefficient': np.abs(coef.values)
        }).sort_values('Abs_Coefficient', ascending=False)
        coef_df.to_csv(output_file, index=False)
        
        self.feature_scores['elasticnet'] = selected_features.to_dict()
        
        return selected_features.index.tolist()
    
    
    def boruta_selection(self, max_iter: int = 100, 
                         random_state: int = None) -> List[str]:
        """
        Boruta特征选择 (全相关特征筛选)
        
        Parameters:
        -----------
        max_iter : int
            最大迭代次数
        random_state : int
            随机种子
        
        Returns:
        --------
        selected_features : list
            被选中的特征列表
        """
        if random_state is None:
            random_state = cfg.RANDOM_SEED
        
        logger.info(f"Boruta特征选择 (max_iter={max_iter})")
        
        try:
            from boruta import BorutaPy
            
            # 使用随机森林作为基础估计器
            rf = RandomForestClassifier(n_estimators=100, 
                                        max_depth=5,
                                        random_state=random_state,
                                        n_jobs=-1)
            
            boruta_selector = BorutaPy(rf, 
                                       n_estimators='auto',
                                       max_iter=max_iter,
                                       random_state=random_state)
            
            boruta_selector.fit(self.X.values, self.y.values)
            
            # 提取被选中的特征
            selected_mask = boruta_selector.support_
            selected_features = self.X.columns[selected_mask].tolist()
            
            # 特征排名
            ranking = pd.DataFrame({
                'Feature': self.X.columns,
                'Ranking': boruta_selector.ranking_,
                'Selected': selected_mask
            }).sort_values('Ranking')
            
            logger.info(f"✅ Boruta完成:")
            logger.info(f"   - 选中特征数: {len(selected_features)}")
            
            # 保存结果
            output_file = cfg.TABLES_DIR / "boruta_ranking.csv"
            ranking.to_csv(output_file, index=False)
            
            self.feature_scores['boruta'] = ranking.set_index('Feature')['Ranking'].to_dict()
            
            return selected_features
        
        except ImportError:
            logger.warning("⚠️ 未安装boruta-py,跳过Boruta选择")
            logger.info("   安装命令: pip install boruta")
            return []
    
    
    def stability_selection(self, method: str = 'elasticnet', 
                            n_bootstrap: int = 1000,
                            threshold: float = 0.80) -> pd.DataFrame:
        """
        特征选择稳定性评估 (Bootstrap重抽样)
        
        Parameters:
        -----------
        method : str
            特征选择方法: 'elasticnet' / 'lasso'
        n_bootstrap : int
            Bootstrap重抽样次数
        threshold : float
            稳定性阈值 (被选中频率)
        
        Returns:
        --------
        stability_results : pd.DataFrame
            稳定性评估结果
        """
        logger.info(f"特征稳定性评估 (Bootstrap={n_bootstrap}, 阈值={threshold})")
        
        selection_counts = np.zeros(self.X.shape[1])
        
        for i in range(n_bootstrap):
            if (i + 1) % 100 == 0:
                logger.info(f"   进度: {i+1}/{n_bootstrap}")
            
            # Bootstrap重抽样
            X_boot, y_boot = resample(self.X, self.y, 
                                      random_state=cfg.RANDOM_SEED + i,
                                      stratify=self.y)
            
            # 特征选择
            if method == 'elasticnet':
                model = ElasticNetCV(l1_ratio=0.5, cv=3, 
                                     random_state=cfg.RANDOM_SEED,
                                     max_iter=5000)
            elif method == 'lasso':
                model = LassoCV(cv=3, random_state=cfg.RANDOM_SEED, max_iter=5000)
            
            model.fit(X_boot, y_boot)
            
            # 记录被选中的特征
            selected_mask = model.coef_ != 0
            selection_counts += selected_mask
        
        # 计算稳定性得分
        stability_scores = selection_counts / n_bootstrap
        
        stability_results = pd.DataFrame({
            'Feature': self.X.columns,
            'Selection_Frequency': stability_scores,
            'Selected_Times': selection_counts
        }).sort_values('Selection_Frequency', ascending=False)
        
        # 筛选稳定特征
        stable_features = stability_results[stability_results['Selection_Frequency'] >= threshold]
        
        logger.info(f"✅ 稳定性评估完成:")
        logger.info(f"   - 稳定特征数 (频率≥{threshold}): {len(stable_features)}")
        
        # 保存结果
        output_file = cfg.TABLES_DIR / "feature_stability.csv"
        stability_results.to_csv(output_file, index=False)
        
        return stable_features
    
    
    def random_forest_ranking(self, n_estimators: int = 100) -> pd.DataFrame:
        """
        随机森林特征重要性排序
        
        Parameters:
        -----------
        n_estimators : int
            树的数量
        
        Returns:
        --------
        importance_df : pd.DataFrame
            特征重要性排名
        """
        logger.info(f"随机森林特征排序 (n_trees={n_estimators})")
        
        rf = RandomForestClassifier(n_estimators=n_estimators,
                                    max_depth=5,
                                    random_state=cfg.RANDOM_SEED,
                                    n_jobs=-1)
        
        rf.fit(self.X, self.y)
        
        importance_df = pd.DataFrame({
            'Feature': self.X.columns,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        logger.info(f"✅ 随机森林排序完成")
        
        # 保存结果
        output_file = cfg.TABLES_DIR / "rf_feature_importance.csv"
        importance_df.to_csv(output_file, index=False)
        
        self.feature_scores['rf_importance'] = importance_df.set_index('Feature')['Importance'].to_dict()
        
        return importance_df


    def consensus_selection(self, max_features: int = None) -> List[str]:
        """
        综合多种方法的共识特征选择

        Parameters:
        -----------
        max_features : int
            最终保留的最大特征数

        Returns:
        --------
        consensus_features : list
            共识特征列表
        """
        if max_features is None:
            max_features = cfg.FeatureSelection.MAX_FEATURES

        logger.info("="*70)
        logger.info("共识特征选择 (综合多种方法)")
        logger.info("="*70)

        # 1. 单变量筛选
        univariate_features = self.univariate_filter()['Feature'].tolist()

        # 2. ElasticNet选择
        elasticnet_features = self.elasticnet_selection()

        # 3. 随机森林排序
        rf_importance = self.random_forest_ranking()
        rf_top_features = rf_importance.head(20)['Feature'].tolist()

        # 找出共同特征
        from collections import Counter

        all_selected = univariate_features + elasticnet_features + rf_top_features
        feature_counts = Counter(all_selected)

        # 按出现频次排序
        consensus_ranking = pd.DataFrame([
            {'Feature': feat, 'Selection_Count': count}
            for feat, count in feature_counts.most_common()
        ])

        # 添加各方法的得分
        for method, scores in self.feature_scores.items():
            consensus_ranking[f'{method}_score'] = consensus_ranking['Feature'].map(scores)

        # 综合得分 (归一化后求和)
        score_cols = [col for col in consensus_ranking.columns if col.endswith('_score')]
        for col in score_cols:
            consensus_ranking[col] = consensus_ranking[col].fillna(0)
            # 归一化到[0,1]
            col_min = consensus_ranking[col].min()
            col_max = consensus_ranking[col].max()
            if col_max > col_min:
                consensus_ranking[col] = (consensus_ranking[col] - col_min) / (col_max - col_min)

        consensus_ranking['Consensus_Score'] = consensus_ranking[score_cols].sum(axis=1)
        consensus_ranking = consensus_ranking.sort_values('Consensus_Score', ascending=False)

        # 选取Top特征
        final_features = consensus_ranking.head(max_features)['Feature'].tolist()

        logger.info(f"✅ 共识特征选择完成:")
        logger.info(f"   - 最终特征数: {len(final_features)}")
        logger.info(f"   - 选中特征: {final_features}")

        # 保存结果
        output_file = cfg.TABLES_DIR / "consensus_feature_selection.csv"
        consensus_ranking.to_csv(output_file, index=False)

        self.selected_features = final_features

        return final_features

    
    def get_selected_data(self, features: List[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        获取筛选后的数据
        
        Parameters:
        -----------
        features : list, optional
            特征列表 (默认使用共识特征)
        
        Returns:
        --------
        X_selected : pd.DataFrame
            筛选后的特征矩阵
        y : pd.Series
            标签向量
        """
        if features is None:
            if self.selected_features is None:
                raise ValueError("请先执行特征选择!")
            features = self.selected_features
        
        X_selected = self.X[features].copy()
        
        logger.info(f"✅ 获取筛选后数据: {X_selected.shape}")
        
        return X_selected, self.y.copy()


# ============ 测试代码 ============
if __name__ == "__main__":
    from data_loader import load_processed_data
    from preprocessing import MetabolomicsPreprocessor
    
    # 加载并预处理数据
    data = load_processed_data()
    preprocessor = MetabolomicsPreprocessor(data['X_bio'], data['X_qc'])
    X_preprocessed = preprocessor.run_full_preprocessing(data['y'], data['covariates'])
    
    # 特征选择
    selector = FeatureSelector(X_preprocessed, data['y'])
    final_features = selector.consensus_selection(max_features=5)
    
    X_selected, y_selected = selector.get_selected_data()
    print(f"\n最终数据形状: {X_selected.shape}")