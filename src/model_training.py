"""
模型训练与验证模块
功能:
  1. 数据集划分 (分层抽样)
  2. 多模型训练 (Logistic Regression, Random Forest)
  3. 嵌套交叉验证 (Nested CV)
  4. 模型性能评估 (AUC, 敏感性, 特异性)
  5. 模型持久化
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import (train_test_split, StratifiedKFold, 
                                      cross_validate, GridSearchCV)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, confusion_matrix,
                              roc_curve, classification_report)
import joblib
import logging
from typing import Dict, Tuple, List
from config import cfg

logger = logging.getLogger(__name__)


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series):
        """
        初始化模型训练器
        
        Parameters:
        -----------
        X : pd.DataFrame
            特征矩阵
        y : pd.Series
            标签向量
        """
        self.X = X.copy()
        self.y = y.copy()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        
        logger.info(f"模型训练器初始化: {X.shape[0]}个样本, {X.shape[1]}个特征")
    
    
    def split_data(self, test_size: float = None, 
                   stratify: bool = None,
                   random_state: int = None) -> Tuple:
        """
        划分训练集和测试集
        
        Parameters:
        -----------
        test_size : float
            测试集比例
        stratify : bool
            是否分层抽样
        random_state : int
            随机种子
        
        Returns:
        --------
        X_train, X_test, y_train, y_test : tuple
            训练集和测试集
        """
        if test_size is None:
            test_size = cfg.ModelTraining.TEST_SIZE
        if stratify is None:
            stratify = cfg.ModelTraining.STRATIFY
        if random_state is None:
            random_state = cfg.RANDOM_SEED
        
        stratify_array = self.y if stratify else None
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,
            test_size=test_size,
            stratify=stratify_array,
            random_state=random_state
        )
        
        logger.info(f"✅ 数据集划分完成:")
        logger.info(f"   - 训练集: {len(self.X_train)} (Caries={self.y_train.sum()})")
        logger.info(f"   - 测试集: {len(self.X_test)} (Caries={self.y_test.sum()})")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    
    def train_model(self, model_name: str, params: Dict = None) -> object:
        """
        训练单个模型
        
        Parameters:
        -----------
        model_name : str
            模型名称: 'LogisticRegression' / 'RandomForest'
        params : dict, optional
            模型参数 (默认从config读取)
        
        Returns:
        --------
        model : object
            训练好的模型
        """
        if self.X_train is None:
            self.split_data()
        
        logger.info(f"训练模型: {model_name}")
        
        # 获取模型参数
        if params is None:
            params = cfg.ModelTraining.MODELS.get(model_name, {})

        # >>> 替换代码块 START: src/model_training.py 中的 train_model 函数
        # 实例化模型
        if model_name == 'LogisticRegression':
            model = LogisticRegression(**params, random_state=cfg.RANDOM_SEED)
        elif model_name == 'RandomForest':
            model = RandomForestClassifier(**params, random_state=cfg.RANDOM_SEED)
        elif model_name == 'XGBoost':
            from xgboost import XGBClassifier
            # 解决旧版本 xgboost 的警告问题，明确指定 eval_metric
            if 'eval_metric' not in params:
                params['eval_metric'] = 'logloss'
            model = XGBClassifier(**params, random_state=cfg.RANDOM_SEED, use_label_encoder=False)
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        # <<< 替换代码块 END
        
        # 训练
        model.fit(self.X_train, self.y_train)
        
        self.models[model_name] = model
        
        logger.info(f"✅ {model_name} 训练完成")
        
        return model
    
    
    def evaluate_model(self, model_name: str, model: object = None) -> Dict:
        """
        评估模型性能
        
        Parameters:
        -----------
        model_name : str
            模型名称
        model : object, optional
            模型对象 (默认从self.models获取)
        
        Returns:
        --------
        metrics : dict
            性能指标字典
        """
        if model is None:
            model = self.models.get(model_name)
            if model is None:
                raise ValueError(f"模型 {model_name} 未训练")
        
        # 预测
        y_pred_train = model.predict(self.X_train)
        y_pred_test = model.predict(self.X_test)
        y_prob_train = model.predict_proba(self.X_train)[:, 1]
        y_prob_test = model.predict_proba(self.X_test)[:, 1]
        
        # 计算指标
        metrics = {
            'model_name': model_name,
            'train_auc': roc_auc_score(self.y_train, y_prob_train),
            'test_auc': roc_auc_score(self.y_test, y_prob_test),
            'train_accuracy': accuracy_score(self.y_train, y_pred_train),
            'test_accuracy': accuracy_score(self.y_test, y_pred_test)
        }
        
        # 混淆矩阵 (测试集)
        tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred_test).ravel()
        
        metrics['test_sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['test_specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['test_ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
        metrics['test_npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        
        # ROC曲线数据
        fpr, tpr, thresholds = roc_curve(self.y_test, y_prob_test)
        metrics['roc_curve'] = {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds
        }
        
        self.results[model_name] = metrics
        
        logger.info(f"✅ {model_name} 评估完成:")
        logger.info(f"   - Test AUC: {metrics['test_auc']:.3f}")
        logger.info(f"   - Sensitivity: {metrics['test_sensitivity']:.3f}")
        logger.info(f"   - Specificity: {metrics['test_specificity']:.3f}")
        
        return metrics
    
    
    def nested_cross_validation(self, model_name: str, 
                                 outer_cv: int = None,
                                 inner_cv: int = None,
                                 param_grid: Dict = None) -> Dict:
        """
        嵌套交叉验证 (防止过拟合的金标准)
        
        Parameters:
        -----------
        model_name : str
            模型名称
        outer_cv : int
            外层CV折数
        inner_cv : int
            内层CV折数
        param_grid : dict
            超参数搜索空间
        
        Returns:
        --------
        nested_results : dict
            嵌套CV结果
        """
        if outer_cv is None:
            outer_cv = cfg.ModelTraining.OUTER_CV_FOLDS
        if inner_cv is None:
            inner_cv = cfg.ModelTraining.INNER_CV_FOLDS
        
        logger.info(f"嵌套交叉验证: {model_name} (外层={outer_cv}, 内层={inner_cv})")

        # >>> 替换代码块 START: src/model_training.py 中的 nested_cross_validation 函数
        # 定义基础模型
        if model_name == 'LogisticRegression':
            base_model = LogisticRegression(random_state=cfg.RANDOM_SEED, max_iter=5000, class_weight='balanced')
            if param_grid is None:
                param_grid = {
                    'C': [0.01, 0.1, 1, 10],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }

        elif model_name == 'RandomForest':
            base_model = RandomForestClassifier(random_state=cfg.RANDOM_SEED, class_weight='balanced')
            if param_grid is None:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [2, 3, 5],
                    'min_samples_leaf': [2, 4]
                }

        elif model_name == 'XGBoost':
            from xgboost import XGBClassifier
            base_model = XGBClassifier(random_state=cfg.RANDOM_SEED, use_label_encoder=False, eval_metric="logloss")
            if param_grid is None:
                param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [2, 3],  # 限制深度防止过拟合
                    'learning_rate': [0.01, 0.05, 0.1],
                    'subsample': [0.7, 0.9]
                }
        else:
            raise ValueError(f"嵌套CV暂不支持配置的模型: {model_name}")
        # <<< 替换代码块 END

        # 外层CV
        outer_cv_splitter = StratifiedKFold(n_splits=outer_cv, 
                                            shuffle=True, 
                                            random_state=cfg.RANDOM_SEED)
        
        nested_scores = {
            'test_auc': [],
            'test_sensitivity': [],
            'test_specificity': [],
            'best_params': []
        }
        
        fold = 1
        for train_idx, test_idx in outer_cv_splitter.split(self.X, self.y):
            logger.info(f"   外层CV: Fold {fold}/{outer_cv}")
            
            X_train_outer = self.X.iloc[train_idx]
            y_train_outer = self.y.iloc[train_idx]
            X_test_outer = self.X.iloc[test_idx]
            y_test_outer = self.y.iloc[test_idx]
            
            # 内层CV (超参数调优)
            inner_cv_splitter = StratifiedKFold(n_splits=inner_cv, 
                                                shuffle=True, 
                                                random_state=cfg.RANDOM_SEED)
            
            grid_search = GridSearchCV(base_model, param_grid, 
                                       cv=inner_cv_splitter,
                                       scoring='roc_auc',
                                       n_jobs=-1)
            
            grid_search.fit(X_train_outer, y_train_outer)
            
            # 在外层测试集评估
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test_outer)
            y_prob = best_model.predict_proba(X_test_outer)[:, 1]
            
            auc = roc_auc_score(y_test_outer, y_prob)
            tn, fp, fn, tp = confusion_matrix(y_test_outer, y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            nested_scores['test_auc'].append(auc)
            nested_scores['test_sensitivity'].append(sensitivity)
            nested_scores['test_specificity'].append(specificity)
            nested_scores['best_params'].append(grid_search.best_params_)
            
            fold += 1
        
        # 计算平均性能
        nested_results = {
            'model_name': model_name,
            'mean_auc': np.mean(nested_scores['test_auc']),
            'std_auc': np.std(nested_scores['test_auc']),
            'mean_sensitivity': np.mean(nested_scores['test_sensitivity']),
            'std_sensitivity': np.std(nested_scores['test_sensitivity']),
            'mean_specificity': np.mean(nested_scores['test_specificity']),
            'std_specificity': np.std(nested_scores['test_specificity']),
            'all_scores': nested_scores
        }
        
        logger.info(f"✅ 嵌套CV完成:")
        logger.info(f"   - 平均AUC: {nested_results['mean_auc']:.3f} ± {nested_results['std_auc']:.3f}")
        logger.info(f"   - 平均敏感性: {nested_results['mean_sensitivity']:.3f} ± {nested_results['std_sensitivity']:.3f}")
        logger.info(f"   - 平均特异性: {nested_results['mean_specificity']:.3f} ± {nested_results['std_specificity']:.3f}")
        
        self.results[f'{model_name}_NestedCV'] = nested_results
        
        return nested_results
    
    
    def train_all_models(self, use_nested_cv: bool = None) -> Dict:
        """
        训练所有配置的模型
        
        Parameters:
        -----------
        use_nested_cv : bool
            是否使用嵌套交叉验证
        
        Returns:
        --------
        all_results : dict
            所有模型的结果
        """
        if use_nested_cv is None:
            use_nested_cv = cfg.ModelTraining.NESTED_CV
        
        logger.info("="*70)
        logger.info("开始训练所有模型")
        logger.info("="*70)
        
        model_names = list(cfg.ModelTraining.MODELS.keys())
        
        if not use_nested_cv:
            # 简单训练+测试集验证
            self.split_data()
            
            for model_name in model_names:
                self.train_model(model_name)
                self.evaluate_model(model_name)
        
        else:
            # 嵌套交叉验证
            for model_name in model_names:
                self.nested_cross_validation(model_name)
        
        logger.info("="*70)
        logger.info("✅ 所有模型训练完成")
        logger.info("="*70)
        
        return self.results
    
    
    def save_models(self, output_dir: str = None):
        """
        保存训练好的模型
        
        Parameters:
        -----------
        output_dir : str
            输出目录
        """
        if output_dir is None:
            output_dir = cfg.MODELS_DIR
        
        for model_name, model in self.models.items():
            output_file = output_dir / f"{model_name}.pkl"
            joblib.dump(model, output_file)
            logger.info(f"✅ 模型已保存: {output_file}")
    
    
    def save_results(self, output_file: str = None):
        """
        保存评估结果
        
        Parameters:
        -----------
        output_file : str
            输出文件路径
        """
        if output_file is None:
            output_file = cfg.TABLES_DIR / "model_evaluation_results.csv"
        
        # 整理结果为DataFrame
        results_list = []
        for model_name, metrics in self.results.items():
            if 'NestedCV' not in model_name:
                results_list.append(metrics)
        
        if results_list:
            results_df = pd.DataFrame(results_list)
            # 移除roc_curve列 (不适合CSV)
            if 'roc_curve' in results_df.columns:
                results_df = results_df.drop('roc_curve', axis=1)
            
            results_df.to_csv(output_file, index=False)
            logger.info(f"✅ 评估结果已保存: {output_file}")
        
        # 保存嵌套CV结果
        nested_results = {k: v for k, v in self.results.items() if 'NestedCV' in k}
        if nested_results:
            nested_file = cfg.TABLES_DIR / "nested_cv_results.csv"
            nested_df = pd.DataFrame([
                {
                    'model': k.replace('_NestedCV', ''),
                    'mean_auc': v['mean_auc'],
                    'std_auc': v['std_auc'],
                    'mean_sensitivity': v['mean_sensitivity'],
                    'std_sensitivity': v['std_sensitivity'],
                    'mean_specificity': v['mean_specificity'],
                    'std_specificity': v['std_specificity']
                }
                for k, v in nested_results.items()
            ])
            nested_df.to_csv(nested_file, index=False)
            logger.info(f"✅ 嵌套CV结果已保存: {nested_file}")

    def compare_models(self) -> pd.DataFrame:
        """
        比较所有模型的性能

        Returns:
        --------
        comparison_df : pd.DataFrame
            模型比较表
        """
        comparison_data = []

        for model_name, metrics in self.results.items():

            # 跳过 RealNestedCV 汇总结果（它有自己的报告逻辑，结构不同）
            if model_name == 'RealNestedCV':
                continue

            if 'NestedCV' in model_name:
                # 标准嵌套CV结果（字段：mean_auc / std_auc 等）
                comparison_data.append({
                    'Model': model_name.replace('_NestedCV', ''),
                    'Method': 'Nested CV',
                    'AUC': f"{metrics['mean_auc']:.3f} ± {metrics['std_auc']:.3f}",
                    'Sensitivity': f"{metrics['mean_sensitivity']:.3f} ± {metrics['std_sensitivity']:.3f}",
                    'Specificity': f"{metrics['mean_specificity']:.3f} ± {metrics['std_specificity']:.3f}",
                    'Note': '内部验证（含泄露风险）'
                })
            else:
                # 普通Train-Test Split结果（字段：test_auc 等）
                comparison_data.append({
                    'Model': model_name,
                    'Method': 'Train-Test Split',
                    'AUC': f"{metrics['test_auc']:.3f}",
                    'Sensitivity': f"{metrics['test_sensitivity']:.3f}",
                    'Specificity': f"{metrics['test_specificity']:.3f}",
                    'Note': '内部验证（含泄露风险）'
                })

        comparison_df = pd.DataFrame(comparison_data)

        # ── 追加防泄露嵌套CV结果行 ──────────────────────────────────
        if 'RealNestedCV' in self.results:
            rv = self.results['RealNestedCV']
            real_row = pd.DataFrame([{
                'Model': 'All Models (RF)',
                'Method': '防泄露嵌套CV（论文报告用此值）',
                'AUC': f"{rv['real_mean_auc']:.3f} ± {rv['real_std_auc']:.3f}",
                'Sensitivity': f"{rv['real_sensitivity']:.3f}",
                'Specificity': f"{rv['real_specificity']:.3f}",
                'Note': '✅ 预处理+特征选择均在fold内完成，无数据泄露'
            }])
            comparison_df = pd.concat([comparison_df, real_row], ignore_index=True)

        print("\n" + "=" * 70)
        print("模型性能比较")
        print("=" * 70)
        print(comparison_df.to_string(index=False))
        print("=" * 70)

        # 保存到CSV
        comparison_df.to_csv(
            cfg.TABLES_DIR / "model_comparison_full.csv",
            index=False, encoding='utf-8-sig'
        )

        return comparison_df

    # >>> 替换代码块 START: src/model_training.py 中新增 run_permutation_test 方法
    def run_permutation_test(self, model_name: str, n_permutations: int = 100) -> Dict:
        """
        执行置换检验 (Permutation Test) 以量化过拟合程度
        """
        logger.info(f"执行置换检验 (n_permutations={n_permutations}): {model_name}")

        from sklearn.model_selection import permutation_test_score, StratifiedKFold

        model = self.models.get(model_name)
        if model is None:
            # 若使用了嵌套CV, models里可能没有基础模型, 取基础实例
            if model_name == 'LogisticRegression':
                model = LogisticRegression(**cfg.ModelTraining.MODELS['LogisticRegression'],
                                           random_state=cfg.RANDOM_SEED)
            elif model_name == 'RandomForest':
                model = RandomForestClassifier(**cfg.ModelTraining.MODELS['RandomForest'], random_state=cfg.RANDOM_SEED)
            elif model_name == 'XGBoost':
                from xgboost import XGBClassifier
                params = cfg.ModelTraining.MODELS['XGBoost'].copy()
                if 'eval_metric' not in params: params['eval_metric'] = 'logloss'
                model = XGBClassifier(**params, random_state=cfg.RANDOM_SEED, use_label_encoder=False)

        # 使用普通的5折交叉验证来进行打乱标签的测试
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.RANDOM_SEED)

        # 核心：permutation_test_score 会随机打乱标签 y 100次
        score, perm_scores, pvalue = permutation_test_score(
            model, self.X, self.y, scoring="roc_auc", cv=cv,
            n_permutations=n_permutations, n_jobs=-1, random_state=cfg.RANDOM_SEED
        )

        logger.info(
            f"✅ 置换检验完成: 真实AUC={score:.3f}, 随机平均AUC={np.mean(perm_scores):.3f}, P-value={pvalue:.4f}")

        # 将结果存入 self.results 以供报告调用
        res_key = model_name
        if f"{model_name}_NestedCV" in self.results:
            res_key = f"{model_name}_NestedCV"

        if res_key in self.results:
            self.results[res_key]['perm_pvalue'] = pvalue
            self.results[res_key]['perm_mean_auc'] = np.mean(perm_scores)

        return {'score': score, 'pvalue': pvalue, 'perm_mean_auc': np.mean(perm_scores)}
# <<< 替换代码块 END

# 在 ModelTrainer 类中，run_permutation_test 方法之后，增加以下方法

    def nested_cv_with_feature_selection(self,
                                          X_raw: pd.DataFrame,
                                          X_qc: pd.DataFrame,
                                          outer_folds: int = 5) -> Dict:
        """
        正确的嵌套CV：预处理和特征选择全部在fold内进行，防止数据泄露。
        用于报告真实的内部验证性能（写论文用这个AUC）。

        Parameters:
        -----------
        X_raw : pd.DataFrame
            未经预处理的原始生物样本矩阵
        X_qc : pd.DataFrame
            原始QC样本矩阵
        outer_folds : int
            外层CV折数（N=51建议用5折，避免测试集过小）
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score, confusion_matrix
        # 导入同目录的模块
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from preprocessing import MetabolomicsPreprocessor
        from feature_selection import FeatureSelector

        logger.info("=" * 70)
        logger.info(f"开始正确嵌套CV（防泄露版）: outer_folds={outer_folds}")
        logger.info("=" * 70)

        outer_cv = StratifiedKFold(n_splits=outer_folds,
                                    shuffle=True,
                                    random_state=cfg.RANDOM_SEED)

        fold_results = {
            'auc': [], 'sensitivity': [], 'specificity': [],
            'n_features': [], 'selected_features_per_fold': []
        }

        for fold_idx, (train_idx, test_idx) in enumerate(
                outer_cv.split(X_raw, self.y), 1):

            logger.info(f"  Fold {fold_idx}/{outer_folds} ...")

            X_train_raw = X_raw.iloc[train_idx]
            X_test_raw  = X_raw.iloc[test_idx]
            y_train     = self.y.iloc[train_idx]
            y_test      = self.y.iloc[test_idx]

            # ① 预处理：只在训练集fit，再transform测试集
            preprocessor = MetabolomicsPreprocessor(X_train_raw, X_qc)
            preprocessor.fit_preprocessing(y=y_train)
            X_train_proc = preprocessor.transform_preprocessing(X_train_raw)
            X_test_proc  = preprocessor.transform_preprocessing(X_test_raw)

            # ② 特征选择：只在训练集上选
            try:
                selector = FeatureSelector(X_train_proc, y_train)
                features = selector.consensus_selection(
                    max_features=cfg.FeatureSelection.MAX_FEATURES
                )
            except Exception as e:
                logger.warning(f"    Fold {fold_idx} 特征选择失败: {e}，跳过")
                continue

            if len(features) == 0:
                logger.warning(f"    Fold {fold_idx} 未选出特征，跳过")
                continue

            X_train_sel = X_train_proc[features]
            X_test_sel  = X_test_proc.reindex(columns=features, fill_value=0)

            # ③ 训练最佳模型（用RandomForest，稳定性最好）
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=3,
                class_weight='balanced',
                random_state=cfg.RANDOM_SEED
            )
            model.fit(X_train_sel, y_train)

            # ④ 在本fold的测试集上评估
            y_prob = model.predict_proba(X_test_sel)[:, 1]
            y_pred = model.predict(X_test_sel)

            try:
                auc_score = roc_auc_score(y_test, y_prob)
            except ValueError:
                logger.warning(f"    Fold {fold_idx} AUC计算失败（测试集只有一个类别），跳过")
                continue

            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            fold_results['auc'].append(auc_score)
            fold_results['sensitivity'].append(sensitivity)
            fold_results['specificity'].append(specificity)
            fold_results['n_features'].append(len(features))
            fold_results['selected_features_per_fold'].append(features)

            logger.info(f"    AUC={auc_score:.3f}, Sen={sensitivity:.3f}, "
                        f"Spe={specificity:.3f}, n_features={len(features)}")

        # 汇总结果
        real_auc  = float(np.mean(fold_results['auc']))
        real_std  = float(np.std(fold_results['auc']))
        real_sen  = float(np.mean(fold_results['sensitivity']))
        real_spe  = float(np.mean(fold_results['specificity']))

        logger.info("=" * 70)
        logger.info(f"✅ 正确嵌套CV完成（无数据泄露）:")
        logger.info(f"   真实AUC:  {real_auc:.3f} ± {real_std:.3f}")
        logger.info(f"   真实敏感性: {real_sen:.3f}")
        logger.info(f"   真实特异性: {real_spe:.3f}")
        logger.info("=" * 70)

        # 统计每个特征被选中的频率
        from collections import Counter
        all_selected = []
        for fl in fold_results['selected_features_per_fold']:
            all_selected.extend(fl)
        feature_freq = Counter(all_selected)
        stable_features = [f for f, cnt in feature_freq.most_common()
                           if cnt >= outer_folds * 0.6]  # 至少60%的fold选中

        logger.info(f"   稳定特征（≥60%fold选中）: {stable_features}")

        # 保存结果
        result_summary = {
            'real_mean_auc': real_auc,
            'real_std_auc':  real_std,
            'real_sensitivity': real_sen,
            'real_specificity': real_spe,
            'fold_details': fold_results,
            'stable_features': stable_features
        }

        # 写入CSV
        import pandas as pd
        summary_df = pd.DataFrame({
            'Metric': ['AUC', 'Sensitivity', 'Specificity'],
            'Mean':   [real_auc, real_sen, real_spe],
            'Std':    [real_std,
                       float(np.std(fold_results['sensitivity'])),
                       float(np.std(fold_results['specificity']))]
        })
        summary_df.to_csv(cfg.TABLES_DIR / "real_nested_cv_results.csv", index=False)

        self.results['RealNestedCV'] = result_summary
        return result_summary

# ============ 测试代码 ============
if __name__ == "__main__":
    from data_loader import load_processed_data
    from preprocessing import MetabolomicsPreprocessor
    from feature_selection import FeatureSelector
    
    # 完整流程
    data = load_processed_data()
    preprocessor = MetabolomicsPreprocessor(data['X_bio'], data['X_qc'])
    X_preprocessed = preprocessor.run_full_preprocessing(data['y'], data['covariates'])
    
    selector = FeatureSelector(X_preprocessed, data['y'])
    final_features = selector.consensus_selection(max_features=5)
    X_selected, y_selected = selector.get_selected_data()
    
    # 模型训练
    trainer = ModelTrainer(X_selected, y_selected)
    results = trainer.train_all_models(use_nested_cv=True)
    
    trainer.save_models()
    trainer.save_results()
    trainer.compare_models()