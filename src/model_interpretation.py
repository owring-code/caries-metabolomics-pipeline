"""
模型解释模块
功能:
  1. SHAP值分析 (全局+局部可解释性)
  2. 部分依赖图 (PDP - Partial Dependence Plots)
  3. 特征交互作用分析
  4. 临床阈值识别 (试纸开发关键)
  5. 个体样本预测解释
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, partial_dependence
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from config import cfg

logger = logging.getLogger(__name__)


class ModelInterpreter:
    """模型解释器"""
    
    def __init__(self, model: object, 
                 X_train: pd.DataFrame, 
                 X_test: pd.DataFrame,
                 feature_names: List[str] = None,
                 annotations: pd.DataFrame = None):
        """
        初始化模型解释器
        
        Parameters:
        -----------
        model : object
            训练好的模型
        X_train : pd.DataFrame
            训练集特征矩阵
        X_test : pd.DataFrame
            测试集特征矩阵
        feature_names : list, optional
            特征名称列表
        annotations : pd.DataFrame, optional
            代谢物注释信息 (用于获取化合物名称)
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names if feature_names else X_train.columns.tolist()
        self.annotations = annotations
        
        # 存储解释结果
        self.shap_values = None
        self.shap_explainer = None
        self.pdp_results = {}
        self.interaction_results = {}
        
        logger.info(f"模型解释器初始化完成: {len(self.feature_names)}个特征")
    
    
    def get_metabolite_name(self, feature_id: str) -> str:
        """
        获取代谢物的可读名称
        
        Parameters:
        -----------
        feature_id : str
            特征ID (如 M486T417)
        
        Returns:
        --------
        name : str
            代谢物名称
        """
        if self.annotations is not None and feature_id in self.annotations.index:
            metabolite_name = self.annotations.loc[feature_id, 'Name']
            if pd.notna(metabolite_name):
                return f"{metabolite_name}\n({feature_id})"
        return feature_id
    
    
    def calculate_shap_values(self, use_test_set: bool = True, 
                              sample_size: int = None) -> np.ndarray:
        """
        计算SHAP值 (SHapley Additive exPlanations)
        
        Parameters:
        -----------
        use_test_set : bool
            是否使用测试集 (True) 或训练集 (False)
        sample_size : int, optional
            抽样大小 (加速计算)
        
        Returns:
        --------
        shap_values : np.ndarray
            SHAP值数组
        """
        try:
            import shap
            
            logger.info("计算SHAP值...")
            
            # 选择数据集
            X_explain = self.X_test if use_test_set else self.X_train
            
            # 抽样 (如果指定)
            if sample_size is None:
                sample_size = cfg.Interpretation.SHAP_SAMPLE_SIZE
            
            if sample_size is not None and len(X_explain) > sample_size:
                X_explain = X_explain.sample(n=sample_size, random_state=cfg.RANDOM_SEED)
                logger.info(f"   抽样计算: {sample_size}个样本")
            
            # 选择合适的SHAP解释器
            model_type = type(self.model).__name__

            # >>> 替换代码块 START: src/model_interpretation.py 中的 calculate_shap_values 局部
            if 'RandomForest' in model_type or 'XGBoost' in model_type:
                # 树模型: 使用TreeExplainer (快速且精确)
                self.shap_explainer = shap.TreeExplainer(self.model)
                self.shap_values = self.shap_explainer.shap_values(X_explain)

                # 如果是二分类,取正类的SHAP值 (兼容新旧版本SHAP)
                if isinstance(self.shap_values, list):
                    self.shap_values = self.shap_values[1]
                elif isinstance(self.shap_values, np.ndarray) and len(self.shap_values.shape) == 3:
                    self.shap_values = self.shap_values[:, :, 1]
            # <<< 替换代码块 END
            
            elif 'Logistic' in model_type or 'Linear' in model_type:
                # 线性模型: 使用LinearExplainer
                self.shap_explainer = shap.LinearExplainer(self.model, self.X_train)
                self.shap_values = self.shap_explainer.shap_values(X_explain)
            
            else:
                # 通用模型: 使用KernelExplainer (慢但通用)
                logger.warning("   使用KernelExplainer,计算较慢...")
                background = shap.sample(self.X_train, 100)
                self.shap_explainer = shap.KernelExplainer(self.model.predict_proba, background)
                self.shap_values = self.shap_explainer.shap_values(X_explain)
                
                if isinstance(self.shap_values, list):
                    self.shap_values = self.shap_values[1]
            
            logger.info(f"✅ SHAP值计算完成: {self.shap_values.shape}")
            
            return self.shap_values
        
        except ImportError:
            logger.error("❌ 未安装shap库")
            logger.info("   安装命令: pip install shap")
            raise
    
    
    def plot_shap_summary(self, save_path: Path = None, 
                          max_display: int = 20,
                          plot_type: str = 'dot') -> plt.Figure:
        """
        绘制SHAP摘要图 (蜂巢图/条形图)
        
        Parameters:
        -----------
        save_path : Path, optional
            保存路径
        max_display : int
            最多显示的特征数
        plot_type : str
            图类型: 'dot' (蜂巢图) / 'bar' (条形图)
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        try:
            import shap
            
            if self.shap_values is None:
                self.calculate_shap_values()
            
            logger.info(f"绘制SHAP摘要图 (类型={plot_type})")
            
            # 准备数据
            X_display = self.X_test if len(self.X_test) <= len(self.X_train) else self.X_train
            
            # 替换特征名称为可读名称
            feature_names_display = [self.get_metabolite_name(f) for f in self.feature_names]
            
            # 创建图形
            plt.figure(figsize=(10, 8))
            
            if plot_type == 'dot':
                # 蜂巢图: 显示特征值(颜色)与SHAP值(x轴)的关系
                shap.summary_plot(self.shap_values, X_display, 
                                 feature_names=feature_names_display,
                                 max_display=max_display,
                                 show=False)
            
            elif plot_type == 'bar':
                # 条形图: 显示平均绝对SHAP值 (特征重要性)
                shap.summary_plot(self.shap_values, X_display,
                                 feature_names=feature_names_display,
                                 max_display=max_display,
                                 plot_type='bar',
                                 show=False)
            
            plt.tight_layout()
            
            # 保存
            if save_path is None:
                save_path = cfg.FIGURES_DIR / f"shap_summary_{plot_type}.{cfg.Visualization.FIGURE_FORMAT}"
            
            plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
            logger.info(f"✅ SHAP摘要图已保存: {save_path}")
            
            return plt.gcf()
        
        except Exception as e:
            logger.error(f"❌ SHAP摘要图绘制失败: {str(e)}")
            raise

    # >>> 替换代码块 START: src/model_interpretation.py 中的 plot_shap_waterfall 函数
    def plot_shap_waterfall(self, sample_idx: int = 0,
                            save_path: Path = None) -> plt.Figure:
        """绘制SHAP瀑布图 (单个样本的预测解释)"""
        try:
            import shap

            if self.shap_values is None:
                self.calculate_shap_values()

            logger.info(f"绘制SHAP瀑布图 (样本索引={sample_idx})")

            # 准备数据
            X_display = self.X_test if len(self.X_test) <= len(self.X_train) else self.X_train
            feature_names_display = [self.get_metabolite_name(f) for f in self.feature_names]

            # 处理 base_value (新版本SHAP中返回的可能是包含了两个类别的数组)
            base_val = 0
            if hasattr(self.shap_explainer, 'expected_value'):
                base_val = self.shap_explainer.expected_value
                if isinstance(base_val, (list, np.ndarray)):
                    base_val = base_val[1] if len(base_val) > 1 else base_val[0]

            # 创建Explanation对象
            explanation = shap.Explanation(
                values=self.shap_values[sample_idx],
                base_values=base_val,
                data=X_display.iloc[sample_idx].values,
                feature_names=feature_names_display
            )

            # 绘制瀑布图
            plt.figure(figsize=(10, 6))
            shap.waterfall_plot(explanation, show=False)
            plt.tight_layout()

            # 保存
            if save_path is None:
                save_path = cfg.FIGURES_DIR / f"shap_waterfall_sample_{sample_idx}.{cfg.Visualization.FIGURE_FORMAT}"

            plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
            logger.info(f"✅ SHAP瀑布图已保存: {save_path}")

            return plt.gcf()

        except Exception as e:
            logger.error(f"❌ SHAP瀑布图绘制失败: {str(e)}")
            raise
    
    def plot_shap_dependence(self, feature: str, 
                            interaction_feature: str = None,
                            save_path: Path = None) -> plt.Figure:
        """
        绘制SHAP依赖图 (单特征的SHAP值与特征值的关系)
        
        Parameters:
        -----------
        feature : str
            目标特征
        interaction_feature : str, optional
            交互特征 (用颜色显示)
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        try:
            import shap
            
            if self.shap_values is None:
                self.calculate_shap_values()
            
            logger.info(f"绘制SHAP依赖图: {feature}")
            
            X_display = self.X_test if len(self.X_test) <= len(self.X_train) else self.X_train
            feature_names_display = [self.get_metabolite_name(f) for f in self.feature_names]
            
            # 找到特征索引
            feature_idx = self.feature_names.index(feature)
            
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(feature_idx, self.shap_values, X_display,
                                feature_names=feature_names_display,
                                interaction_index=interaction_feature,
                                show=False)
            
            plt.tight_layout()
            
            # 保存
            if save_path is None:
                save_path = cfg.FIGURES_DIR / f"shap_dependence_{feature}.{cfg.Visualization.FIGURE_FORMAT}"
            
            plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
            logger.info(f"✅ SHAP依赖图已保存: {save_path}")
            
            return plt.gcf()
        
        except Exception as e:
            logger.error(f"❌ SHAP依赖图绘制失败: {str(e)}")
            raise
    
    
    def calculate_pdp(self, features: List[str] = None, 
                      grid_resolution: int = None) -> Dict:
        """
        计算部分依赖图 (Partial Dependence Plot)
        
        Parameters:
        -----------
        features : list, optional
            特征列表 (默认所有特征)
        grid_resolution : int
            网格分辨率
        
        Returns:
        --------
        pdp_results : dict
            PDP结果字典
        """
        if features is None:
            features = self.feature_names
        
        if grid_resolution is None:
            grid_resolution = cfg.Interpretation.PDP_RESOLUTION
        
        logger.info(f"计算PDP: {len(features)}个特征")
        
        for feature in features:
            try:
                feature_idx = self.feature_names.index(feature)
                
                # 计算PDP
                pdp_result = partial_dependence(
                    self.model, 
                    self.X_train, 
                    features=[feature_idx],
                    grid_resolution=grid_resolution,
                    kind='average'
                )
                
                self.pdp_results[feature] = {
                    'values': pdp_result['average'][0],
                    'grid_values': pdp_result['grid_values'][0],
                    'feature_name': self.get_metabolite_name(feature)
                }
                
                logger.info(f"   ✅ {feature} PDP计算完成")
            
            except Exception as e:
                logger.warning(f"   ⚠️ {feature} PDP计算失败: {str(e)}")
        
        logger.info(f"✅ PDP计算完成: {len(self.pdp_results)}个特征")
        
        return self.pdp_results
    
    
    def plot_pdp(self, features: List[str] = None, 
                 save_path: Path = None,
                 ncols: int = 2) -> plt.Figure:
        """
        绘制部分依赖图
        
        Parameters:
        -----------
        features : list, optional
            特征列表
        save_path : Path, optional
            保存路径
        ncols : int
            子图列数
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        if not self.pdp_results:
            self.calculate_pdp(features)
        
        if features is None:
            features = list(self.pdp_results.keys())
        
        logger.info(f"绘制PDP: {len(features)}个特征")
        
        # 计算子图布局
        nrows = int(np.ceil(len(features) / ncols))
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 4*nrows))
        axes = axes.flatten() if nrows * ncols > 1 else [axes]
        
        for idx, feature in enumerate(features):
            if feature not in self.pdp_results:
                continue
            
            ax = axes[idx]
            pdp_data = self.pdp_results[feature]
            
            # 绘制PDP曲线
            ax.plot(pdp_data['grid_values'], pdp_data['values'], 
                   linewidth=2, color='steelblue')
            
            # 添加参考线 (y=0.5, 即50%概率)
            ax.axhline(y=0.5, color='red', linestyle='--', 
                      linewidth=1, alpha=0.7, label='Risk=0.5')
            
            # 标注拐点 (斜率变化最大的点)
            values = pdp_data['values']
            grid_values = pdp_data['grid_values']
            
            # 计算一阶导数 (斜率)
            derivatives = np.diff(values) / np.diff(grid_values)
            
            # 找到斜率变化最大的点 (二阶导数)
            if len(derivatives) > 1:
                second_derivatives = np.abs(np.diff(derivatives))
                inflection_idx = np.argmax(second_derivatives) + 1
                
                inflection_x = grid_values[inflection_idx]
                inflection_y = values[inflection_idx]
                
                ax.scatter([inflection_x], [inflection_y], 
                          color='red', s=100, zorder=5, 
                          label=f'Threshold≈{inflection_x:.2f}')
                
                ax.axvline(x=inflection_x, color='red', linestyle=':', 
                          linewidth=1, alpha=0.5)
            
            # 设置标签
            ax.set_xlabel(f'{pdp_data["feature_name"]}\n(Concentration)', 
                         fontsize=10)
            ax.set_ylabel('Predicted Caries Risk', fontsize=10)
            ax.set_title(f'PDP: {pdp_data["feature_name"]}', fontsize=11, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        
        # 隐藏多余的子图
        for idx in range(len(features), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"pdp_plots.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ PDP图已保存: {save_path}")
        
        return fig
    
    
    def identify_clinical_thresholds(self, features: List[str] = None,
                                     target_sensitivity: float = None) -> pd.DataFrame:
        """
        识别临床阈值 (用于试纸开发)
        
        Parameters:
        -----------
        features : list, optional
            特征列表
        target_sensitivity : float
            目标敏感性
        
        Returns:
        --------
        thresholds_df : pd.DataFrame
            临床阈值表
        """
        if target_sensitivity is None:
            target_sensitivity = cfg.Clinical.TARGET_SENSITIVITY
        
        if not self.pdp_results:
            self.calculate_pdp(features)
        
        logger.info(f"识别临床阈值 (目标敏感性={target_sensitivity})")
        
        thresholds = []
        
        for feature, pdp_data in self.pdp_results.items():
            values = pdp_data['values']
            grid_values = pdp_data['grid_values']
            
            # 方法1: 找到最接近target_sensitivity的浓度
            closest_idx = np.argmin(np.abs(values - target_sensitivity))
            threshold_1 = grid_values[closest_idx]
            risk_1 = values[closest_idx]
            
            # 方法2: 找到斜率最大的点 (最大变化率)
            derivatives = np.diff(values) / np.diff(grid_values)
            max_slope_idx = np.argmax(np.abs(derivatives))
            threshold_2 = grid_values[max_slope_idx]
            risk_2 = values[max_slope_idx]
            
            # 方法3: 找到拐点 (二阶导数最大)
            if len(derivatives) > 1:
                second_derivatives = np.abs(np.diff(derivatives))
                inflection_idx = np.argmax(second_derivatives) + 1
                threshold_3 = grid_values[inflection_idx]
                risk_3 = values[inflection_idx]
            else:
                threshold_3 = threshold_2
                risk_3 = risk_2
            
            thresholds.append({
                'Feature': feature,
                'Metabolite_Name': self.get_metabolite_name(feature),
                'Threshold_Method1_TargetRisk': threshold_1,
                'Risk_at_Threshold1': risk_1,
                'Threshold_Method2_MaxSlope': threshold_2,
                'Risk_at_Threshold2': risk_2,
                'Threshold_Method3_Inflection': threshold_3,
                'Risk_at_Threshold3': risk_3,
                'Recommended_Threshold': threshold_3  # 推荐使用拐点
            })
        
        thresholds_df = pd.DataFrame(thresholds)
        
        # 保存结果
        output_file = cfg.TABLES_DIR / "clinical_thresholds.csv"
        thresholds_df.to_csv(output_file, index=False)
        logger.info(f"✅ 临床阈值已保存: {output_file}")
        
        # 打印结果
        print("\n" + "="*100)
        print("临床阈值识别结果 (用于试纸开发)")
        print("="*100)
        print(thresholds_df.to_string(index=False))
        print("="*100)
        
        return thresholds_df
    
    
    def analyze_feature_interactions(self, feature_pairs: List[Tuple[str, str]] = None) -> Dict:
        """
        分析特征交互作用
        
        Parameters:
        -----------
        feature_pairs : list of tuples, optional
            特征对列表 [(feature1, feature2), ...]
        
        Returns:
        --------
        interaction_results : dict
            交互作用结果
        """
        if feature_pairs is None:
            # 自动选择Top特征的所有组合
            from itertools import combinations
            top_features = self.feature_names[:min(3, len(self.feature_names))]
            feature_pairs = list(combinations(top_features, 2))
        
        logger.info(f"分析特征交互作用: {len(feature_pairs)}对特征")
        
        for feature1, feature2 in feature_pairs:
            try:
                feature1_idx = self.feature_names.index(feature1)
                feature2_idx = self.feature_names.index(feature2)
                
                # 计算2D PDP
                pdp_2d = partial_dependence(
                    self.model,
                    self.X_train,
                    features=[(feature1_idx, feature2_idx)],
                    grid_resolution=30,
                    kind='average'
                )
                
                self.interaction_results[f"{feature1}_{feature2}"] = {
                    'feature1': feature1,
                    'feature2': feature2,
                    'values': pdp_2d['average'][0],
                    'grid_values': pdp_2d['grid_values']
                }
                
                logger.info(f"   ✅ {feature1} × {feature2} 交互分析完成")
            
            except Exception as e:
                logger.warning(f"   ⚠️ {feature1} × {feature2} 交互分析失败: {str(e)}")
        
        return self.interaction_results
    
    
    def plot_feature_interactions(self, feature_pairs: List[Tuple[str, str]] = None,
                                  save_path: Path = None) -> plt.Figure:
        """
        绘制特征交互作用热图
        
        Parameters:
        -----------
        feature_pairs : list of tuples, optional
            特征对列表
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        if not self.interaction_results:
            self.analyze_feature_interactions(feature_pairs)
        
        logger.info(f"绘制特征交互图: {len(self.interaction_results)}对特征")
        
        n_pairs = len(self.interaction_results)
        ncols = 2
        nrows = int(np.ceil(n_pairs / ncols))
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5*nrows))
        axes = axes.flatten() if n_pairs > 1 else [axes]
        
        for idx, (pair_name, interaction_data) in enumerate(self.interaction_results.items()):
            ax = axes[idx]
            
            feature1 = interaction_data['feature1']
            feature2 = interaction_data['feature2']
            
            # 绘制2D热图
            im = ax.contourf(interaction_data['grid_values'][0],
                            interaction_data['grid_values'][1],
                            interaction_data['values'].T,
                            levels=20,
                            cmap='RdYlGn_r')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, label='Predicted Risk')
            
            # 设置标签
            ax.set_xlabel(self.get_metabolite_name(feature1), fontsize=10)
            ax.set_ylabel(self.get_metabolite_name(feature2), fontsize=10)
            ax.set_title(f'Interaction: {feature1} × {feature2}', 
                        fontsize=11, fontweight='bold')
        
        # 隐藏多余子图
        for idx in range(n_pairs, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"feature_interactions.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 特征交互图已保存: {save_path}")
        
        return fig
    
    
    def explain_prediction(self, sample_idx: int, 
                          y_true: int = None) -> Dict:
        """
        解释单个样本的预测结果
        
        Parameters:
        -----------
        sample_idx : int
            样本索引
        y_true : int, optional
            真实标签
        
        Returns:
        --------
        explanation : dict
            解释结果字典
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        logger.info(f"解释样本 {sample_idx} 的预测")
        
        # 获取样本数据
        X_sample = self.X_test.iloc[sample_idx]
        y_pred_proba = self.model.predict_proba(X_sample.values.reshape(1, -1))[0, 1]
        y_pred = int(y_pred_proba > 0.5)
        
        # 获取SHAP值
        shap_sample = self.shap_values[sample_idx]
        
        # 按SHAP值绝对值排序特征
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Metabolite_Name': [self.get_metabolite_name(f) for f in self.feature_names],
            'Feature_Value': X_sample.values,
            'SHAP_Value': shap_sample,
            'Abs_SHAP': np.abs(shap_sample),
            'Direction': ['↑ Risk' if s > 0 else '↓ Risk' for s in shap_sample]
        }).sort_values('Abs_SHAP', ascending=False)
        
        explanation = {
            'sample_idx': sample_idx,
            'predicted_probability': y_pred_proba,
            'predicted_class': y_pred,
            'true_class': y_true,
            'correct_prediction': (y_pred == y_true) if y_true is not None else None,
            'top_features': feature_importance
        }
        
        # 打印解释
        print("\n" + "="*100)
        print(f"样本 {sample_idx} 的预测解释")
        print("="*100)
        print(f"预测概率: {y_pred_proba:.3f}")
        print(f"预测类别: {'Caries' if y_pred == 1 else 'Caries-free'}")
        if y_true is not None:
            print(f"真实类别: {'Caries' if y_true == 1 else 'Caries-free'}")
            print(f"预测正确: {'✓' if y_pred == y_true else '✗'}")
        print("\n关键特征贡献 (Top 5):")
        print(feature_importance.head(5).to_string(index=False))
        print("="*100)
        
        return explanation
    
    
    def generate_interpretation_report(self, output_file: Path = None) -> str:
        """
        生成完整的模型解释报告
        
        Parameters:
        -----------
        output_file : Path, optional
            报告保存路径
        
        Returns:
        --------
        report : str
            报告内容
        """
        logger.info("生成模型解释报告...")
        
        report_lines = []
        report_lines.append("="*100)
        report_lines.append("模型解释报告 (Model Interpretation Report)")
        report_lines.append("="*100)
        report_lines.append("")
        
        # 1. SHAP全局重要性
        if self.shap_values is not None:
            report_lines.append("## 1. 特征全局重要性 (SHAP)")
            report_lines.append("")
            
            mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Mean_Abs_SHAP': mean_abs_shap
            }).sort_values('Mean_Abs_SHAP', ascending=False)
            
            report_lines.append(importance_df.to_string(index=False))
            report_lines.append("")
        
        # 2. 临床阈值
        if self.pdp_results:
            report_lines.append("## 2. 临床阈值 (用于试纸开发)")
            report_lines.append("")
            
            thresholds_df = self.identify_clinical_thresholds()
            report_lines.append(thresholds_df[['Feature', 'Metabolite_Name', 
                                              'Recommended_Threshold', 
                                              'Risk_at_Threshold3']].to_string(index=False))
            report_lines.append("")
        
        # 3. 特征方向性解释
        report_lines.append("## 3. 特征方向性解释")
        report_lines.append("")
        
        for feature in self.feature_names:
            if feature in self.pdp_results:
                pdp_data = self.pdp_results[feature]
                values = pdp_data['values']
                
                # 判断趋势
                trend = "正相关" if values[-1] > values[0] else "负相关"
                
                report_lines.append(f"- {self.get_metabolite_name(feature)}: {trend}")
                report_lines.append(f"  浓度↑ → 患龋风险{'↑' if trend == '正相关' else '↓'}")
        
        report_lines.append("")
        report_lines.append("="*100)
        
        report = "\n".join(report_lines)
        
        # 保存报��
        if output_file is None:
            output_file = cfg.RESULTS_DIR / "interpretation_report.txt"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"✅ 解释报告已保存: {output_file}")
        
        print(report)
        
        return report


# ============ 测试代码 ============
if __name__ == "__main__":
    from data_loader import load_processed_data
    from preprocessing import MetabolomicsPreprocessor
    from feature_selection import FeatureSelector
    from model_training import ModelTrainer
    
    # 完整流程
    data = load_processed_data()
    preprocessor = MetabolomicsPreprocessor(data['X_bio'], data['X_qc'])
    X_preprocessed = preprocessor.run_full_preprocessing(data['y'], data['covariates'])
    
    selector = FeatureSelector(X_preprocessed, data['y'])
    final_features = selector.consensus_selection(max_features=5)
    X_selected, y_selected = selector.get_selected_data()
    
    trainer = ModelTrainer(X_selected, y_selected)
    trainer.split_data()
    trainer.train_model('RandomForest')
    
    # 模型解释
    interpreter = ModelInterpreter(
        model=trainer.models['RandomForest'],
        X_train=trainer.X_train,
        X_test=trainer.X_test,
        annotations=data['annotations']
    )
    
    # SHAP分析
    interpreter.calculate_shap_values()
    interpreter.plot_shap_summary(plot_type='dot')
    interpreter.plot_shap_summary(plot_type='bar')
    interpreter.plot_shap_waterfall(sample_idx=0)
    
    # PDP分析
    interpreter.calculate_pdp()
    interpreter.plot_pdp()
    interpreter.identify_clinical_thresholds()
    
    # 特征交互
    interpreter.analyze_feature_interactions()
    interpreter.plot_feature_interactions()
    
    # 生成报告
    interpreter.generate_interpretation_report()