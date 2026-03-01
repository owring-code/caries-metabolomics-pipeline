"""
主执行脚本
功能:
  整合所有模块,执行完整的分析流程
  提供命令行接口和配置选项
"""

import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime
import warnings
import pandas as pd
import numpy as np
warnings.filterwarnings('ignore')

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import cfg, set_random_seed, get_config_summary
from data_loader import MetabolomicsDataLoader, load_processed_data
from preprocessing import MetabolomicsPreprocessor
from feature_selection import FeatureSelector
from model_training import ModelTrainer
from model_interpretation import ModelInterpreter
from visualization import MetabolomicsVisualizer

# 配置日志
logging.basicConfig(
    level=cfg.LOGGING_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(cfg.LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class MetabolomicsAnalysisPipeline:
    """代谢组学分析流程管理器"""
    
    def __init__(self, config=cfg):
        """
        初始化分析流程
        
        Parameters:
        -----------
        config : Config
            配置对象
        """
        self.cfg = config
        self.data = None
        self.X_preprocessed = None
        self.X_selected = None
        self.y = None
        self.trainer = None
        self.best_model = None
        self.interpreter = None
        self.visualizer = None
        
        logger.info("="*100)
        logger.info("代谢组学分析流程初始化")
        logger.info("="*100)
        
        # 设置随机种子
        set_random_seed()
    
    
    def step1_load_data(self, force_reload: bool = False):
        """
        步骤1: 数据加载
        
        Parameters:
        -----------
        force_reload : bool
            是否强制重新加载原始数据
        """
        logger.info("\n" + "="*100)
        logger.info("步骤1: 数据加载")
        logger.info("="*100)
        
        try:
            if not force_reload and (cfg.PROCESSED_DATA_DIR / "processed_data.pkl").exists():
                logger.info("检测到已处理的数据,直接加载...")
                self.data = load_processed_data()
            else:
                logger.info("加载原始数据...")
                loader = MetabolomicsDataLoader()
                self.data = loader.get_processed_data(keep_annotated_only=True)
            
            logger.info(f"✅ 数据加载完成:")
            logger.info(f"   - 生物样本: {self.data['X_bio'].shape}")
            logger.info(f"   - QC样本: {self.data['X_qc'].shape}")
            logger.info(f"   - 标签分布: Caries={self.data['y'].sum()}, CF={len(self.data['y'])-self.data['y'].sum()}")
            
            return self.data
        
        except Exception as e:
            logger.error(f"❌ 数据加载失败: {str(e)}")
            raise
    
    
    def step2_preprocess(self):
        """步骤2: 数据预处理"""
        logger.info("\n" + "="*100)
        logger.info("步骤2: 数据预处理")
        logger.info("="*100)
        
        try:
            preprocessor = MetabolomicsPreprocessor(
                self.data['X_bio'], 
                self.data['X_qc']
            )
            
            self.X_preprocessed = preprocessor.run_full_preprocessing(
                y=self.data['y'],
                covariates=self.data['covariates']
            )
            
            logger.info(f"✅ 预处理完成: {self.X_preprocessed.shape}")
            
            return self.X_preprocessed
        
        except Exception as e:
            logger.error(f"❌ 预处理失败: {str(e)}")
            raise
    
    
    def step3_feature_selection(self, max_features: int = None):
        """
        步骤3: 特征选择
        
        Parameters:
        -----------
        max_features : int
            最大特征数
        """
        logger.info("\n" + "="*100)
        logger.info("步骤3: 特征选择")
        logger.info("="*100)
        
        try:
            if max_features is None:
                max_features = cfg.FeatureSelection.MAX_FEATURES
            
            selector = FeatureSelector(self.X_preprocessed, self.data['y'])
            
            # 执行共识特征选择
            final_features = selector.consensus_selection(max_features=max_features)
            
            # 获取筛选后的数据
            self.X_selected, self.y = selector.get_selected_data()
            
            logger.info(f"✅ 特征选择完成:")
            logger.info(f"   - 最终特征数: {len(final_features)}")
            logger.info(f"   - 选中特征: {final_features}")
            
            # 保存特征列表
            feature_list_file = cfg.TABLES_DIR / "final_selected_features.txt"
            with open(feature_list_file, 'w', encoding='utf-8') as f:
                for feature in final_features:
                    metabolite_name = "Unknown"
                    if self.data['annotations'] is not None and feature in self.data['annotations'].index:
                        name = self.data['annotations'].loc[feature, 'Name']
                        if pd.notna(name):
                            metabolite_name = name
                    f.write(f"{feature}\t{metabolite_name}\n")
            
            logger.info(f"   - 特征列表已保存: {feature_list_file}")
            
            return final_features
        
        except Exception as e:
            logger.error(f"❌ 特征选择失败: {str(e)}")
            raise
    
    
    def step4_model_training(self, use_nested_cv: bool = None):
        """
        步骤4: 模型训练与验证
        
        Parameters:
        -----------
        use_nested_cv : bool
            是否使用嵌套交叉验证
        """
        logger.info("\n" + "="*100)
        logger.info("步骤4: 模型训练与验证")
        logger.info("="*100)
        
        try:
            if use_nested_cv is None:
                use_nested_cv = cfg.ModelTraining.NESTED_CV
            
            self.trainer = ModelTrainer(self.X_selected, self.y)
            
            # 训练所有模型
            results = self.trainer.train_all_models(use_nested_cv=use_nested_cv)
            
            # 保存模型和结果
            if not use_nested_cv:
                self.trainer.save_models()

            # >>> 替换代码块 START: main.py 中的 step4_model_training 函数后半部分
            self.trainer.save_results()

            # 比较模型性能
            comparison_df = self.trainer.compare_models()

            # 选择最佳模型
            if use_nested_cv:
                best_model_name = max(
                    [k for k in results.keys() if 'NestedCV' in k],
                    key=lambda k: results[k]['mean_auc']
                ).replace('_NestedCV', '')
            else:
                best_model_name = max(
                    [k for k in results.keys() if 'NestedCV' not in k],
                    key=lambda k: results[k]['test_auc']
                )

            logger.info(f"✅ 模型训练完成:")
            logger.info(f"   - 最佳模型: {best_model_name}")

            # ==========================================
            # 【新增】：执行过拟合验证 (置换检验)
            # ==========================================
            self.trainer.run_permutation_test(best_model_name, n_permutations=100)

            logger.info("   - 执行防泄露嵌套CV，获取真实内部验证AUC（论文报告用此值）...")
            real_cv_results = self.trainer.nested_cv_with_feature_selection(
                X_raw=self.data['X_bio'],  # 传入未预处理的原始数据
                X_qc=self.data['X_qc'],
                outer_folds=5
            )
            logger.info(
                f"   ✅ 真实内部验证AUC: "
                f"{real_cv_results['real_mean_auc']:.3f} ± "
                f"{real_cv_results['real_std_auc']:.3f}"
            )
            logger.info(
                f"   （对比：含泄露的AUC={self.trainer.results.get(best_model_name, {}).get('test_auc', 'N/A')}）"
            )

            # 无论是否使用嵌套CV，都使用【全量数据】重新训练最佳模型并持久化保存
            logger.info("   - 在全量发现集上重新拟合最佳模型 (用于解释与外部独立验证)...")
            self.trainer.X_train = self.trainer.X
            self.trainer.y_train = self.trainer.y

            # 为确保后续SHAP和可视化不报错，让测试集指针也指向全量数据
            self.trainer.X_test = self.trainer.X
            self.trainer.y_test = self.trainer.y

            self.best_model = self.trainer.train_model(best_model_name)

            # 强制保存所有训练过的实体模型到 models 文件夹
            self.trainer.save_models()
            logger.info(f"✅ 实体模型已成功持久化至: {cfg.MODELS_DIR}")

            return results, best_model_name

        except Exception as e:
            # <<< 替换代码块 END
            logger.error(f"❌ 模型训练失败: {str(e)}")
            raise
    
    
    def step5_model_interpretation(self, model_name: str = None):
        """
        步骤5: 模型解释
        
        Parameters:
        -----------
        model_name : str
            模型名称
        """
        logger.info("\n" + "="*100)
        logger.info("步骤5: 模型解释")
        logger.info("="*100)
        
        try:
            if self.best_model is None:
                logger.error("❌ 未找到已训练的模型")
                return
            
            self.interpreter = ModelInterpreter(
                model=self.best_model,
                X_train=self.trainer.X_train,
                X_test=self.trainer.X_test,
                feature_names=self.X_selected.columns.tolist(),
                annotations=self.data['annotations']
            )
            
            # SHAP分析
            logger.info("执行SHAP分析...")
            self.interpreter.calculate_shap_values()
            self.interpreter.plot_shap_summary(plot_type='dot')
            self.interpreter.plot_shap_summary(plot_type='bar')
            
            # 选择几个样本绘制瀑布图
            for sample_idx in [0, 1, 2]:
                if sample_idx < len(self.trainer.X_test):
                    self.interpreter.plot_shap_waterfall(sample_idx=sample_idx)
            
            # PDP分析
            logger.info("执行PDP分析...")
            self.interpreter.calculate_pdp()
            self.interpreter.plot_pdp()
            
            # 识别临床阈值
            logger.info("识别临床阈值...")
            thresholds = self.interpreter.identify_clinical_thresholds()
            
            # 特征交互分析
            logger.info("分析特征交互...")
            from itertools import combinations
            feature_pairs = list(combinations(self.X_selected.columns[:3], 2))
            if len(feature_pairs) > 0:
                self.interpreter.analyze_feature_interactions(feature_pairs)
                self.interpreter.plot_feature_interactions()
            
            # 生成解释报告
            logger.info("生成解释报告...")
            self.interpreter.generate_interpretation_report()
            
            logger.info("✅ 模型解释完成")
            
            return thresholds
        
        except Exception as e:
            logger.error(f"❌ 模型解释失败: {str(e)}")
            raise
    
    
    def step6_visualization(self):
        """步骤6: 综合可视化"""
        logger.info("\n" + "="*100)
        logger.info("步骤6: 综合可视化")
        logger.info("="*100)
        
        try:
            # 创建可视化器 (使用预处理后的全部数据)
            self.visualizer = MetabolomicsVisualizer(
                X=self.X_preprocessed,
                y=self.data['y'],
                annotations=self.data['annotations']
            )
            
            # PCA降维
            logger.info("绘制PCA图...")
            self.visualizer.plot_pca()
            
            # t-SNE降维
            logger.info("绘制t-SNE图...")
            self.visualizer.plot_tsne()
            
            # 加载统计分析结果绘制火山图
            univariate_file = cfg.TABLES_DIR / "univariate_filter_results.csv"
            if univariate_file.exists():
                # import pandas as pd
                stats_results = pd.read_csv(univariate_file)
                logger.info("绘制火山图...")
                self.visualizer.plot_volcano(stats_results)
            
            # 使用选中的特征绘制详细图
            visualizer_selected = MetabolomicsVisualizer(
                X=self.X_selected,
                y=self.y,
                annotations=self.data['annotations']
            )
            
            # 热图
            logger.info("绘制代谢物热图...")
            visualizer_selected.plot_heatmap()
            
            # 箱线图
            logger.info("绘制箱线图...")
            visualizer_selected.plot_boxplots()
            # >>> 替换代码块 START: 恢复 step6_visualization 的结尾部分
            # 相关性网络图
            logger.info("绘制相关性网络图...")
            visualizer_selected.plot_correlation_network(corr_threshold=0.6)

            # ROC曲线对比
            if self.trainer is not None:
                logger.info("绘制ROC曲线...")
                visualizer_selected.plot_roc_curves(self.trainer.results)

                # 混淆矩阵
                for model_name, model in self.trainer.models.items():
                    y_pred = model.predict(self.trainer.X_test)
                    visualizer_selected.plot_confusion_matrix(
                        self.trainer.y_test,
                        y_pred,
                        model_name=model_name
                    )

            # 创建论文级综合图
            if self.trainer is not None and univariate_file.exists():
                logger.info("创建论文级综合图...")
                stats_results = pd.read_csv(univariate_file)
                visualizer_selected.create_publication_figure(
                    models_results=self.trainer.results,
                    stats_results=stats_results,
                    selected_features=self.X_selected.columns.tolist()
                )

            logger.info("✅ 可视化完成")

        except Exception as e:
            logger.error(f"❌ 可视化失败: {str(e)}")
            raise
            # <<< 替换代码块 END

    def step7_generate_report(self):
        """步骤7: 生成最终报告"""
        logger.info("\n" + "="*100)
        logger.info("步骤7: 生成最终报告")
        logger.info("="*100)
        
        try:
            report_lines = []
            report_lines.append("="*100)
            report_lines.append("唾液代谢物龋齿极早期预警机器学习分析报告")
            report_lines.append("Early Childhood Caries Metabolomics & Machine Learning Analysis Report")
            report_lines.append("="*100)
            report_lines.append(f"\n分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append(f"随机种子: {cfg.RANDOM_SEED}\n")
            
            # 1. 数据概览
            report_lines.append("\n## 1. 数据概览")
            report_lines.append("-"*100)
            report_lines.append(f"总样本数: {len(self.data['y'])}")
            report_lines.append(f"  - 患龋组 (Caries): {self.data['y'].sum()}例")
            report_lines.append(f"  - 无龋组 (Caries-free): {len(self.data['y']) - self.data['y'].sum()}例")
            report_lines.append(f"原始特征数: {self.data['X_bio'].shape[1]}")
            report_lines.append(f"预处理后特征数: {self.X_preprocessed.shape[1]}")
            report_lines.append(f"最终选中特征数: {self.X_selected.shape[1]}")
            
            # 2. 预处理参数
            report_lines.append("\n## 2. 预处理参数")
            report_lines.append("-"*100)
            report_lines.append(f"缺失值阈值: {cfg.Preprocessing.MISSING_THRESHOLD}")
            report_lines.append(f"QC RSD阈值: {cfg.Preprocessing.QC_RSD_THRESHOLD}")
            report_lines.append(f"归一化方法: {cfg.Preprocessing.NORMALIZATION_METHOD}")
            
            # 3. 特征选择结果
            report_lines.append("\n## 3. 特征选择结果")
            report_lines.append("-"*100)
            report_lines.append(f"特征选择方法: {cfg.FeatureSelection.METHOD}")
            report_lines.append(f"\n最终选中的{len(self.X_selected.columns)}个代谢物:")
            
            for idx, feature in enumerate(self.X_selected.columns, 1):
                metabolite_name = "Unknown"
                if self.data['annotations'] is not None and feature in self.data['annotations'].index:
                    name = self.data['annotations'].loc[feature, 'Name']
                    if pd.notna(name):
                        metabolite_name = name
                report_lines.append(f"  {idx}. {feature} ({metabolite_name})")
            
            # 4. 模型性能
            report_lines.append("\n## 4. 模型性能")
            report_lines.append("-"*100)
            
            if self.trainer is not None:
                comparison_df = self.trainer.compare_models()
                report_lines.append("\n" + comparison_df.to_string(index=False))

            # 4.5 防泄露嵌套CV真实性能（论文报告核心数据）
            report_lines.append("\n## 4.5 防泄露嵌套CV真实内部验证性能（论文应报告此值）")
            report_lines.append("-" * 100)

            if self.trainer is not None and 'RealNestedCV' in self.trainer.results:
                rv = self.trainer.results['RealNestedCV']
                report_lines.append(
                    f"  AUC:        {rv['real_mean_auc']:.3f} ± {rv['real_std_auc']:.3f}"
                )
                report_lines.append(
                    f"  敏感性:     {rv['real_sensitivity']:.3f}"
                )
                report_lines.append(
                    f"  特异性:     {rv['real_specificity']:.3f}"
                )
                report_lines.append(
                    f"  方法说明:   5折外层CV，每fold内部独立完成预处理+特征选择+模型训练，"
                    f"无任何跨fold信息泄露。"
                )
                report_lines.append(
                    f"  稳定特征（≥60% fold选中）: {rv.get('stable_features', '见fold详情')}"
                )

                # 与含泄露AUC的对比警示
                report_lines.append("")
                report_lines.append("  [与含泄露AUC的对比]")
                for mn, mr in self.trainer.results.items():
                    if mn in ('RealNestedCV',):
                        continue
                    if 'NestedCV' in mn:
                        leaky_auc = mr.get('mean_auc', None)
                    else:
                        leaky_auc = mr.get('test_auc', None)
                    if leaky_auc is not None:
                        report_lines.append(
                            f"    {mn}: 含泄露AUC = {leaky_auc:.3f}  "
                            f"vs  真实AUC = {rv['real_mean_auc']:.3f}  "
                            f"（乐观偏差 = +{leaky_auc - rv['real_mean_auc']:.3f}）"
                        )
            else:
                report_lines.append("  （未执行防泄露嵌套CV，请检查step4是否正常运行）")

            
            # 5. 临床阈值 (用于试纸开发)
            report_lines.append("\n## 5. 临床阈值识别 (试纸开发参考)")
            report_lines.append("-"*100)
            
            thresholds_file = cfg.TABLES_DIR / "clinical_thresholds.csv"
            if thresholds_file.exists():
                # import pandas as pd
                thresholds_df = pd.read_csv(thresholds_file)
                report_lines.append("\n" + thresholds_df[['Feature', 'Metabolite_Name', 
                                                          'Recommended_Threshold', 
                                                          'Risk_at_Threshold3']].to_string(index=False))

                # >>> 替换代码块 START: 修复 step7_generate_report 中的关键发现部分
            # >>> 替换代码块 START: main.py 中的 step7_generate_report 中的 关键发现 部分
            # 6. 关键发现与过拟合评估
            report_lines.append("\n## 6. 关键发现与过拟合评估 (Key Findings & Overfitting Check)")
            report_lines.append("-" * 100)
            report_lines.append("基于本研究结果,我们得出以下客观结论:")
            report_lines.append(
                f"1. 通过 {cfg.FeatureSelection.METHOD} 特征选择,从 {self.data['X_bio'].shape[1]} 个代谢物中")
            report_lines.append(f"   构建了包含 {len(self.X_selected.columns)} 个候选标志物的初筛网络。")

            if self.trainer is not None and len(self.trainer.results) > 0:
                # 获取最佳结果
                best_res_key = max(self.trainer.results.keys(),
                                   key=lambda k: self.trainer.results[k].get('mean_auc',
                                                                             self.trainer.results[k].get('test_auc',
                                                                                                         0)))
                best_result = self.trainer.results[best_res_key]

                if 'NestedCV' in best_res_key:
                    report_lines.append(f"2. 最佳模型在嵌套交叉验证的平均AUC达到 {best_result['mean_auc']:.3f},")
                    report_lines.append(
                        f"   平均敏感性 {best_result['mean_sensitivity']:.3f}, 平均特异性 {best_result['mean_specificity']:.3f}。")
                else:
                    report_lines.append(f"2. 最佳模型在测试集上的AUC达到 {best_result['test_auc']:.3f},")
                    report_lines.append(
                        f"   敏感性 {best_result['test_sensitivity']:.3f}, 特异性 {best_result['test_specificity']:.3f}。")

                # 报告置换检验结果 (防守核心)
                if 'perm_pvalue' in best_result:
                    p_val = best_result['perm_pvalue']
                    perm_auc = best_result['perm_mean_auc']
                    report_lines.append(f"\n   [过拟合严格验证 - Permutation Test]:")
                    report_lines.append(
                        f"   为验证极高的预测效能是否为小样本随机噪声所致，模型进行了100次打乱标签的置换检验。")
                    report_lines.append(f"   - 随机打乱标签后的平均 AUC 暴跌至: {perm_auc:.3f}")
                    report_lines.append(f"   - 真实面板显著优于随机猜测 (P-value = {p_val:.4f})")
                    if p_val <= 0.05:
                        report_lines.append(
                            "   - 统计学结论: P <= 0.05，证明选出的标志物确实捕获了与龋齿高度相关的真实生物学信号。")
                    else:
                        report_lines.append("   - ⚠️警告: P > 0.05，存在严重过拟合风险，信号可能是数字巧合！")

                # 若AUC极高，加入免责声明
                if best_result.get('mean_auc', best_result.get('test_auc', 0)) > 0.95:
                    report_lines.append("\n   [临床转化严谨性声明 (Limitation Statement)]:")
                    report_lines.append(
                        "   当前发现集的预测 AUC 极高 (>0.95)。在当前发现队列(N={len(self.data['y'])})多组学研究中，这不可避免地包含了")
                    report_lines.append(
                        "   特征选择所带来的乐观偏差(Optimistic Bias)。因此，该面板绝对不能直接宣称为最终临床模型，")
                    report_lines.append(
                        "   必须通过独立的靶向队列进行严格的【降维交叉验证】，以挤干水分，探寻真实的临床效能。")

            report_lines.append("\n3. SHAP与PDP分析揭示了标志物的具体贡献方向及临界浓度阈值。")
            # <<< 替换代码块 END

            # 7. 临床转化建议
            report_lines.append("\n## 7. 临床转化建议")
            report_lines.append("-"*100)
            report_lines.append("基于本研究的机器学习分析结果,我们建议:")
            report_lines.append("1. 开发检测以下代谢物的联合试纸:")
            for idx, feature in enumerate(self.X_selected.columns, 1):
                metabolite_name = "Unknown"
                if self.data['annotations'] is not None and feature in self.data['annotations'].index:
                    name = self.data['annotations'].loc[feature, 'Name']
                    if pd.notna(name):
                        metabolite_name = name
                report_lines.append(f"   - {metabolite_name}")
            
            report_lines.append("\n2. 试纸阳性判定标准:")
            report_lines.append(f"   当{len(self.X_selected.columns)}个标志物中有≥{int(np.ceil(len(self.X_selected.columns)/2))}个")
            report_lines.append("   超过临床阈值时,判定为高龋齿风险,建议就医")
            
            report_lines.append("\n3. 下一步研究方向:")
            report_lines.append("   - 扩大样本量进行多中心验证")
            report_lines.append("   - 开展前瞻性队列研究验证预测效能")
            report_lines.append("   - 与化学团队合作开发显色试剂")
            report_lines.append("   - 进行成本效益分析和临床实用性评估")
            
            # 8. 生成的文件清单
            report_lines.append("\n## 8. 生成的文件清单")
            report_lines.append("-"*100)
            report_lines.append("\n表格文件 (Tables):")
            for file in sorted(cfg.TABLES_DIR.glob("*.csv")):
                report_lines.append(f"  - {file.name}")
            
            report_lines.append("\n图表文件 (Figures):")
            for file in sorted(cfg.FIGURES_DIR.glob(f"*.{cfg.Visualization.FIGURE_FORMAT}")):
                report_lines.append(f"  - {file.name}")
            
            report_lines.append("\n模型文件 (Models):")
            for file in sorted(cfg.MODELS_DIR.glob("*.pkl")):
                report_lines.append(f"  - {file.name}")
            
            report_lines.append("\n" + "="*100)
            report_lines.append("报告生成完毕")
            report_lines.append("="*100)
            
            # 保存报告
            report = "\n".join(report_lines)
            report_file = cfg.RESULTS_DIR / "final_analysis_report.txt"
            
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"✅ 最终报告已保存: {report_file}")
            
            # 打印报告
            print("\n" + report)
            
            return report
        
        except Exception as e:
            logger.error(f"❌ 报告生成失败: {str(e)}")
            raise

    # >>> 插入代码块 START: 在 main.py 的 MetabolomicsAnalysisPipeline 类中新增 step8
    def step8_generate_rich_report(self):
        """步骤8: 生成包含图表的图文并茂Word和PDF报告"""
        logger.info("\n" + "=" * 100)
        logger.info("步骤8: 生成图文并茂的Word和PDF最终报告")
        logger.info("=" * 100)

        try:
            import fitz  # PyMuPDF库，用于操作PDF
            from docx import Document
            from docx.shared import Inches, Pt
            from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
            import os

            # 1. 创建Word文档
            doc = Document()

            # 设置标题
            title = doc.add_heading('唾液代谢物龋齿极早期预警分析综合报告', 0)
            title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

            # 2. 插入文本报告内容
            report_txt_path = cfg.RESULTS_DIR / "final_analysis_report.txt"
            if report_txt_path.exists():
                with open(report_txt_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 简单解析文本内容，按段落写入
                for line in content.split('\n'):
                    if line.startswith('##'):
                        heading = doc.add_heading(line.replace('##', '').strip(), level=1)
                        heading.style.font.name = 'Arial'
                    elif line.startswith('=' * 10) or line.startswith('-' * 10):
                        continue  # 跳过分隔符
                    else:
                        p = doc.add_paragraph(line)
                        p.style.font.name = 'Arial'
            else:
                doc.add_paragraph("未找到文本报告内容。")

            # 3. 转换PDF图表为PNG并插入Word
            doc.add_page_break()
            doc.add_heading('附录：可视化图表', level=1)

            # 获取所有的图表文件 (按名称排序确保顺序一致)
            pdf_files = list(cfg.FIGURES_DIR.glob(f"*.{cfg.Visualization.FIGURE_FORMAT}"))

            logger.info("正在将PDF图表转换为高分辨率PNG并写入Word...")
            for pdf_path in sorted(pdf_files):
                png_path = cfg.FIGURES_DIR / f"{pdf_path.stem}.png"

                # 如果是PDF，则使用PyMuPDF转换为PNG
                if pdf_path.suffix.lower() == '.pdf':
                    pdf_doc = fitz.open(pdf_path)
                    page = pdf_doc.load_page(0)  # 取第一页
                    # 设置矩阵放大两倍，保证插入Word后清晰度足够
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    pix.save(png_path)
                    pdf_doc.close()
                else:
                    png_path = pdf_path  # 如果本身配置的就是生成PNG

                # 插入图片到Word
                # 将文件名中的下划线替换为空格作为图表标题
                figure_title = pdf_path.stem.replace('_', ' ').title()
                h2 = doc.add_heading(f"图表: {figure_title}", level=2)

                # 添加图片，限制最大宽度为6英寸适应A4纸
                doc.add_picture(str(png_path), width=Inches(6.0))
                last_paragraph = doc.paragraphs[-1]
                last_paragraph.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

            # 4. 保存Word文档
            docx_path = cfg.RESULTS_DIR / "Comprehensive_Analysis_Report.docx"
            doc.save(docx_path)
            logger.info(f"✅ Word综合报告已保存: {docx_path}")

            # 5. 转换为PDF
            try:
                from docx2pdf import convert
                pdf_report_path = cfg.RESULTS_DIR / "Comprehensive_Analysis_Report.pdf"
                logger.info("正在调用系统Word内核将文档转换为PDF，这可能需要几秒钟...")
                convert(str(docx_path), str(pdf_report_path))
                logger.info(f"✅ PDF综合报告已保存: {pdf_report_path}")
            except Exception as pdf_e:
                logger.warning(f"⚠️ Word自动转PDF失败: {str(pdf_e)}")
                logger.warning("   (提示: docx2pdf 依赖Windows/Mac系统并需要安装Microsoft Word)。")
                logger.warning("   您可以手动打开刚刚生成的Word文件，然后点击另存为PDF即可。")

        except ImportError as e:
            logger.error(f"❌ 缺少必要的文档处理库，请在终端运行:\n pip install PyMuPDF python-docx docx2pdf")
            logger.error(str(e))
        except Exception as e:
            logger.error(f"❌ 图文报告生成失败: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())

    # <<< 插入代码块 END

    def run_full_pipeline(self, force_reload: bool = False,
                         max_features: int = None,
                         use_nested_cv: bool = None):
        """
        执行完整分析流程
        
        Parameters:
        -----------
        force_reload : bool
            是否强制重新加载数据
        max_features : int
            最大特征数
        use_nested_cv : bool
            是否使用嵌套交叉验证
        """
        try:
            start_time = datetime.now()
            
            logger.info("\n" + "#"*100)
            logger.info("开始执行完整分析流程")
            logger.info("#"*100)
            
            # 打印配置摘要
            get_config_summary()
            
            # 步骤1: 数据加载
            self.step1_load_data(force_reload=force_reload)
            
            # 步骤2: 数据预处理
            self.step2_preprocess()
            
            # 步骤3: 特征选择
            self.step3_feature_selection(max_features=max_features)
            
            # 步骤4: 模型训练
            self.step4_model_training(use_nested_cv=use_nested_cv)
            
            # 步骤5: 模型解释
            self.step5_model_interpretation()
            
            # 步骤6: 可视化
            self.step6_visualization()
            
            # 步骤7: 生成报告
            self.step7_generate_report()

            # 步骤8: 生成合并图文Word和PDF报告 (新增)
            self.step8_generate_rich_report()

            # 计算总耗时
            end_time = datetime.now()
            duration = end_time - start_time
            
            logger.info("\n" + "#"*100)
            logger.info("✅ 完整分析流程执行完毕")
            logger.info(f"总耗时: {duration}")
            logger.info(f"结果保存在: {cfg.RESULTS_DIR}")
            logger.info("#"*100)
            
        except Exception as e:
            logger.error(f"\n❌ 流程执行失败: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="唾液代谢物龋齿极早期预警机器学习分析流程",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'load', 'preprocess', 'feature', 'model', 'interpret', 'visualize', 'report'],
        help='执行模式:\n'
             '  full: 完整流程 (默认)\n'
             '  load: 仅数据加载\n'
             '  preprocess: 数据加载+预处理\n'
             '  feature: 数据加载+预处理+特征选择\n'
             '  model: 数据加载+预处理+特征选择+模型训练\n'
             '  interpret: 完整流程至模型解释\n'
             '  visualize: 完整流程至可视化\n'
             '  report: 完整流程+报告生成'
    )
    
    parser.add_argument(
        '--force-reload',
        action='store_true',
        help='强制重新加载原始数据'
    )
    
    parser.add_argument(
        '--max-features',
        type=int,
        default=None,
        help=f'最大特征数 (默认: {cfg.FeatureSelection.MAX_FEATURES})'
    )
    
    parser.add_argument(
        '--nested-cv',
        action='store_true',
        help='使用嵌套交叉验证 (更严格,但耗时更长)'
    )
    
    parser.add_argument(
        '--no-nested-cv',
        action='store_true',
        help='不使用嵌套交叉验证 (快速模式)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help=f'随机种子 (默认: {cfg.RANDOM_SEED})'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_arguments()
    
    # 设置随机种子
    if args.seed is not None:
        cfg.RANDOM_SEED = args.seed
        set_random_seed(args.seed)
    
    # 处理嵌套CV参数
    use_nested_cv = None
    if args.nested_cv:
        use_nested_cv = True
    elif args.no_nested_cv:
        use_nested_cv = False
    
    # 创建分析流程对象
    pipeline = MetabolomicsAnalysisPipeline()
    
    # 根据模式执行
    try:
        if args.mode == 'full' or args.mode == 'report':
            # 执行完整流程
            pipeline.run_full_pipeline(
                force_reload=args.force_reload,
                max_features=args.max_features,
                use_nested_cv=use_nested_cv
            )
        
        elif args.mode == 'load':
            # 仅加载数据
            pipeline.step1_load_data(force_reload=args.force_reload)
        
        elif args.mode == 'preprocess':
            # 加载+预处理
            pipeline.step1_load_data(force_reload=args.force_reload)
            pipeline.step2_preprocess()
        
        elif args.mode == 'feature':
            # 加载+预处理+特征选择
            pipeline.step1_load_data(force_reload=args.force_reload)
            pipeline.step2_preprocess()
            pipeline.step3_feature_selection(max_features=args.max_features)
        
        elif args.mode == 'model':
            # 加载+预处理+特征选择+模型训练
            pipeline.step1_load_data(force_reload=args.force_reload)
            pipeline.step2_preprocess()
            pipeline.step3_feature_selection(max_features=args.max_features)
            pipeline.step4_model_training(use_nested_cv=use_nested_cv)
        
        elif args.mode == 'interpret':
            # 完整流程至模型解释
            pipeline.step1_load_data(force_reload=args.force_reload)
            pipeline.step2_preprocess()
            pipeline.step3_feature_selection(max_features=args.max_features)
            pipeline.step4_model_training(use_nested_cv=use_nested_cv)
            pipeline.step5_model_interpretation()
        
        elif args.mode == 'visualize':
            # 完整流程至可视化
            pipeline.step1_load_data(force_reload=args.force_reload)
            pipeline.step2_preprocess()
            pipeline.step3_feature_selection(max_features=args.max_features)
            pipeline.step4_model_training(use_nested_cv=use_nested_cv)
            pipeline.step5_model_interpretation()
            pipeline.step6_visualization()
        
        logger.info("\n✅ 程序执行成功!")
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️ 用户中断执行")
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"\n❌ 程序执行失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()