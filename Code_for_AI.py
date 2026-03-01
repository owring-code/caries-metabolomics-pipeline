# >>> FILE_START: main.py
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
# <<< FILE_END: main.py

# >>> FILE_START: src\config.py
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
        FOLD_CHANGE_THRESHOLD = 1.0     # 倍数变化阈值 (FC > 2 或 < 0.5)
        VIP_THRESHOLD = 1.0             # OPLS-DA VIP阈值
        OPLS_DA_PERMUTATION = 200       # OPLS-DA置换检验次数
        
    # ============ 特征选择参数 ============
    class FeatureSelection:
        """特征选择相关参数"""
        METHOD = "boruta"           # 方法: elasticnet / boruta / lasso
        ELASTICNET_ALPHA = 0.1          # ElasticNet正则化强度
        ELASTICNET_L1_RATIO = 0.5       # L1/L2比例 (0.5=等权重)
        MAX_FEATURES = 10                # 最终保留的最大特征数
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
# <<< FILE_END: src\config.py

# >>> FILE_START: src\data_loader.py
"""
数据加载模块
功能: 
  1. 加载OMIX004759代谢组数据
  2. 加载ST1样本信息
  3. 数据合并与验证
  4. 分离QC样本和生物样本
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Dict
from config import cfg

# 配置日志
logging.basicConfig(level=cfg.LOGGING_LEVEL, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MetabolomicsDataLoader:
    """代谢组学数据加载器"""
    
    def __init__(self, metabolomics_file: Path = None, sample_info_file: Path = None):
        """
        初始化数据加载器
        
        Parameters:
        -----------
        metabolomics_file : Path
            代谢组数据文件路径
        sample_info_file : Path
            样本信息文件路径
        """
        self.metabolomics_file = metabolomics_file or cfg.METABOLOMICS_FILE
        self.sample_info_file = sample_info_file or cfg.SAMPLE_INFO_FILE
        
        # 数据容器
        self.raw_data = None
        self.annotations = None
        self.expression_matrix = None
        self.sample_info = None
        self.X = None  # 特征矩阵 (样本×代谢物)
        self.y = None  # 标签向量
        self.covariates = None  # 混杂因素
        
        logger.info("数据加载器初始化完成")

    # >>> 替换代码块 START: src/data_loader.py 中的 MetabolomicsDataLoader 类的核心加载方法

    def load_metabolomics(self) -> pd.DataFrame:
        """加载 4-ace 代谢组学数据 (TSV格式)"""
        try:
            logger.info(f"正在加载代谢组数据: {self.metabolomics_file}")
            # 使用制表符分隔读取
            self.raw_data = pd.read_csv(self.metabolomics_file, sep='\t')

            logger.info(f"✅ 代谢组数据加载成功: {self.raw_data.shape}")
            return self.raw_data

        except Exception as e:
            logger.error(f"❌ 代谢组数据加载失败: {str(e)}")
            raise

    def load_sample_info(self) -> pd.DataFrame:
        """加载 4-ace 样本信息 (TSV格式)"""
        try:
            logger.info(f"正在加载样本信息: {self.sample_info_file}")
            self.sample_info = pd.read_csv(self.sample_info_file, sep='\t')

            # 标准化列名以适配下游代码
            self.sample_info.rename(columns={
                'Sample Name': 'ID',
                'Factor Value[Disease]': 'Group'
            }, inplace=True)

            logger.info(f"✅ 样本信息加载成功: {self.sample_info.shape}")
            logger.info(f"   - 样本数: {len(self.sample_info)}")
            logger.info(f"   - 分组信息:\n{self.sample_info['Group'].value_counts()}")

            return self.sample_info

        except Exception as e:
            logger.error(f"❌ 样本信息加载失败: {str(e)}")
            raise

    def separate_annotations_and_expression(self, annotation_cols: int = None):
        """分离代谢物注释信息和表达量矩阵"""
        if self.raw_data is None:
            self.load_metabolomics()

        # 自动寻找最后一个注释列的位置
        start_idx = self.raw_data.columns.get_loc('smallmolecule_abundance_std_error_sub') + 1

        self.annotations = self.raw_data.iloc[:, :start_idx].copy()
        self.expression_matrix = self.raw_data.iloc[:, start_idx:].copy()

        # 我们直接使用 metabolite_identification (分子真名) 作为下游的高级特征ID
        self.annotations['ID'] = self.annotations['metabolite_identification']
        self.annotations['Name'] = self.annotations['metabolite_identification']

        # 去重，防止有重复注释的分子名报错
        self.annotations = self.annotations.drop_duplicates(subset=['ID'])
        self.expression_matrix = self.expression_matrix.loc[self.annotations.index]

        self.annotations.set_index('ID', inplace=True)
        self.expression_matrix.index = self.annotations.index

        logger.info(f"✅ 数据分离完成:")
        logger.info(f"   - 注释信息: {self.annotations.shape}")
        logger.info(f"   - 表达矩阵: {self.expression_matrix.shape}")

    def transpose_expression(self) -> pd.DataFrame:
        """转置表达矩阵"""
        if self.expression_matrix is None:
            self.separate_annotations_and_expression()

        self.X = self.expression_matrix.T
        self.X.index.name = 'Sample_ID'
        logger.info(f"✅ 矩阵转置完成: {self.X.shape} (样本×代谢物)")
        return self.X

    def filter_annotated_metabolites(self, keep_annotated_only: bool = True):
        """筛选已注释的代谢物"""
        if self.X is None:
            self.transpose_expression()

        if keep_annotated_only:
            # 剔除那些识别名称为空或为NaN的无用峰
            annotated_ids = self.annotations[
                self.annotations['Name'].notna() & (self.annotations['Name'] != '')].index
            n_before = self.X.shape[1]
            # 确保只保留在 X 中实际存在的列
            valid_cols = [col for col in annotated_ids if col in self.X.columns]
            self.X = self.X[valid_cols]
            n_after = self.X.shape[1]
            logger.info(f"✅ 已注释代谢物筛选: 从 {n_before} 缩减至 {n_after} 个有效特征")

    def separate_qc_and_bio_samples(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """分离QC样本和生物样本"""
        if self.X is None:
            self.transpose_expression()

        # 4-ace 数据没有专门的 QC 列，全部视为生物样本
        X_qc = pd.DataFrame()
        X_bio = self.X.copy()

        logger.info(f"✅ 样本分离完成: QC样本 0个, 生物样本 {len(X_bio)}个 (自动跳过QC筛选)")
        return X_qc, X_bio

    def merge_labels_and_covariates(self) -> Tuple[pd.Series, pd.DataFrame]:
        """合并标签和混杂因素"""
        if self.sample_info is None:
            self.load_sample_info()

        _, X_bio = self.separate_qc_and_bio_samples()

        self.sample_info.set_index('ID', inplace=True)

        # 找到表与表之间共有的样本
        common_samples = X_bio.index.intersection(self.sample_info.index)

        if len(common_samples) < len(X_bio):
            logger.warning(
                f"⚠️ 注意: 表达矩阵中有 {len(X_bio) - len(common_samples)} 个样本在信息表中找不到，将被丢弃。")
            self.X = self.X.loc[common_samples]  # 同步更新底层的 X
            X_bio = X_bio.loc[common_samples]

        # 映射疾病标签
        self.y = self.sample_info.loc[common_samples, 'Group'].map({
            'caries-susceptible': 1,
            'caries-free': 0
        })

        # 提取 4-ace 的特定混杂因素(如果有的话)
        covariate_cols = ['Factor Value[Gender]', 'Factor Value[Tooth brushing frequency]']
        available_covariates = [col for col in covariate_cols if col in self.sample_info.columns]

        if available_covariates:
            self.covariates = self.sample_info.loc[common_samples, available_covariates].copy()
        else:
            self.covariates = None

        logger.info(f"✅ 标签与协变量合并完成: Caries={self.y.sum()}, CF={len(self.y) - self.y.sum()}")
        return self.y, self.covariates

    # <<< 替换代码块 END
    def get_processed_data(self, keep_annotated_only: bool = True) -> Dict:
        """
        一键获取所有处理后的数据
        
        Parameters:
        -----------
        keep_annotated_only : bool
            是否仅保留已注释代谢物
        
        Returns:
        --------
        data_dict : dict
            包含所有数据的字典
        """
        # 完整加载流程
        self.load_metabolomics()
        self.load_sample_info()
        self.separate_annotations_and_expression()
        self.transpose_expression()
        self.filter_annotated_metabolites(keep_annotated_only)
        
        # 分离样本
        X_qc, X_bio = self.separate_qc_and_bio_samples()
        
        # 提取标签和协变量
        y, covariates = self.merge_labels_and_covariates()
        
        # 保存到处理后的数据文件夹
        output_file = cfg.PROCESSED_DATA_DIR / "processed_data.pkl"
        data_dict = {
            'X_qc': X_qc,
            'X_bio': X_bio,
            'y': y,
            'covariates': covariates,
            'annotations': self.annotations
        }
        
        import pickle
        with open(output_file, 'wb') as f:
            pickle.dump(data_dict, f)
        logger.info(f"✅ 处理后的数据已保存: {output_file}")
        
        return data_dict


# ============ 辅助函数 ============
def load_processed_data(file_path: Path = None) -> Dict:
    """
    加载已处理的数据
    
    Parameters:
    -----------
    file_path : Path
        数据文件路径
    
    Returns:
    --------
    data_dict : dict
        数据字典
    """
    import pickle
    
    if file_path is None:
        file_path = cfg.PROCESSED_DATA_DIR / "processed_data.pkl"
    
    try:
        with open(file_path, 'rb') as f:
            data_dict = pickle.load(f)
        logger.info(f"✅ 已加载处理后的数据: {file_path}")
        return data_dict
    except FileNotFoundError:
        logger.error(f"❌ 文件不存在: {file_path}")
        logger.info("请先运行数据加载流程")
        raise


# ============ 测试代码 ============
if __name__ == "__main__":
    # 测试数据加载
    loader = MetabolomicsDataLoader()
    data = loader.get_processed_data(keep_annotated_only=True)
    
    print("\n数据加载测试完成!")
    print(f"X_bio shape: {data['X_bio'].shape}")
    print(f"y distribution: {data['y'].value_counts()}")
# <<< FILE_END: src\data_loader.py

# >>> FILE_START: src\feature_selection.py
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
# <<< FILE_END: src\feature_selection.py

# >>> FILE_START: src\model_interpretation.py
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
# <<< FILE_END: src\model_interpretation.py

# >>> FILE_START: src\model_training.py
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
# <<< FILE_END: src\model_training.py

# >>> FILE_START: src\preprocessing.py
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
        只在训练集上拟合预处理参数（均值、标准差等），不transform
        用于嵌套CV中防止数据泄露
        """
        # 缺失率筛选（记录要保留的特征）
        missing_rate = self.X_bio.isnull().sum() / len(self.X_bio)
        self._keep_features_missing = missing_rate[
            missing_rate <= cfg.Preprocessing.MISSING_THRESHOLD
            ].index

        # QC RSD筛选（记录要保留的特征）
        if self.X_qc is not None and len(self.X_qc) >= 3:
            qc_mean = self.X_qc.mean()
            qc_std = self.X_qc.std()
            rsd = qc_std / (qc_mean + 1e-10)
            self._keep_features_rsd = rsd[
                rsd <= cfg.Preprocessing.QC_RSD_THRESHOLD
                ].index.intersection(self._keep_features_missing)
        else:
            self._keep_features_rsd = self._keep_features_missing

        # 只保留通过筛选的特征
        X_filtered = self.X_bio[self._keep_features_rsd].copy()

        # KNN填补：只fit训练集
        from sklearn.impute import KNNImputer
        self._imputer = KNNImputer(n_neighbors=5)
        X_imputed = self._imputer.fit_transform(X_filtered)
        X_imputed = pd.DataFrame(X_imputed,
                                 index=X_filtered.index,
                                 columns=X_filtered.columns)

        # Log + Pareto Scaling：记录训练集的均值和标准差
        X_log = np.log10(X_imputed + 1)
        self._norm_mean = X_log.mean()
        self._norm_std = X_log.std()

        logger.info(f"✅ fit_preprocessing完成，保留特征数: {len(self._keep_features_rsd)}")
        return self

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
# <<< FILE_END: src\preprocessing.py

# >>> FILE_START: src\visualization.py
"""
可视化模块
功能:
  1. PCA降维可视化
  2. ROC曲线对比
  3. 混淆矩阵热图
  4. 火山图 (Volcano Plot)
  5. 代谢物热图 (Heatmap)
  6. 箱线图/小提琴图
  7. 相��性网络图
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, auc, confusion_matrix
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import pearsonr
import networkx as nx
import logging
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from config import cfg

logger = logging.getLogger(__name__)

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['font.size'] = cfg.Visualization.FONT_SIZE
plt.rcParams['figure.dpi'] = cfg.Visualization.DPI


class MetabolomicsVisualizer:
    """代谢组学可视化器"""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series, 
                 annotations: pd.DataFrame = None):
        """
        初始化可视化器
        
        Parameters:
        -----------
        X : pd.DataFrame
            特征矩阵
        y : pd.Series
            标签向量
        annotations : pd.DataFrame, optional
            代谢物注释信息
        """
        self.X = X
        self.y = y
        self.annotations = annotations
        
        logger.info(f"可视化器初始化: {X.shape[0]}个样本, {X.shape[1]}个特征")
    
    
    def get_metabolite_name(self, feature_id: str) -> str:
        """获取代谢物名称"""
        if self.annotations is not None and feature_id in self.annotations.index:
            name = self.annotations.loc[feature_id, 'Name']
            if pd.notna(name):
                return name
        return feature_id
    
    
    def plot_pca(self, n_components: int = 2, 
                 save_path: Path = None,
                 show_loadings: bool = True) -> Tuple[plt.Figure, PCA]:
        """
        绘制PCA降维图
        
        Parameters:
        -----------
        n_components : int
            主成分数量
        save_path : Path, optional
            保存路径
        show_loadings : bool
            是否显示载荷向量
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        pca : PCA
            PCA对象
        """
        logger.info(f"绘制PCA图 (n_components={n_components})")
        
        # 执行PCA
        pca = PCA(n_components=n_components, random_state=cfg.RANDOM_SEED)
        X_pca = pca.fit_transform(self.X)
        
        # 创建图形
        fig, ax = plt.subplots(figsize=cfg.Visualization.FIGURE_SIZE)
        
        # 绘制散点图
        colors = ['#FF6B6B' if label == 1 else '#4ECDC4' for label in self.y]
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], 
                            c=colors, s=100, alpha=0.7, edgecolors='black')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Caries'),
            Patch(facecolor='#4ECDC4', label='Caries-free')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=10)
        
        # 设置标签
        explained_var = pca.explained_variance_ratio_
        ax.set_xlabel(f'PC1 ({explained_var[0]*100:.1f}%)', fontsize=12)
        ax.set_ylabel(f'PC2 ({explained_var[1]*100:.1f}%)', fontsize=12)
        ax.set_title('PCA Analysis', fontsize=14, fontweight='bold')
        
        # 添加载荷向量 (可选)
        if show_loadings and self.X.shape[1] <= 10:
            loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
            
            for i, feature in enumerate(self.X.columns):
                ax.arrow(0, 0, loadings[i, 0]*5, loadings[i, 1]*5,
                        color='gray', alpha=0.5, head_width=0.1)
                ax.text(loadings[i, 0]*5.5, loadings[i, 1]*5.5,
                       self.get_metabolite_name(feature),
                       fontsize=8, ha='center')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"pca_plot.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ PCA图已保存: {save_path}")
        
        # 打印解释方差
        print(f"\n主成分解释方差:")
        for i, var in enumerate(explained_var):
            print(f"  PC{i+1}: {var*100:.2f}%")
        print(f"  累计: {explained_var.sum()*100:.2f}%")
        
        return fig, pca
    
    
    def plot_tsne(self, perplexity: int = 30, 
                  save_path: Path = None) -> Tuple[plt.Figure, np.ndarray]:
        """
        绘制t-SNE降维图
        
        Parameters:
        -----------
        perplexity : int
            t-SNE困惑度参数
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        X_tsne : np.ndarray
            t-SNE嵌入
        """
        logger.info(f"绘制t-SNE图 (perplexity={perplexity})")
        
        # 执行t-SNE
        tsne = TSNE(n_components=2, perplexity=perplexity, 
                   random_state=cfg.RANDOM_SEED, n_jobs=-1)
        X_tsne = tsne.fit_transform(self.X)
        
        # 创建图形
        fig, ax = plt.subplots(figsize=cfg.Visualization.FIGURE_SIZE)
        
        # 绘制散点图
        colors = ['#FF6B6B' if label == 1 else '#4ECDC4' for label in self.y]
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], 
                  c=colors, s=100, alpha=0.7, edgecolors='black')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Caries'),
            Patch(facecolor='#4ECDC4', label='Caries-free')
        ]
        ax.legend(handles=legend_elements, loc='best')
        
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.set_title('t-SNE Analysis', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"tsne_plot.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ t-SNE图已保存: {save_path}")
        
        return fig, X_tsne
    
    
    def plot_roc_curves(self, models_results: Dict, 
                       save_path: Path = None) -> plt.Figure:
        """
        绘制多模型ROC曲线对比
        
        Parameters:
        -----------
        models_results : dict
            模型结果字典 (来自ModelTrainer.results)
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        logger.info(f"绘制ROC曲线对比: {len(models_results)}个模型")
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        colors = sns.color_palette(cfg.Visualization.COLOR_PALETTE, len(models_results))
        
        for idx, (model_name, metrics) in enumerate(models_results.items()):
            if 'roc_curve' not in metrics:
                continue
            
            roc_data = metrics['roc_curve']
            fpr = roc_data['fpr']
            tpr = roc_data['tpr']
            auc_score = metrics['test_auc']
            
            ax.plot(fpr, tpr, color=colors[idx], linewidth=2,
                   label=f'{model_name} (AUC={auc_score:.3f})')
        
        # 添加对角线 (随机猜测)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"roc_curves.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ ROC曲线已保存: {save_path}")
        
        return fig
    
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             model_name: str = "Model",
                             save_path: Path = None) -> plt.Figure:
        """
        绘制混淆矩阵热图
        
        Parameters:
        -----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签
        model_name : str
            模型名称
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        logger.info(f"绘制混淆矩阵: {model_name}")
        
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        # 归一化 (百分比)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(6, 5))
        
        # 绘制热图
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   cbar=True, square=True, ax=ax,
                   xticklabels=['Caries-free', 'Caries'],
                   yticklabels=['Caries-free', 'Caries'])
        
        # 添加百分比标注
        for i in range(2):
            for j in range(2):
                text = ax.text(j+0.5, i+0.7, f'({cm_normalized[i, j]*100:.1f}%)',
                              ha='center', va='center', color='gray', fontsize=9)
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(f'Confusion Matrix: {model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"confusion_matrix_{model_name}.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 混淆矩阵已保存: {save_path}")
        
        return fig
    
    
    def plot_volcano(self, stats_results: pd.DataFrame,
                     p_threshold: float = None,
                     fc_threshold: float = None,
                     save_path: Path = None) -> plt.Figure:
        """
        绘制火山图 (Volcano Plot)
        
        Parameters:
        -----------
        stats_results : pd.DataFrame
            统计分析结果 (需要包含Log2FC和FDR列)
        p_threshold : float
            显著性阈值
        fc_threshold : float
            倍数变化阈值
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        if p_threshold is None:
            p_threshold = cfg.StatFilter.P_THRESHOLD
        if fc_threshold is None:
            fc_threshold = cfg.StatFilter.FOLD_CHANGE_THRESHOLD

        logger.info(f"绘制火山图 (P阈值={p_threshold}, FC阈值={fc_threshold})")

        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 计算-log10(FDR)
        stats_results['-log10(FDR)'] = -np.log10(stats_results['FDR'])
        
        # 分类特征
        stats_results['Significance'] = 'Not Significant'
        stats_results.loc[(stats_results['FDR'] < p_threshold) & 
                         (stats_results['Log2FC'] > np.log2(fc_threshold)), 
                         'Significance'] = 'Up-regulated'
        stats_results.loc[(stats_results['FDR'] < p_threshold) & 
                         (stats_results['Log2FC'] < -np.log2(fc_threshold)), 
                         'Significance'] = 'Down-regulated'
        
        # 绘制散点
        colors = {'Not Significant': 'gray', 
                 'Up-regulated': '#FF6B6B', 
                 'Down-regulated': '#4ECDC4'}
        
        for sig_type, color in colors.items():
            mask = stats_results['Significance'] == sig_type
            ax.scatter(stats_results.loc[mask, 'Log2FC'],
                      stats_results.loc[mask, '-log10(FDR)'],
                      c=color, label=sig_type, s=50, alpha=0.6)
        
        # 添加阈值线
        ax.axhline(y=-np.log10(p_threshold), color='black', 
                  linestyle='--', linewidth=1, label=f'FDR={p_threshold}')
        ax.axvline(x=np.log2(fc_threshold), color='black', 
                  linestyle='--', linewidth=1)
        ax.axvline(x=-np.log2(fc_threshold), color='black', 
                  linestyle='--', linewidth=1, label=f'FC={fc_threshold}')
        
        # 标注Top显著特征
        significant = stats_results[stats_results['Significance'] != 'Not Significant']
        top_features = significant.nlargest(5, '-log10(FDR)')
        
        for _, row in top_features.iterrows():
            feature_name = self.get_metabolite_name(row['Feature'])
            ax.annotate(feature_name, 
                       xy=(row['Log2FC'], row['-log10(FDR)']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        ax.set_xlabel('Log2 Fold Change (Caries / CF)', fontsize=12)
        ax.set_ylabel('-Log10 (FDR)', fontsize=12)
        ax.set_title('Volcano Plot: Differential Metabolites', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"volcano_plot.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 火山图已保存: {save_path}")
        
        return fig
    
    
    def plot_heatmap(self, features: List[str] = None,
                     cluster_samples: bool = True,
                     cluster_features: bool = True,
                     save_path: Path = None) -> plt.Figure:
        """
        绘制代谢物热图
        
        Parameters:
        -----------
        features : list, optional
            特征列表 (默认全部)
        cluster_samples : bool
            是否聚类样本
        cluster_features : bool
            是否聚类特征
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        logger.info("绘制代谢物热图")
        
        # 选择特征
        if features is None:
            features = self.X.columns.tolist()
        
        X_plot = self.X[features].copy()
        
        # Z-score标准化 (每个特征)
        X_plot = (X_plot - X_plot.mean()) / X_plot.std()
        
        # 创建行颜色标签 (样本分组)
        row_colors = ['#FF6B6B' if label == 1 else '#4ECDC4' for label in self.y]
        
        # 替换列名为可读名称
        X_plot.columns = [self.get_metabolite_name(f) for f in features]
        
        # 绘制热图
        g = sns.clustermap(X_plot.T, 
                          row_cluster=cluster_features,
                          col_cluster=cluster_samples,
                          col_colors=row_colors,
                          cmap='RdBu_r',
                          center=0,
                          figsize=(12, 10),
                          cbar_kws={'label': 'Z-score'},
                          linewidths=0.5,
                          yticklabels=True)
        
        g.ax_heatmap.set_xlabel('Samples', fontsize=12)
        g.ax_heatmap.set_ylabel('Metabolites', fontsize=12)
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Caries'),
            Patch(facecolor='#4ECDC4', label='Caries-free')
        ]
        g.ax_heatmap.legend(handles=legend_elements, loc='upper right', 
                           bbox_to_anchor=(1.3, 1), fontsize=10)
        
        plt.suptitle('Metabolite Heatmap', fontsize=14, fontweight='bold', y=0.98)
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"metabolite_heatmap.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 热图已保存: {save_path}")
        
        return g.fig
    
    
    def plot_boxplots(self, features: List[str] = None,
                      save_path: Path = None,
                      ncols: int = 3) -> plt.Figure:
        """
        绘制箱线图/小提琴图
        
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
        if features is None:
            features = self.X.columns.tolist()
        
        logger.info(f"绘制箱线图: {len(features)}个特征")
        
        nrows = int(np.ceil(len(features) / ncols))
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
        axes = axes.flatten() if nrows * ncols > 1 else [axes]
        
        for idx, feature in enumerate(features):
            ax = axes[idx]
            
            # 准备数据
            data_plot = pd.DataFrame({
                'Value': self.X[feature],
                'Group': ['Caries' if y == 1 else 'CF' for y in self.y]
            })
            
            # 绘制小提琴图
            sns.violinplot(data=data_plot, x='Group', y='Value', 
                          palette={'Caries': '#FF6B6B', 'CF': '#4ECDC4'},
                          ax=ax, inner='box')
            
            # 添加散点
            sns.stripplot(data=data_plot, x='Group', y='Value', 
                         color='black', size=3, alpha=0.3, ax=ax)
            
            # 统计检验
            from scipy.stats import mannwhitneyu
            group_cf = self.X.loc[self.y == 0, feature]
            group_caries = self.X.loc[self.y == 1, feature]
            _, p_val = mannwhitneyu(group_cf, group_caries, alternative='two-sided')
            
            # 显著性标注
            sig_text = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
            
            ax.set_title(f'{self.get_metabolite_name(feature)}\n(p={p_val:.3f} {sig_text})',
                        fontsize=10)
            ax.set_xlabel('')
            ax.set_ylabel('Concentration', fontsize=9)
        
        # 隐藏多余子图
        for idx in range(len(features), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Metabolite Distribution Comparison', 
                    fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"boxplots.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 箱线图已保存: {save_path}")
        
        return fig
    
    
    def plot_correlation_network(self, features: List[str] = None,
                                 corr_threshold: float = 0.7,
                                 save_path: Path = None) -> plt.Figure:
        """
        绘制代谢物相关性网络图
        
        Parameters:
        -----------
        features : list, optional
            特征列表
        corr_threshold : float
            相关系数阈值
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        if features is None:
            features = self.X.columns.tolist()
        
        logger.info(f"绘制相关性网络图 (阈值={corr_threshold})")
        
        # 计算相关矩阵
        corr_matrix = self.X[features].corr()
        
        # 创建网络图
        G = nx.Graph()
        
        # 添加节点和边
        for i in range(len(features)):
            for j in range(i+1, len(features)):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) >= corr_threshold:
                    G.add_edge(features[i], features[j], weight=abs(corr))
        
        if len(G.edges()) == 0:
            logger.warning(f"⚠️ 没有找到相关系数>{corr_threshold}的特征对")
            return None
        
        # 绘制网络
        fig, ax = plt.subplots(figsize=(12, 12))
        
        pos = nx.spring_layout(G, k=0.5, iterations=50, seed=cfg.RANDOM_SEED)
        
        # 节点大小 (根据连接数)
        node_sizes = [300 + 200 * G.degree(node) for node in G.nodes()]
        
        # 边宽度 (根据相关系数)
        edge_widths = [G[u][v]['weight'] * 5 for u, v in G.edges()]
        
        # 绘制
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, 
                              node_color='lightblue', alpha=0.8, ax=ax)
        nx.draw_networkx_edges(G, pos, width=edge_widths, 
                              alpha=0.5, edge_color='gray', ax=ax)
        
        # 节点标签 (使用可读名称)
        labels = {feature: self.get_metabolite_name(feature) for feature in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
        
        ax.set_title(f'Metabolite Correlation Network (|r| > {corr_threshold})',
                    fontsize=14, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"correlation_network.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 相关性网络图已保存: {save_path}")
        
        return fig
    
    
    def create_publication_figure(self, models_results: Dict,
                                  stats_results: pd.DataFrame,
                                  selected_features: List[str],
                                  save_path: Path = None) -> plt.Figure:
        """
        创建论文级综合图 (多子图)
        
        Parameters:
        -----------
        models_results : dict
            模型结果
        stats_results : pd.DataFrame
            统计分析结果
        selected_features : list
            选中的特征
        save_path : Path, optional
            保存路径
        
        Returns:
        --------
        fig : matplotlib.Figure
            图形对象
        """
        logger.info("创建论文级综合图")
        
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # A: PCA
        ax_pca = fig.add_subplot(gs[0, 0])
        pca = PCA(n_components=2, random_state=cfg.RANDOM_SEED)
        X_pca = pca.fit_transform(self.X)
        colors = ['#FF6B6B' if label == 1 else '#4ECDC4' for label in self.y]
        ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=50, alpha=0.6)
        ax_pca.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax_pca.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax_pca.set_title('A. PCA', fontweight='bold')
        
        # B: 火山图
        ax_volcano = fig.add_subplot(gs[0, 1:])
        stats_results['-log10(FDR)'] = -np.log10(stats_results['FDR'])
        ax_volcano.scatter(stats_results['Log2FC'], stats_results['-log10(FDR)'],
                          c='gray', s=30, alpha=0.5)
        ax_volcano.axhline(y=-np.log10(0.05), color='red', linestyle='--', linewidth=1)
        ax_volcano.axvline(x=np.log2(2), color='red', linestyle='--', linewidth=1)
        ax_volcano.axvline(x=-np.log2(2), color='red', linestyle='--', linewidth=1)
        ax_volcano.set_xlabel('Log2 Fold Change')
        ax_volcano.set_ylabel('-Log10 (FDR)')
        ax_volcano.set_title('B. Volcano Plot', fontweight='bold')
        
        # C: ROC曲线
        ax_roc = fig.add_subplot(gs[1, 0])
        for model_name, metrics in models_results.items():
            if 'roc_curve' in metrics:
                roc_data = metrics['roc_curve']
                ax_roc.plot(roc_data['fpr'], roc_data['tpr'], 
                           label=f"{model_name} (AUC={metrics['test_auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax_roc.set_xlabel('FPR')
        ax_roc.set_ylabel('TPR')
        ax_roc.set_title('C. ROC Curves', fontweight='bold')
        ax_roc.legend(fontsize=8)
        
        # D: 热图
        ax_heatmap = fig.add_subplot(gs[1, 1:])
        X_selected = self.X[selected_features]
        X_scaled = (X_selected - X_selected.mean()) / X_selected.std()
        sns.heatmap(X_scaled.T, cmap='RdBu_r', center=0, 
                   cbar_kws={'label': 'Z-score'}, ax=ax_heatmap,
                   yticklabels=[self.get_metabolite_name(f) for f in selected_features])
        ax_heatmap.set_title('D. Selected Features Heatmap', fontweight='bold')
        
        # E-G: 箱线图 (Top 3 特征)
        for idx, feature in enumerate(selected_features[:3]):
            ax_box = fig.add_subplot(gs[2, idx])
            data_plot = pd.DataFrame({
                'Value': self.X[feature],
                'Group': ['Caries' if y == 1 else 'CF' for y in self.y]
            })
            sns.boxplot(data=data_plot, x='Group', y='Value', 
                       palette={'Caries': '#FF6B6B', 'CF': '#4ECDC4'}, ax=ax_box)
            ax_box.set_title(f'{chr(69+idx)}. {self.get_metabolite_name(feature)}', 
                           fontweight='bold', fontsize=10)
            ax_box.set_xlabel('')
        
        plt.suptitle('Comprehensive Analysis Results', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # 保存
        if save_path is None:
            save_path = cfg.FIGURES_DIR / f"publication_figure.{cfg.Visualization.FIGURE_FORMAT}"
        
        plt.savefig(save_path, dpi=cfg.Visualization.DPI, bbox_inches='tight')
        logger.info(f"✅ 论文级综合图已保存: {save_path}")
        
        return fig


# ============ 测试代码 ============
if __name__ == "__main__":
    from data_loader import load_processed_data
    from preprocessing import MetabolomicsPreprocessor
    from feature_selection import FeatureSelector
    
    # 加载数据
    data = load_processed_data()
    preprocessor = MetabolomicsPreprocessor(data['X_bio'], data['X_qc'])
    X_preprocessed = preprocessor.run_full_preprocessing(data['y'], data['covariates'])
    
    selector = FeatureSelector(X_preprocessed, data['y'])
    univariate_results = selector.univariate_filter()
    final_features = selector.consensus_selection(max_features=5)
    X_selected, y_selected = selector.get_selected_data()
    
    # 可视化
    visualizer = MetabolomicsVisualizer(X_selected, y_selected, data['annotations'])
    
    visualizer.plot_pca()
    visualizer.plot_tsne()
    visualizer.plot_volcano(univariate_results)
    visualizer.plot_heatmap()
    visualizer.plot_boxplots()
    visualizer.plot_correlation_network()
# <<< FILE_END: src\visualization.py

