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