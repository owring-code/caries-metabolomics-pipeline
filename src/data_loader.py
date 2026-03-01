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

    def merge_labels_and_covariates(self):
        """合并标签和混杂因素（修复版：包含所有显著混杂变量）"""
        if self.sample_info is None:
            self.load_sample_info()

        _, X_bio = self.separate_qc_and_bio_samples()
        self.sample_info.set_index('ID', inplace=True)
        common_samples = X_bio.index.intersection(self.sample_info.index)

        if len(common_samples) < len(X_bio):
            logger.warning(
                f"⚠️ {len(X_bio) - len(common_samples)} 个样本在信息表中找不到，将被丢弃。")
            self.X = self.X.loc[common_samples]
            X_bio = X_bio.loc[common_samples]

        self.y = self.sample_info.loc[common_samples, 'Group'].map({
            'caries-susceptible': 1,
            'caries-free': 0
        })

        # ── 提取协变量（包含所有潜在混杂变量）──────────────────
        # 注意：这里用原始列名（rename之前的）
        covariate_cols = [
            'Factor Value[Gender]',  # 显著混杂 p<0.0001
            'Factor Value[Fluoride toothpaste]',  # 显著混杂 p=0.028
            'Factor Value[Tooth brushing frequency]',
            'Factor Value[Sugar consumption]',
        ]
        available_covariates = [
            col for col in covariate_cols
            if col in self.sample_info.columns
        ]

        if available_covariates:
            self.covariates = self.sample_info.loc[
                common_samples, available_covariates
            ].copy()
            logger.info(f"   提取协变量: {available_covariates}")
        else:
            self.covariates = None

        logger.info(
            f"✅ 标签与协变量合并完成: "
            f"Caries={self.y.sum()}, CF={len(self.y) - self.y.sum()}"
        )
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