"""
最朴素的验证：
直接70/30划分，训练，预测，打印每个测试样本的预测结果 vs 真实标签
不用任何封装，眼见为实
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# ══════════════════════════════════════════════════
# 1. 加载原始数据（和loader逻辑完全一致）
# ══════════════════════════════════════════════════
raw_met = pd.read_csv(
    r"D:\办公文件夹\AA办公文件夹\S 生信分析\口腔龋齿预测\完整代码 - 4-ace数据\data\raw\data.tsv",
    sep='\t'
)
raw_si = pd.read_csv(
    r"D:\办公文件夹\AA办公文件夹\S 生信分析\口腔龋齿预测\完整代码 - 4-ace数据\data\raw\s_MTBLS4569.tsv",
    sep='\t'
)

# 提取表达矩阵
start_idx = raw_met.columns.get_loc('smallmolecule_abundance_std_error_sub') + 1
expr = raw_met.iloc[:, start_idx:].copy()
expr.index = raw_met['metabolite_identification']
X_all = expr.T  # 200行 × 822列
X_all.index.name = 'Sample_ID'

# 对齐标签
si = raw_si.set_index('Sample Name')
common = X_all.index.intersection(si.index)
X_all = X_all.loc[common]
y_all = si.loc[common, 'Factor Value[Disease]'].map(
    {'caries-susceptible': 1, 'caries-free': 0}
)

print(f"总样本数: {len(y_all)}")
print(f"Caries={y_all.sum()}, CF={(y_all==0).sum()}")
print(f"原始特征数: {X_all.shape[1]}")

# ══════════════════════════════════════════════════
# 2. 最简单的预处理（log变换+中位数填充）
#    故意不做任何特征选择，直接用全部822个特征
# ══════════════════════════════════════════════════
X_processed = np.log10(X_all.fillna(X_all.median()) + 1)

# ══════════════════════════════════════════════════
# 3. 70/30划分（分层，保证两组比例一致）
# ══════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y_all,
    test_size=0.30,
    stratify=y_all,
    random_state=42
)

print(f"\n训练集: {len(y_train)}个样本 "
      f"(Caries={y_train.sum()}, CF={(y_train==0).sum()})")
print(f"测试集: {len(y_test)}个样本 "
      f"(Caries={y_test.sum()}, CF={(y_test==0).sum()})")

# ══════════════════════════════════════════════════
# 4. 直接用全部822个特征训练随机森林
#    不做任何特征选择
# ══════════════════════════════════════════════════
print("\n" + "="*60)
print("【实验A】不做特征选择，直接用822个特征训练")
print("="*60)

rf_full = RandomForestClassifier(
    n_estimators=100, max_depth=5,
    class_weight='balanced', random_state=42
)
rf_full.fit(X_train, y_train)

y_pred_full = rf_full.predict(X_test)
y_prob_full = rf_full.predict_proba(X_test)[:, 1]
auc_full = roc_auc_score(y_test, y_prob_full)

print(f"AUC（822个特征）: {auc_full:.3f}")
print(f"\n混淆矩阵:")
cm = confusion_matrix(y_test, y_pred_full)
print(f"              预测CF  预测Caries")
print(f"真实CF:         {cm[0,0]}        {cm[0,1]}")
print(f"真实Caries:     {cm[1,0]}        {cm[1,1]}")
tn,fp,fn,tp = cm.ravel()
print(f"\n正确预测: {tp+tn}/{len(y_test)} = {(tp+tn)/len(y_test)*100:.1f}%")
print(f"漏诊(Caries预测成CF): {fn}例")
print(f"误诊(CF预测成Caries): {fp}例")

# ══════════════════════════════════════════════════
# 5. 逐样本打印预测结果（测试集60个）
# ══════════════════════════════════���═══════════════
print("\n" + "="*60)
print("【逐样本预测结果】（测试集全部60个样本）")
print("="*60)
print(f"{'样本ID':<12} {'真实标签':<12} {'预测标签':<12} {'预测概率':<10} {'正确?'}")
print("-"*60)

results_df = pd.DataFrame({
    'Sample_ID': y_test.index,
    'True_Label': y_test.values,
    'Pred_Label': y_pred_full,
    'Pred_Prob_Caries': y_prob_full,
    'Correct': (y_pred_full == y_test.values)
})

for _, row in results_df.iterrows():
    true_str = "Caries" if row['True_Label'] == 1 else "CF"
    pred_str = "Caries" if row['Pred_Label'] == 1 else "CF"
    correct_str = "✓" if row['Correct'] else "✗ 错误"
    print(f"{row['Sample_ID']:<12} {true_str:<12} {pred_str:<12} "
          f"{row['Pred_Prob_Caries']:.3f}     {correct_str}")

wrong = results_df[~results_df['Correct']]
print(f"\n预测错误的样本 ({len(wrong)}个):")
if len(wrong) == 0:
    print("  无（100%正确）")
else:
    for _, row in wrong.iterrows():
        true_str = "Caries" if row['True_Label'] == 1 else "CF"
        pred_str = "Caries" if row['Pred_Label'] == 1 else "CF"
        print(f"  {row['Sample_ID']}: 真实={true_str}, 预测={pred_str}, "
              f"概率={row['Pred_Prob_Caries']:.3f}")

# ══════════════════════════════════════════════════
# 6. 关键对照实验：用随机标签训练，看AUC是否崩溃
# ══════════════════════════════════════════════════
print("\n" + "="*60)
print("【关键对照】用随机打乱的标签训练，验证是否过拟合")
print("="*60)

np.random.seed(42)
y_train_random = y_train.copy()
y_train_random.values[:] = np.random.permutation(y_train.values)

rf_random = RandomForestClassifier(
    n_estimators=100, max_depth=5,
    class_weight='balanced', random_state=42
)
rf_random.fit(X_train, y_train_random)
y_prob_random = rf_random.predict_proba(X_test)[:, 1]
auc_random = roc_auc_score(y_test, y_prob_random)
print(f"随机标签训练后的AUC: {auc_random:.3f}")
print(f"（应接近0.5，若远高于0.5则说明存在严重过拟合）")

# ══════════════════════════════════════════════════
# 7. 只用Top5特征重复实验
# ══════════════════════════════════════════════════
print("\n" + "="*60)
print("【实验B】只用Top5生物学合理特征训练")
print("="*60)

top5 = ['4-Acetamidobutyric Acid', 'Pantetheine',
        '1-deoxyvaleric acid', 'Adipic Acid', 'Androstenediol']
existing_top5 = [f for f in top5 if f in X_processed.columns]
print(f"使用特征: {existing_top5}")

X_train_5 = X_train[existing_top5]
X_test_5  = X_test[existing_top5]

rf_5 = RandomForestClassifier(
    n_estimators=100, max_depth=5,
    class_weight='balanced', random_state=42
)
rf_5.fit(X_train_5, y_train)
y_pred_5   = rf_5.predict(X_test_5)
y_prob_5   = rf_5.predict_proba(X_test_5)[:, 1]
auc_5      = roc_auc_score(y_test, y_prob_5)

print(f"AUC（Top5特征）: {auc_5:.3f}")
cm5 = confusion_matrix(y_test, y_pred_5)
tn5,fp5,fn5,tp5 = cm5.ravel()
print(f"正确率: {(tp5+tn5)/len(y_test)*100:.1f}%")
print(f"漏诊: {fn5}例, 误诊: {fp5}例")

print("\n" + "="*60)
print("【汇总】")
print("="*60)
print(f"全部822特征  AUC = {auc_full:.3f}")
print(f"Top5特征     AUC = {auc_5:.3f}")
print(f"随机标签对照 AUC = {auc_random:.3f}")
print()
print("判断标准:")
print("  随机标签AUC接近0.5 → 模型没有硬记忆，AUC高是真实信号")
print("  Top5特征AUC与全特征相近 → 信号集中在少数代谢物上")
print("  Top5特征AUC远低于全特征 → 高AUC依赖大量特征，存在维度过拟合风险")