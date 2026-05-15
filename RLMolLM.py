# ====================== 核心依赖导入 ======================
import os
import sys
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns  # 已添加

warnings.filterwarnings('ignore')

# RDKit化学信息学依赖
from rdkit import Chem
from rdkit.Chem import BRICS, AllChem, Descriptors
from rdkit.Chem import RDConfig

# SAscore合成可行性计算
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

# 你的波长预测模型依赖
import joblib
import torch
import torch.nn as nn

# 【关键】全局绘图风格（和你原代码完全一致）
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300


# ==========================================
# 0. 定义代理神经网络
# ==========================================
class SurrogateNN(nn.Module):
    def __init__(self):
        super(SurrogateNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(2048, 1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 7)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 1. 加载模型与构建片段库
# ==========================================
def load_your_data(csv_path):
    df = pd.read_csv(csv_path)
    all_fragments = set()
    for smi in df['SMILES'].dropna():
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fragments = BRICS.BRICSDecompose(mol)
            all_fragments.update(fragments)
    fragment_vocab = list(all_fragments)
    core_fragments = [
        '[*]N=N[*]', 'O=C1c2ccccc2C(=O)c3c1ccc([*])c3', '[16*]c1ccc2c3cccc4cccc(c5cccc1c52)c43',
        '[*]c1ccccc1', '[*]c1ccc([N+](=O)[O-])cc1', '[*]c1ccc(N)cc1'
    ]
    fragment_vocab.extend(core_fragments)

    core_smarts = {
        'Azo': 'N=N',
        'Anthraquinone': 'O=C1c2ccccc2C(=O)c3ccccc13',
        'Perylene': 'c1ccc2c3cccc4cccc(c5cccc1c52)c43'
    }
    core_mols = {name: Chem.MolFromSmarts(smarts) for name, smarts in core_smarts.items()}

    xgb_model = joblib.load('xgboost_model.pkl')
    scaler = joblib.load('quantile_scaler.pkl')
    selected_features = joblib.load('selected_features.pkl')
    surrogate_scaler = joblib.load('surrogate_target_scaler.pkl')
    surrogate_model = SurrogateNN()
    surrogate_model.load_state_dict(torch.load('surrogate_model_weights.pth'))
    surrogate_model.eval()

    return {
        'fragment_vocab': fragment_vocab,
        'core_mols': core_mols,
        'xgb_model': xgb_model,
        'scaler': scaler,
        'selected_features': selected_features,
        'surrogate_model': surrogate_model,
        'surrogate_scaler': surrogate_scaler,
        'target_wavelength': 450.0
    }


# ==========================================
# 工具函数
# ==========================================
def connect_fragments(mol1, mol2):
    if mol1 is None or mol2 is None: return None
    dummy = Chem.MolFromSmarts('[#0]')
    if not mol1.HasSubstructMatch(dummy) or not mol2.HasSubstructMatch(dummy): return None
    try:
        combo = Chem.CombineMols(mol1, mol2)
        ed_combo = Chem.EditableMol(combo)
        m1_dummy = mol1.GetSubstructMatch(dummy)[0]
        m2_dummy = mol2.GetSubstructMatch(dummy)[0] + mol1.GetNumAtoms()
        m1_atom = mol1.GetAtomWithIdx(m1_dummy).GetNeighbors()[0].GetIdx()
        m2_atom = mol2.GetAtomWithIdx(mol2.GetSubstructMatch(dummy)[0]).GetNeighbors()[0].GetIdx() + mol1.GetNumAtoms()
        ed_combo.AddBond(m1_atom, m2_atom, order=Chem.rdchem.BondType.SINGLE)
        ed_combo.RemoveAtom(max(m1_dummy, m2_dummy))
        ed_combo.RemoveAtom(min(m1_dummy, m2_dummy))
        final_mol = ed_combo.GetMol()
        Chem.SanitizeMol(final_mol)
        return final_mol
    except:
        return None


def clean_dummy_atoms(mol):
    if mol is None: return None
    try:
        rwmol = Chem.RWMol(mol)
        dummies = [at.GetIdx() for at in rwmol.GetAtoms() if at.GetAtomicNum() == 0]
        for idx in sorted(dummies, reverse=True): rwmol.RemoveAtom(idx)
        final_mol = rwmol.GetMol()
        Chem.SanitizeMol(final_mol)
        return final_mol
    except:
        return None


def calculate_sascore(mol):
    if mol is None: return np.nan
    try:
        return sascorer.calculateScore(mol)
    except:
        return np.nan


def is_reasonable_molecule(mol):
    if mol is None: return False
    try:
        if Descriptors.NumRadicalElectrons(mol) > 0: return False
        ri = mol.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) > 14: return False
        sa = calculate_sascore(mol)
        if pd.isna(sa) or sa > 6.5: return False
        return True
    except:
        return False


def calculate_wavelength(mol, data_config):
    if mol is None: return np.nan
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fp_tensor = torch.FloatTensor(np.array(fp)).unsqueeze(0)
    with torch.no_grad():
        preds = data_config['surrogate_model'](fp_tensor).numpy()
    real_preds = data_config['surrogate_scaler'].inverse_transform(preds)
    cols = ['dipole moment', 'Excitation energie', 'ODI_LUMO', 'HOMO', 'Farthest_Distance', 'Mol_Size_Short',
            'Length_Ratio']
    feats = pd.DataFrame(real_preds, columns=cols)[data_config['selected_features']]
    scaled_feats = pd.DataFrame(data_config['scaler'].transform(feats), columns=data_config['selected_features'])
    return data_config['xgb_model'].predict(scaled_feats)[0]


def get_core_type(mol, core_mols):
    for name, core_mol in core_mols.items():
        if mol.HasSubstructMatch(core_mol):
            return name
    return 'None'


# ==========================================
# 2. 指标计算（数据在这里产生！）
# ==========================================
def calculate_metrics(generated_smiles, data_config):
    core_mols = data_config['core_mols']
    target_wv = data_config['target_wavelength']
    metrics = {
        'valid_mols': 0,
        'core_type_count': {'Azo': 0, 'Anthraquinone': 0, 'Perylene': 0, 'None': 0},
        'wavelengths': [],
        # ==============================
        # 【绘图数据在这里产生！】
        # ==============================
        'wavelengths_by_type': {'Azo': [], 'Anthraquinone': [], 'Perylene': []},
        'hit_count_by_type': {'Azo': 0, 'Anthraquinone': 0, 'Perylene': 0}
    }

    for smi in generated_smiles:
        mol = Chem.MolFromSmiles(smi)
        if not is_reasonable_molecule(mol):
            continue
        metrics['valid_mols'] += 1

        core_type = get_core_type(mol, core_mols)
        metrics['core_type_count'][core_type] += 1

        wv = calculate_wavelength(mol, data_config)
        if not np.isnan(wv):
            metrics['wavelengths'].append(wv)
            if core_type in ['Azo', 'Anthraquinone', 'Perylene']:
                # 【关键】按类型收集每个分子的波长数据
                metrics['wavelengths_by_type'][core_type].append(wv)
                if abs(wv - target_wv) <= 20:
                    metrics['hit_count_by_type'][core_type] += 1

    return metrics


# ==========================================
# 3. 箱线图绘制函数（风格完全统一）
# ==========================================
def plot_wavelength_boxplot(metrics, target_wv):
    """
    【数据来源】使用 calculate_metrics 返回的 metrics['wavelengths_by_type']
    """
    # 第一步：把字典数据转成seaborn需要的DataFrame格式
    data_rows = []
    for dye_type, wavelengths in metrics['wavelengths_by_type'].items():
        for wv in wavelengths:
            data_rows.append({
                'Type': dye_type,
                'Predicted_Wavelength_nm': wv
            })
    df = pd.DataFrame(data_rows)

    # 第二步：绘制（和你原代码完全一样的参数）
    fig, ax = plt.subplots(figsize=(6, 4))

    # 和你原代码完全一致：sns.boxplot + palette='Set2'
    sns.boxplot(data=df, x='Type', y='Predicted_Wavelength_nm', palette='Set2', ax=ax)

    # 和你原代码完全一致：#d62728红色虚线
    ax.axhline(y=target_wv, color='#d62728', linestyle='--', linewidth=2, alpha=0.7)

    # 和你原代码完全一致：标题、y轴范围
    ax.set_title('Wavelength Distribution by Dye Type', fontweight='bold', fontsize=12)
    ax.set_ylim(200, 800)

    plt.tight_layout()
    plt.savefig('Fig_RLMolLM_Wavelength_Boxplot.png', bbox_inches='tight')
    plt.close()
    print("✅ 箱线图已保存：Fig_RLMolLM_Wavelength_Boxplot.png")


# ==========================================
# 4. 有效率统计
# ==========================================
def print_efficiency_stats(metrics, target_wavelength=550.0):
    print("\n" + "=" * 60)
    print("=== 分类有效率统计（目标波长 ±20nm）===")
    print("=" * 60)
    core_types = ['Azo', 'Anthraquinone', 'Perylene']
    total_mols, total_hits = 0, 0
    for ct in core_types:
        count = metrics['core_type_count'][ct]
        hits = metrics['hit_count_by_type'][ct]
        efficiency = (hits / count * 100) if count > 0 else 0
        total_mols += count
        total_hits += hits
        print(f"{ct}类：{count}个分子，有效率 {efficiency:.1f}%")
    overall_efficiency = (total_hits / total_mols * 100) if total_mols > 0 else 0
    print("-" * 60)
    print(f"总体有效率：{overall_efficiency:.1f}%")
    print("=" * 60 + "\n")


# ==========================================
# 5. 分子生成
# ==========================================
def generate_rlmollm_mols(data_config, num_mols=1000):
    fragment_vocab = data_config['fragment_vocab']
    target_wv = data_config['target_wavelength']

    def get_reward(mol):
        wv = calculate_wavelength(mol, data_config)
        return -abs(wv - target_wv) if not np.isnan(wv) else -100.0

    generated_smiles = []
    start_scaffold = Chem.MolFromSmiles("c1ccccc1[*]")
    fragment_value = {frag: 0.0 for frag in fragment_vocab}

    while len(generated_smiles) < num_mols:
        current_mol = start_scaffold
        trajectory_frags = []
        for _ in range(3):
            frag_smi = np.random.choice(fragment_vocab) if np.random.random() < 0.3 else max(fragment_vocab,
                                                                                             key=lambda x:
                                                                                             fragment_value[x])
            trajectory_frags.append(frag_smi)
            current_mol = connect_fragments(current_mol, Chem.MolFromSmiles(frag_smi))
            if current_mol is None: break
        clean_mol = clean_dummy_atoms(current_mol)
        if clean_mol and is_reasonable_molecule(clean_mol):
            reward = get_reward(clean_mol)
            for frag in trajectory_frags:
                fragment_value[frag] = fragment_value[frag] * 0.9 + reward * 0.1
            smi = Chem.MolToSmiles(clean_mol)
            if smi not in generated_smiles:
                generated_smiles.append(smi)
    return generated_smiles


# ==========================================
# 主函数
# ==========================================
if __name__ == '__main__':
    print("=== 加载数据 ===")
    data_config = load_your_data('modified_data.csv')

    print("\n=== 生成分子 ===")
    rlmollm_smiles = generate_rlmollm_mols(data_config, num_mols=2135)

    print("\n=== 计算指标（产生绘图数据）===")
    metrics = calculate_metrics(rlmollm_smiles, data_config)

    print("\n=== 绘制箱线图 ===")
    plot_wavelength_boxplot(metrics, data_config['target_wavelength'])

    print_efficiency_stats(metrics)
    print("\n🎉 全部完成！")