import os
import sys
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import joblib
from stable_baselines3 import PPO
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D
from stable_baselines3.common.callbacks import BaseCallback
from scipy.ndimage import gaussian_filter1d
from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors
from rdkit.Chem import Draw
from rdkit.Chem import RDConfig

from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')


sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

class SurrogateNN(nn.Module):
    def __init__(self):
        super(SurrogateNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 7)
        )

    def forward(self, x):
        return self.network(x)



print("正在加载模型和预处理对象...")
try:
    xgb_model = joblib.load('xgboost_model.pkl')
    scaler = joblib.load('quantile_scaler.pkl')
    selected_features = joblib.load('selected_features.pkl')
    surrogate_scaler = joblib.load('surrogate_target_scaler.pkl')

    surrogate_model = SurrogateNN()
    surrogate_model.load_state_dict(torch.load('surrogate_model_weights.pth'))
    surrogate_model.eval()
except Exception as e:
    print(f"模型加载警告 (如果只是测试环境可忽略): {e}")


def build_fragment_library(csv_path):
    print("正在从数据集提取 BRICS 片段库...")
    try:
        df = pd.read_csv(csv_path)
        all_fragments = set()
        if 'SMILES' in df.columns:
            for smi in df['SMILES'].dropna():
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    fragments = BRICS.BRICSDecompose(mol)
                    all_fragments.update(fragments)
        print(f"原始库大小: {len(all_fragments)}")
        return list(all_fragments)
    except:
        return []


fragment_vocab = build_fragment_library('modified_data.csv')
core_fragments = [
    '[*]N=N[*]', 'O=C1c2ccccc2C(=O)c3c1ccc([*])c3', '[16*]c1ccc2c3cccc4cccc(c5cccc1c52)c43',
    '[*]c1ccccc1', '[*]c1ccc([N+](=O)[O-])cc1', '[*]c1ccc(N)cc1'
]
fragment_vocab.extend(core_fragments)
print(f"已注入核心片段，当前库大小: {len(fragment_vocab)}")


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
    if mol is None:
        return np.nan
    try:
        return sascorer.calculateScore(mol)
    except Exception as e:
        return np.nan


def is_reasonable_molecule(mol):
    if mol is None:
        return False
    try:
        if Descriptors.NumRadicalElectrons(mol) > 0:
            return False

        ri = mol.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) > 14:
                return False

        sa = calculate_sascore(mol)
        if pd.isna(sa) or sa > 6.5:
            return False

        return True
    except:
        return False

class RewardLoggerCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_steps = []
        self.current_episode_reward = 0.0

    def _on_step(self) -> bool:
        self.current_episode_reward += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_steps.append(self.num_timesteps)
            self.current_episode_reward = 0.0
        return True

class DyeMoleculeEnv(gym.Env):
    def __init__(self, target_wavelength=450.0, save_path="candidate_dyes_lite_450nm.csv"):
        super(DyeMoleculeEnv, self).__init__()
        self.target_wavelength = target_wavelength
        self.start_scaffold_smiles = "c1ccccc1[*]"
        self.start_scaffold = Chem.MolFromSmiles(self.start_scaffold_smiles)
        self.current_mol = self.start_scaffold
        self.action_space = spaces.Discrete(len(fragment_vocab))
        self.observation_space = spaces.Box(low=0, high=1, shape=(1024,), dtype=np.float32)
        self.max_steps = 3
        self.current_step = 0
        self.save_path = save_path
        self.saved_smiles = set()

        self.current_trajectory = []
        self.best_reward = -float('inf')
        self.best_trajectory = []

        if not os.path.exists(self.save_path):
            with open(self.save_path, "w", encoding="utf-8") as f:
                f.write("SMILES,Predicted_Wavelength_nm,Molecular_Weight,Type,Reward_Score,SAscore\n")
        else:
            try:
                self.saved_smiles = set(pd.read_csv(self.save_path)['SMILES'].tolist())
            except:
                pass

    def get_observation(self, mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        return np.array(fp, dtype=np.float32)

    def calculate_descriptors(self, mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fp_tensor = torch.FloatTensor(np.array(fp)).unsqueeze(0)
        with torch.no_grad():
            preds = surrogate_model(fp_tensor).numpy()
        real_preds = surrogate_scaler.inverse_transform(preds)
        cols = ['dipole moment', 'Excitation energie', 'ODI_LUMO', 'HOMO', 'Farthest_Distance', 'Mol_Size_Short',
                'Length_Ratio']
        return pd.DataFrame(real_preds, columns=cols)

    def step(self, action):
        self.current_step += 1
        frag = Chem.MolFromSmiles(fragment_vocab[action])
        new_mol = connect_fragments(self.current_mol, frag)

        if new_mol is None:
            return self.get_observation(self.current_mol), -1.0, True, False, {}

        self.current_mol = new_mol
        self.current_trajectory.append(Chem.MolToSmiles(self.current_mol))

        if self.current_step >= self.max_steps:
            done = True
            clean_mol = clean_dummy_atoms(self.current_mol)
            if clean_mol is None:
                return self.get_observation(self.current_mol), -1.0, True, False, {}

            self.current_mol = clean_mol

            if not is_reasonable_molecule(self.current_mol):
                return self.get_observation(self.current_mol), -2.0, True, False, {}
            # ============================================

            has_azo = self.current_mol.HasSubstructMatch(Chem.MolFromSmarts('N=N'))
            has_anthra = self.current_mol.HasSubstructMatch(Chem.MolFromSmarts('O=C1c2ccccc2C(=O)c3ccccc13'))
            has_perylene = self.current_mol.HasSubstructMatch(Chem.MolFromSmarts('c1ccc2c3cccc4cccc(c5cccc1c52)c43'))

            mol_type = "None"
            if has_azo:
                mol_type = "Azo"
            elif has_anthra:
                mol_type = "Anthraquinone"
            elif has_perylene:
                mol_type = "Perylene"

            if mol_type == "None":
                reward = -2.0
            else:
                try:
                    feats = self.calculate_descriptors(self.current_mol)
                    feats = feats[selected_features]
                    scaled_feats = pd.DataFrame(scaler.transform(feats), columns=selected_features)
                    pred_abs = xgb_model.predict(scaled_feats)[0]

                    sigma = 20.0
                    base_reward = np.exp(-((pred_abs - self.target_wavelength) ** 2) / (2 * sigma ** 2))
                    mw = Descriptors.MolWt(self.current_mol)
                    mw_penalty = (mw - 550) / 200.0 if mw > 550 else 0
                    reward = base_reward - mw_penalty + 0.5

                    if reward > self.best_reward:
                        self.best_reward = reward
                        self.best_trajectory = self.current_trajectory.copy()
                        self.best_trajectory.append(Chem.MolToSmiles(self.current_mol))

                    if reward > 0.8:
                        final_smi = Chem.MolToSmiles(self.current_mol)
                        if final_smi not in self.saved_smiles:
                            self.saved_smiles.add(final_smi)
                            sa_score = calculate_sascore(self.current_mol)
                            with open(self.save_path, "a", encoding="utf-8") as f:
                                f.write(f"{final_smi},{pred_abs:.2f},{mw:.1f},{mol_type},{reward:.4f},{sa_score:.2f}\n")
                except:
                    reward = -1.0
            return self.get_observation(self.current_mol), float(reward), done, False, {}
        else:
            return self.get_observation(self.current_mol), -0.01, False, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_mol = self.start_scaffold
        self.current_step = 0
        self.current_trajectory = [self.start_scaffold_smiles]
        return self.get_observation(self.current_mol), {}

def plot_chemical_space(csv_path):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    if len(df) < 1: return
    print("正在生成 t-SNE 化学空间图...")
    fps, valid_types = [], []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(row['SMILES'])
        if mol:
            fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)))
            valid_types.append(row['Type'])
    if len(fps) > 5:
        X = np.array(fps)
        tsne = TSNE(n_components=2, perplexity=min(30, len(X) - 1), random_state=42)
        X_emb = tsne.fit_transform(X)
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=X_emb[:, 0], y=X_emb[:, 1], hue=valid_types, palette='Set1', s=80, edgecolor='black')
        plt.title('Generated Dye Chemical Space', fontweight='bold')
        plt.savefig('Fig_tSNE.png', bbox_inches='tight')
        plt.close()


def plot_reward_landscape(csv_path, target_wv):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    if len(df) < 5: return
    print("正在生成 3D 奖励景观图...")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(df['Predicted_Wavelength_nm'], df['Molecular_Weight'], df['Reward_Score'],
                    c=df['Reward_Score'], cmap='viridis', s=40, edgecolor='k', alpha=0.8)
    ax.axvline(x=target_wv, color='r', linestyle='--', alpha=0.5, label=f'Target $\lambda_{{max}}$ ({target_wv} nm)')
    ax.set_title('Multi-Constraint Optimization Landscape', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted $\lambda_{max}$ (nm)', fontsize=11)
    ax.set_ylabel('Molecular Weight', fontsize=11)
    ax.set_zlabel('PPO Reward Score', fontsize=11)
    plt.colorbar(sc, shrink=0.5, aspect=10, label='Reward')
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig('Fig_3D_Landscape.png', bbox_inches='tight')
    plt.close()


def plot_best_trajectory(trajectory_smiles):
    if not trajectory_smiles: return
    print("正在绘制最佳分子演化轨迹...")
    mols = [Chem.MolFromSmiles(smi) for smi in trajectory_smiles if smi]
    try:
        img = Draw.MolsToGridImage(mols, molsPerRow=len(mols), subImgSize=(300, 300),
                                   legends=[f"Step {i}" for i in range(len(mols))])
        img.save('Fig_Trajectory.png')
    except:
        pass


def plot_training_reward_curve(reward_logger, smooth_sigma=3):
    if len(reward_logger.episode_rewards) < 2: return
    print("正在生成 PPO 训练奖励曲线...")
    steps = np.array(reward_logger.episode_steps)
    rewards = np.array(reward_logger.episode_rewards)
    smoothed_rewards = gaussian_filter1d(rewards, sigma=smooth_sigma)
    plt.figure(figsize=(8, 4))
    plt.scatter(steps, rewards, color='lightgray', s=15, alpha=0.6, label='Raw Episode Reward')
    plt.plot(steps, smoothed_rewards, color='#1f77b4', linewidth=2, label='Smoothed Reward')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    plt.title('PPO Training Reward Curve', fontweight='bold', fontsize=12)
    plt.xlabel('Total Timesteps', fontsize=10)
    plt.ylabel('Episode Total Reward', fontsize=10)
    plt.legend(frameon=True, loc='lower right')
    plt.grid(alpha=0.2, linestyle=':')
    plt.tight_layout()
    plt.savefig('Fig_Training_Reward_Curve.png', bbox_inches='tight')
    plt.close()


def plot_wavelength_distribution(csv_path, target_wv):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    if len(df) < 5: return
    print("正在生成吸收波长分布图...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df, x='Predicted_Wavelength_nm', bins=20, kde=True, color='#2ca02c', ax=ax1)
    ax1.axvline(x=target_wv, color='#d62728', linestyle='--', linewidth=3, label=f'Target {target_wv} nm')
    ax1.set_title('Absorption Wavelength Distribution', fontweight='bold', fontsize=12)
    sns.boxplot(data=df, x='Type', y='Predicted_Wavelength_nm', palette='Set2', ax=ax2)
    ax2.axhline(y=target_wv, color='#d62728', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_title('Wavelength Distribution by Dye Type', fontweight='bold', fontsize=12)

    ax2.set_ylim(350, 550)

    plt.tight_layout()
    plt.savefig('Fig_Wavelength_Distribution.png', bbox_inches='tight')
    plt.close()


def plot_dye_type_pie_chart(csv_path):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    if len(df) < 1: return
    print("正在生成染料类型占比饼图...")
    type_counts = df['Type'].value_counts()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    plt.figure(figsize=(6, 6))
    plt.pie(type_counts.values, labels=type_counts.index, colors=colors, autopct='%1.1f%%',
            wedgeprops=dict(width=0.3, edgecolor='black', linewidth=1), startangle=90)
    plt.title('Proportion of Generated Dye Types', fontweight='bold', fontsize=12, pad=20)
    plt.savefig('Fig_Dye_Type_Pie_Chart.png', bbox_inches='tight')
    plt.close()


def plot_mw_sa_barchart(csv_path, top_n=10):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['SAscore'])

    if 'SAscore' not in df.columns or len(df) < 1: return

    print(f"正在生成 Top {min(top_n, len(df))} 候选分子的 MW 与 SAscore 双轴柱形图...")
    top_df = df.sort_values(by='Reward_Score', ascending=False).head(top_n).reset_index(drop=True)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = np.arange(len(top_df))
    width = 0.35

    color1 = '#1f77b4'
    ax1.bar(x - width / 2, top_df['Molecular_Weight'], width, label='Molecular Weight (MW)', color=color1,
            edgecolor='black')
    ax1.set_ylabel('Molecular Weight (Da)', fontsize=12, color=color1, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color1)

    x_labels = [f"Mol-{i + 1}\n({row['Type'][:3]})" for i, row in top_df.iterrows()]
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=10)
    ax1.set_xlabel('Top Generated Molecules (Ranked by Reward)', fontsize=12, fontweight='bold')

    ax2 = ax1.twinx()
    color2 = '#ff7f0e'
    ax2.bar(x + width / 2, top_df['SAscore'], width, label='Synthetic Accessibility (SAscore)', color=color2,
            edgecolor='black')
    ax2.set_ylabel('Synthetic Accessibility (SAscore)', fontsize=12, color=color2, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(1, 10)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', framealpha=0.9)

    plt.title(f'MW and SAscore of Top {len(top_df)} Recommended Dyes', fontweight='bold', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig('Fig_MW_SAscore_Barchart.png', bbox_inches='tight')
    plt.close()

def print_top_n_synthesizable(csv_path, top_n=10):
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if 'SAscore' not in df.columns or len(df) == 0:
        return

    df_sorted = df.dropna(subset=['SAscore']).sort_values(by='SAscore', ascending=True)
    top_n_df = df_sorted.head(top_n)

    print(f"\n🏆 ================== 极易合成的前 {top_n} 个候选分子 (依据SAscore) ================== 🏆")
    for i, (_, row) in enumerate(top_n_df.iterrows()):
        print(f"  [Top {i + 1}] SMILES: {row['SMILES']}")
        print(f"           - 预测波长: {row['Predicted_Wavelength_nm']:.1f} nm | 类型: {row['Type']} | SAscore: {row['SAscore']:.2f} | 奖励分数: {row['Reward_Score']:.4f}")
    print("========================================================================================\n")

if __name__ == '__main__':
    TARGET_WAVELENGTH = 450.0
    CSV_FILE = f"candidate_dyes_lite_{int(TARGET_WAVELENGTH)}nm.csv"

    print(f"🎯 目标波长: {TARGET_WAVELENGTH}nm")
    env = DyeMoleculeEnv(target_wavelength=TARGET_WAVELENGTH, save_path=CSV_FILE)

    reward_logger = RewardLoggerCallback()
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.001)

    print("🚀 开始强化学习训练 (40000 steps)...")

    model.learn(total_timesteps=40000, callback=reward_logger)

    print("\n===== 最优分子演化轨迹 准确SMILES =====")
    for step_idx, smi in enumerate(env.best_trajectory):
        print(f"Step {step_idx}: {smi}")
    print("==========================================\n")

    print("🎉 训练完成。开始修复CSV表头及渲染图表...")

    try:
        temp_df = pd.read_csv(CSV_FILE, nrows=1)
        if 'SMILES' not in temp_df.columns or 'SAscore' not in temp_df.columns:
            print("⚠️ 检测到 CSV 文件表头缺失或不完整，正在自动修复...")
            full_df = pd.read_csv(CSV_FILE, header=None)
            if full_df.shape[1] == 6:
                full_df.columns = ["SMILES", "Predicted_Wavelength_nm", "Molecular_Weight", "Type", "Reward_Score",
                                   "SAscore"]
            elif full_df.shape[1] == 5:
                full_df.columns = ["SMILES", "Predicted_Wavelength_nm", "Molecular_Weight", "Type", "Reward_Score"]
                full_df['SAscore'] = full_df['SMILES'].apply(
                    lambda x: calculate_sascore(Chem.MolFromSmiles(x)) if isinstance(x, str) else np.nan)

            full_df.to_csv(CSV_FILE, index=False)
            print("✅ 表头及数据修复完成！")
    except Exception as e:
        print(f"表头检查跳过: {e}")

    plot_chemical_space(CSV_FILE)
    plot_reward_landscape(CSV_FILE, TARGET_WAVELENGTH)
    plot_best_trajectory(env.best_trajectory)
    plot_training_reward_curve(reward_logger)
    plot_wavelength_distribution(CSV_FILE, TARGET_WAVELENGTH)
    plot_dye_type_pie_chart(CSV_FILE)
    plot_mw_sa_barchart(CSV_FILE, top_n=10)

    print("✅ 所有图表已保存，总计 7 张图。请查看生成的 PNG 文件。")

    print_top_n_synthesizable(CSV_FILE, top_n=10)