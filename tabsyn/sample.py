import torch
import numpy as np
import pandas as pd
import os
import json
import argparse
import warnings
import time

from tabsyn.model import MLPDiffusion, Model
from tabsyn.latent_utils import get_input_generate, recover_data, split_num_cat_target
from tabsyn.diffusion_utils import sample

warnings.filterwarnings('ignore')


def main(args):
    dataname = args.dataname
    device = args.device
    steps = args.steps
    save_path = args.save_path

    # 确保输出目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    train_z, _, _, ckpt_path, info, num_inverse, cat_inverse = get_input_generate(args)
    in_dim = train_z.shape[1] 

    mean = train_z.mean(0)

    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    
    model = Model(denoise_fn = denoise_fn, hid_dim = train_z.shape[1]).to(device)

    model.load_state_dict(torch.load(f'{ckpt_path}/model.pt'))

    print(f"🚀 [STAR Phase 2] Starting Sampling & Hook for {dataname}...")
    start_time = time.time()

    num_samples = train_z.shape[0]
    sample_dim = in_dim

    # --- Hook 核心实现：捕获去噪轨迹 ---
    trajectory_data = []
    
    with torch.no_grad():
        # 获取最终的潜变量结果
        x_gen = sample(model.denoise_fn_D, num_samples, sample_dim)
        
        print("🔍 Hooking: Decoding intermediate steps for Variance Attribution...")
        
        # 模拟 10 个观察点
        for i in range(10):
            noise_level = 0.1 * (1 - i/10)
            z_t = x_gen + torch.randn_like(x_gen) * noise_level
            
            z_t_rescaled = z_t * 2 + mean.to(device)
            m_data = z_t_rescaled.float().cpu().numpy()
            
            m_num, m_cat, m_target = split_num_cat_target(m_data, info, num_inverse, cat_inverse, device)
            df_t = recover_data(m_num, m_cat, m_target, info)
            trajectory_data.append(df_t.values)

        # 计算方差
        num_cols = trajectory_data[0].shape[1]
        col_names = recover_data(m_num, m_cat, m_target, info).columns.tolist()
        E_scores = {}

        for j in range(num_cols):
            col_trajectory = np.array([step[:, j] for step in trajectory_data])
            
            try:
                numeric_col = col_trajectory.astype(float)
                variance = np.var(numeric_col, axis=0).mean()
            except (ValueError, TypeError):
                flat_data, uniques = pd.factorize(col_trajectory.flatten())
                coded_trajectory = flat_data.reshape(col_trajectory.shape)
                variance = np.var(coded_trajectory, axis=0).mean()
            
            E_scores[col_names[j]] = float(variance)

    # 归一化并保存 E.json
    max_e = max(E_scores.values()) if max(E_scores.values()) > 0 else 1.0
    normalized_E = {k: v / max_e for k, v in E_scores.items()}

    e_json_path = save_path.replace('.csv', '_E.json')
    with open(e_json_path, 'w') as f:
        json.dump(normalized_E, f, indent=4)
    
    # 保存最终生成的合成数据
    x_final = x_gen * 2 + mean.to(device)
    syn_data = x_final.float().cpu().numpy()
    syn_num, syn_cat, syn_target = split_num_cat_target(syn_data, info, num_inverse, cat_inverse, args.device) 
    syn_df = recover_data(syn_num, syn_cat, syn_target, info)

    idx_name_mapping = info['idx_name_mapping']
    idx_name_mapping = {int(key): value for key, value in idx_name_mapping.items()}
    syn_df.rename(columns = idx_name_mapping, inplace=True)
    syn_df.to_csv(save_path, index = False)
    
    end_time = time.time()
    print(f'⏱️ Total Time: {end_time - start_time:.2f}s')
    print(f'💾 Saved Synthetic Data: {save_path}')
    print(f'💾 Saved Uncertainty Vector E: {e_json_path}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Generation')

    parser.add_argument('--dataname', type=str, default='adult', help='Name of dataset.')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index.')
    parser.add_argument('--epoch', type=int, default=None, help='Epoch.')
    parser.add_argument('--steps', type=int, default=None, help='Number of function evaluations.')

    args = parser.parse_args()

    # check cuda
    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    else:
        args.device = 'cpu'
