# import pandas as pd
# import numpy as np
# import json
# import os
# import time
# import argparse
# from pathlib import Path

# class STARPhase3:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         # 统一路径管理
#         self.project_root = Path("/root/autodl-tmp/LCATS")
#         self.base_path = self.project_root / "data" / data_name
#         self.stats_path = self.base_path / "usage_stats.json"
        
#         self.verify_script_path = self.base_path / "verify_script.py"
#         self.constraints_path = self.base_path / "constraints.json"
#         # 路径指向根目录下的 synthetic 文件夹
#         self.csv_path = self.project_root / "synthetic" / data_name / "tabsyn.csv"

#     def _load_verify_script(self):
#         """直接加载脚本，不再使用正则修改，因为 Phase 1 已确保输出格式正确"""
#         if not self.verify_script_path.exists():
#             raise FileNotFoundError(f"Verify script not found at {self.verify_script_path}")
        
#         with open(self.verify_script_path, 'r') as f:
#             script_content = f.read()
        
#         # 注入依赖环境
#         namespace = {"pd": pd, "np": np}
#         try:
#             exec(script_content, namespace)
#             return namespace['verify']
#         except Exception as e:
#             raise RuntimeError(f"❌ 加载 verify_script.py 失败: {e}")

#     def run(self):
#         start_time = time.time()
#         print(f"🚀 [STAR] Phase 3: Diagnostic & Bucketing for {self.data_name}...")

#         if not self.csv_path.exists():
#             print(f"❌ 找不到合成数据文件: {self.csv_path}")
#             return
        
#         df = pd.read_csv(self.csv_path)
#         # 获取干净的验证函数
#         verify_func_row_level = self._load_verify_script()

#         print("🔍 Scanning for violations (Row-level)...")
#         # 这里的 violation_masks 现在是 [Series1, Series2, ...]
#         violation_masks = verify_func_row_level(df)
        
#         # 将 Series 列表转换为矩阵，形状为 (样本数, 约束数)
#         # 每一行代表一个样本在各个约束下的对错情况
#         violation_matrix = pd.DataFrame(violation_masks).T 
        
#         with open(self.constraints_path, 'r') as f:
#             constraints_meta = json.load(f)
        
#         # 对齐列名
#         violation_matrix.columns = [f"constraint_{i}" for i in range(len(constraints_meta))]

#         row_diagnostics = {} 
#         buckets = {}         
#         clean_indices = [] 

#         # 遍历矩阵，识别脏数据和干净数据
#         for idx, row in violation_matrix.iterrows():
#             # 记录所有值为 True（违规）的索引
#             violated_indices = [i for i, is_violated in enumerate(row) if is_violated]
            
#             if violated_indices:
#                 row_diagnostics[int(idx)] = violated_indices
#                 # 分桶：将具有相同错误模式的行归为一类
#                 fingerprint = str(tuple(sorted(violated_indices)))
#                 if fingerprint not in buckets:
#                     buckets[fingerprint] = []
#                 buckets[fingerprint].append(int(idx))
#             else:
#                 clean_indices.append(int(idx))

#         # 保存结果到数据目录
#         self._save_results(row_diagnostics, buckets, clean_indices)

#         duration = time.time() - start_time
#         self._update_stats(duration)
        
#         print(f"✅ Phase 3 Complete.")
#         print(f"   - Total Synthetic Rows: {len(df)}")
#         print(f"   - Clean Rows: {len(clean_indices)}")
#         print(f"   - Corrupted Rows: {len(row_diagnostics)}")

#     def _save_results(self, row_diagnostics, buckets, clean_indices):
#         save_map = {
#             "diagnostic_report.json": row_diagnostics,
#             "exclusive_buckets.json": buckets,
#             "clean_indices.json": clean_indices
#         }
#         for name, data in save_map.items():
#             with open(self.base_path / name, 'w') as f:
#                 json.dump(data, f, indent=4)

#     def _update_stats(self, duration):
#         stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
#         if self.stats_path.exists():
#             with open(self.stats_path, "r") as f:
#                 stats = json.load(f)
#         stats["total_time"] += duration
#         if "Phase 3" not in stats["phases_completed"]:
#             stats["phases_completed"].append("Phase 3")
#         with open(self.stats_path, "w") as f:
#             json.dump(stats, f, indent=4)

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='STAR Phase 3: Diagnostic Bucketing')
#     parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
#     args = parser.parse_args()

#     p3 = STARPhase3(data_name=args.dataname)
#     p3.run()


import pandas as pd
import numpy as np
import json
import os
import time
import argparse
from pathlib import Path

class STARPhase3:
    def __init__(self, data_name="abalone"):
        self.data_name = data_name
        # 统一路径管理
        self.project_root = Path("/root/autodl-tmp/LCATS")
        self.base_path = self.project_root / "data" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        
        self.verify_script_path = self.base_path / "verify_script.py"
        self.constraints_path = self.base_path / "constraints.json"
        # 路径指向根目录下的 synthetic 文件夹
        self.csv_path = self.project_root / "synthetic" / data_name / "tabsyn.csv"

    def _load_verify_script(self):
        """直接加载脚本，不再使用正则修改，因为 Phase 1 已确保输出格式正确"""
        if not self.verify_script_path.exists():
            raise FileNotFoundError(f"Verify script not found at {self.verify_script_path}")
        
        with open(self.verify_script_path, 'r') as f:
            script_content = f.read()
        
        # 注入依赖环境
        namespace = {"pd": pd, "np": np}
        try:
            exec(script_content, namespace)
            return namespace['verify']
        except Exception as e:
            raise RuntimeError(f"❌ 加载 verify_script.py 失败: {e}")

    # ✅【新增】最小必要校验：verify 输出必须是 list[Series(bool)] 且长度正确
    def _validate_and_align_masks(self, violation_masks, df_len, constraints_meta_len):
        if not isinstance(violation_masks, list):
            raise ValueError("❌ verify(df) must return a list of boolean Series (list[Series]).")

        if constraints_meta_len is None:
            constraints_meta_len = len(violation_masks)

        if len(violation_masks) != constraints_meta_len:
            print(f"⚠️ 警告：verify 返回规则数({len(violation_masks)}) 与 constraints.json 条数({constraints_meta_len}) 不一致，将按最小长度对齐。")

        L = min(len(violation_masks), constraints_meta_len)
        violation_masks = violation_masks[:L]

        # 强校验每个 mask 的形状与 dtype
        for i, m in enumerate(violation_masks):
            if not isinstance(m, pd.Series):
                raise TypeError(f"❌ verify 返回第 {i} 个元素不是 pd.Series，而是 {type(m)}。请检查 verify_script.py 中 res.append(...) 的写法。")
            if len(m) != df_len:
                raise ValueError(f"❌ verify 返回第 {i} 个 Series 长度为 {len(m)}，但 df 行数为 {df_len}。请检查 verify 逻辑是否进行了聚合/过滤。")
            # dtype 强制为 bool（允许 object 里装 bool，但要能安全转换）
            if m.dtype != bool:
                try:
                    m2 = m.astype(bool)
                    # 进一步检查：原始值若含 NaN，astype(bool) 会把 NaN 当 True/False 不可控，这里直接禁止
                    if m.isna().any():
                        raise ValueError("contains NaN")
                    violation_masks[i] = m2
                except Exception:
                    raise TypeError(f"❌ verify 返回第 {i} 个 Series dtype={m.dtype}，且无法安全转为 bool 或包含 NaN。请确保 True=VIOLATED, False=SATISFIED。")

        return violation_masks, L

    def run(self):
        start_time = time.time()
        print(f"🚀 [STAR] Phase 3: Diagnostic & Bucketing for {self.data_name}...")

        if not self.csv_path.exists():
            print(f"❌ 找不到合成数据文件: {self.csv_path}")
            return
        
        df = pd.read_csv(self.csv_path)

        with open(self.constraints_path, 'r') as f:
            constraints_meta = json.load(f)

        # 获取干净的验证函数
        verify_func_row_level = self._load_verify_script()

        print("🔍 Scanning for violations (Row-level)...")
        violation_masks = verify_func_row_level(df)

        # ✅【新增】对齐 + 校验（最小修改）
        violation_masks, L = self._validate_and_align_masks(
            violation_masks=violation_masks,
            df_len=len(df),
            constraints_meta_len=len(constraints_meta)
        )
        constraints_meta = constraints_meta[:L]

        # ✅【修改】更稳的拼接方式：按列 concat（每个 mask 是一列）
        # 形状为 (样本数, 约束数)
        violation_matrix = pd.concat(
            [m.reset_index(drop=True) for m in violation_masks],
            axis=1
        )

        # 对齐列名
        violation_matrix.columns = [f"constraint_{i}" for i in range(len(constraints_meta))]

        row_diagnostics = {} 
        buckets = {}         
        clean_indices = [] 

        # 遍历矩阵，识别脏数据和干净数据
        for idx, row in violation_matrix.iterrows():
            # 记录所有值为 True（违规）的索引
            violated_indices = [i for i, is_violated in enumerate(row) if bool(is_violated)]
            
            if violated_indices:
                row_diagnostics[int(idx)] = violated_indices
                # 分桶：将具有相同错误模式的行归为一类
                fingerprint = str(tuple(sorted(violated_indices)))
                if fingerprint not in buckets:
                    buckets[fingerprint] = []
                buckets[fingerprint].append(int(idx))
            else:
                clean_indices.append(int(idx))

        # 保存结果到数据目录
        self._save_results(row_diagnostics, buckets, clean_indices)

        duration = time.time() - start_time
        self._update_stats(duration)
        
        print(f"✅ Phase 3 Complete.")
        print(f"   - Total Synthetic Rows: {len(df)}")
        print(f"   - Clean Rows: {len(clean_indices)}")
        print(f"   - Corrupted Rows: {len(row_diagnostics)}")

    def _save_results(self, row_diagnostics, buckets, clean_indices):
        save_map = {
            "diagnostic_report.json": row_diagnostics,
            "exclusive_buckets.json": buckets,
            "clean_indices.json": clean_indices
        }
        for name, data in save_map.items():
            with open(self.base_path / name, 'w') as f:
                json.dump(data, f, indent=4)

    def _update_stats(self, duration):
        stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
        if self.stats_path.exists():
            with open(self.stats_path, "r") as f:
                stats = json.load(f)
        stats["total_time"] += duration
        if "Phase 3" not in stats["phases_completed"]:
            stats["phases_completed"].append("Phase 3")
        with open(self.stats_path, "w") as f:
            json.dump(stats, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='STAR Phase 3: Diagnostic Bucketing')
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    p3 = STARPhase3(data_name=args.dataname)
    p3.run()