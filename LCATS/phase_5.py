# import pandas as pd
# import numpy as np
# import json
# import time
# import argparse
# import re
# from pathlib import Path
# import pyomo.environ as pyo
# from pyomo.opt import SolverFactory

# class STARPhase5:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         self.base_root = Path("/root/autodl-tmp/LCATS")
#         self.base_path = self.base_root / "data" / data_name
#         self.syn_path = self.base_root / "synthetic" / data_name
#         self.stats_path = self.base_path / "usage_stats.json"
        
#         self.csv_path = self.syn_path / "tabsyn.csv"
#         self.constraints_path = self.base_path / "constraints.json"
#         self.metadata_path = self.base_path / "metadata.json"
#         self.buckets_path = self.base_path / "exclusive_buckets.json"
#         self.weights_path = self.base_path / "bucket_weights.json"

#     def _encode_categoricals(self, df, metadata):
#         """
#         通用逻辑：不再依赖 metadata 是否标注，
#         而是直接检测 Pandas 的数据类型（Dtype）。
#         """
#         encoders = {}
#         df_encoded = df.copy()
#         for col in df.columns:
#             # 如果不是数值型（int/float），则判定为需要编码的类别列
#             if not pd.api.types.is_numeric_dtype(df[col]):
#                 unique_vals = sorted(df[col].unique().tolist())
#                 mapping = {val: i for i, val in enumerate(unique_vals)}
#                 # 存储逆映射，用于最后还原数据
#                 encoders[col] = {i: val for val, i in mapping.items()} 
#                 df_encoded[col] = df_encoded[col].map(mapping)
#         return df_encoded, encoders

#     def _parse_formula_to_pyomo(self, formula, model, encoders):
#         """
#         通用逻辑：如果公式里出现了编码列的‘文本值’，自动替换为对应的‘数字’。
#         对于没有文字的数据集（如 King, News），此逻辑会自动跳过，不产生副作用。
#         """
#         pyomo_expr = formula
        
#         # 自动替换公式中的文本常量
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 # 兼容单双引号：将 'Bachelors' 或 "yes" 替换为数字
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))

#         # 替换变量名为 Pyomo 变量
#         col_names = sorted(model.x.keys(), key=len, reverse=True)
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x['{col}']", pyomo_expr)
            
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("====", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)

#     def _build_and_solve(self, row_data, current_weights, constraints, metadata, solver):
#         """构建数学模型并执行求解"""
#         model = pyo.ConcreteModel()
#         cols = row_data.index.tolist()
#         model.x = pyo.Var(cols, domain=pyo.Reals)
#         model.delta = pyo.Var(cols, domain=pyo.NonNegativeReals)
#         model.cons = pyo.ConstraintList()

#         for col in cols:
#             meta = metadata.get(col, {})
#             # --- 核心修改：大小写不敏感的整数域设置 ---
#             m_type = str(meta.get('type', '')).lower()
#             if m_type in ['integer', 'categorical']:
#                 model.x[col].domain = pyo.Integers
            
#             x_old = row_data[col]
#             model.x[col].set_value(x_old)
            
#             model.cons.add(model.delta[col] >= model.x[col] - x_old)
#             model.cons.add(model.delta[col] >= x_old - model.x[col])

#             if m_type != 'categorical' and 'range' in meta:
#                 r = meta['range']
#                 if isinstance(r, list) and len(r) == 2:
#                     try:
#                         lb = float(r[0])
#                         ub = float(r[1])
#                         model.x[col].setlb(lb)
#                         model.x[col].setub(ub)
#                     except (ValueError, TypeError):
#                         pass

#         for c_meta in constraints:
#             try:
#                 # 修复：传入缺失的 encoders 参数
#                 expr = self._parse_formula_to_pyomo(c_meta['formula'], model, encoders)
#                 model.cons.add(expr)
#             except: pass

#         def obj_rule(m):
#             return sum(current_weights.get(c, 1.0) * m.delta[c] for c in cols)
        
#         model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
#         result = solver.solve(model, tee=False)
#         return result, model

#     def solve_row(self, row_idx, row_data, weights, constraints, metadata, encoders, solver):
#         """增加 encoders 参数传递"""
#         result, model = self._build_and_solve(row_data, weights, constraints, metadata, encoders, solver)
        
#         if result.solver.termination_condition == pyo.TerminationCondition.optimal:
#             return pd.Series({c: pyo.value(model.x[c]) for c in row_data.index}), True
        
#         forced_weights = {k: v * 0.001 for k, v in weights.items()}
#         result, model = self._build_and_solve(row_data, forced_weights, constraints, metadata, encoders, solver)

#         if result.solver.termination_condition == pyo.TerminationCondition.optimal:
#             return pd.Series({c: pyo.value(model.x[c]) for c in row_data.index}), True
#         else:
#             return row_data, False

#     def run(self):
#         start_time = time.time()
#         print(f"🚀 [STAR] Phase 5: Two-Stage MIQP Alignment for {self.data_name}...")
        
#         # 加载数据
#         df = pd.read_csv(self.csv_path)
#         with open(self.constraints_path, 'r') as f: constraints = json.load(f)
#         with open(self.metadata_path, 'r') as f: metadata = json.load(f)
#         with open(self.buckets_path, 'r') as f: buckets = json.load(f)
#         with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)
        
#         # 编码处理
#         df_encoded, encoders = self._encode_categoricals(df, metadata)
        
#         # 求解器选择
#         try:
#             solver = SolverFactory('appsi_highs')
#             if not solver.available(): solver = SolverFactory('glpk')
#         except: solver = SolverFactory('glpk')

#         aligned_df = df_encoded.copy()
#         success_count = 0
#         total_rows = sum(len(v) for v in buckets.values())

#         for fingerprint, row_indices in buckets.items():
#             weights = bucket_strategies.get(fingerprint, {}).get("weights", {})
#             for idx in row_indices:
#                 # 修复：传入 encoders
#                 aligned_row, status = self.solve_row(idx, df_encoded.loc[idx], weights, constraints, metadata, encoders, solver)
#                 if status:
#                     aligned_df.loc[idx] = aligned_row
        
#         # --- 核心修改：整数列的强制取整与还原 ---
#         final_df = aligned_df.copy()
#         for col in final_df.columns:
#             m_type = str(metadata.get(col, {}).get('type', '')).lower()
            
#             # 只要是整数类型或分类映射列，统一执行四舍五入并转为 int
#             if m_type == 'integer' or col in encoders:
#                 final_df[col] = final_df[col].round().astype(int)
            
#             # 如果是分类列，再执行映射还原
#             if col in encoders:
#                 final_df[col] = final_df[col].map(encoders[col])
        
#         output_path = self.syn_path / "aligned_data.csv"
#         final_df.to_csv(output_path, index=False)
#         print(f"✅ Phase 5 完成。结果已保存至 {output_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataname', type=str, default='abalone')
#     args = parser.parse_args()
#     STARPhase5(data_name=args.dataname).run()




# import pandas as pd
# import numpy as np
# import json
# import time
# import argparse
# import re
# from pathlib import Path
# import pyomo.environ as pyo
# from pyomo.opt import SolverFactory

# class STARPhase5:
#     def __init__(self, data_name="abalone", gamma=0.1): # 引入 gamma 控制多样性强度
#         self.data_name = data_name
#         self.gamma = gamma # 排斥力系数 (Diversity weight)
#         self.base_root = Path("/root/autodl-tmp/LCATS")
#         self.base_path = self.base_root / "data" / data_name
#         self.syn_path = self.base_root / "synthetic" / data_name
#         self.stats_path = self.base_path / "usage_stats.json"
        
#         self.csv_path = self.syn_path / "tabsyn.csv"
#         self.constraints_path = self.base_path / "constraints.json"
#         self.metadata_path = self.base_path / "metadata.json"
#         self.buckets_path = self.base_path / "exclusive_buckets.json"
#         self.weights_path = self.base_path / "bucket_weights.json"

#     def _encode_categoricals(self, df, metadata):
#             """
#             通用逻辑：不再依赖 metadata 是否标注，
#             而是直接检测 Pandas 的数据类型（Dtype）。
#             """
#             encoders = {}
#             df_encoded = df.copy()
#             for col in df.columns:
#                 # 如果不是数值型（int/float），则判定为需要编码的类别列
#                 if not pd.api.types.is_numeric_dtype(df[col]):
#                     unique_vals = sorted(df[col].unique().tolist())
#                     mapping = {val: i for i, val in enumerate(unique_vals)}
#                     # 存储逆映射，用于最后还原数据
#                     encoders[col] = {i: val for val, i in mapping.items()} 
#                     df_encoded[col] = df_encoded[col].map(mapping)
#             return df_encoded, encoders

#     def _parse_formula_to_pyomo(self, formula, model, encoders):
#         """
#         通用逻辑：如果公式里出现了编码列的‘文本值’，自动替换为对应的‘数字’。
#         对于没有文字的数据集（如 King, News），此逻辑会自动跳过，不产生副作用。
#         """
#         pyomo_expr = formula
        
#         # 自动替换公式中的文本常量
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 # 兼容单双引号：将 'Bachelors' 或 "yes" 替换为数字
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))

#         # 替换变量名为 Pyomo 变量
#         col_names = sorted(model.x.keys(), key=len, reverse=True)
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x['{col}']", pyomo_expr)
            
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("====", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)


#     def _build_and_solve_batch(self, batch_data, current_weights, constraints, metadata, encoders, solver):
#         """核心修改：构建批次联合优化模型，引入粒子排斥力"""
#         model = pyo.ConcreteModel()
#         row_ids = list(range(len(batch_data)))
#         cols = batch_data.columns.tolist()
        
#         # 定义多维变量 [row, column]
#         model.x = pyo.Var(row_ids, cols, domain=pyo.Reals)
#         model.delta = pyo.Var(row_ids, cols, domain=pyo.NonNegativeReals)
#         # 为了计算样本间的排斥力，引入差值绝对值变量
#         model.repulse = pyo.Var(row_ids, row_ids, cols, domain=pyo.NonNegativeReals)
#         model.cons = pyo.ConstraintList()

#         for i in row_ids:
#             row_data = batch_data.iloc[i]
#             for col in cols:
#                 meta = metadata.get(col, {})
#                 m_type = str(meta.get('type', '')).lower()
#                 if m_type in ['integer', 'categorical']:
#                     model.x[i, col].domain = pyo.Integers
                
#                 x_old = row_data[col]
#                 model.x[i, col].set_value(x_old)
                
#                 # 距离约束 (Dist from diffusion)
#                 model.cons.add(model.delta[i, col] >= model.x[i, col] - x_old)
#                 model.cons.add(model.delta[i, col] >= x_old - model.x[i, col])

#                 # 范围约束
#                 if m_type != 'categorical' and 'range' in meta:
#                     r = meta['range']
#                     if isinstance(r, list) and len(r) == 2:
#                         try:
#                             model.x[i, col].setlb(float(r[0]))
#                             model.x[i, col].setub(float(r[1]))
#                         except: pass

#             # 严格等式/逻辑约束
#             for c_meta in constraints:
#                 try:
#                     # 修改：支持 Pyomo 索引变量
#                     # 此处需确保 _parse_formula 能处理 model.x[i, col]
#                     expr = self._parse_formula_to_pyomo_indexed(c_meta['formula'], model, i, encoders)
#                     model.cons.add(expr)
#                 except: pass

#         # 引入排斥力逻辑：计算 batch 内不同样本间的距离
#         if len(row_ids) > 1:
#             for i in row_ids:
#                 for j in row_ids:
#                     if i < j:
#                         for col in cols:
#                             # repulse[i,j,col] >= |x[i] - x[j]|
#                             model.cons.add(model.repulse[i,j,col] >= model.x[i,col] - model.x[j,col])
#                             model.cons.add(model.repulse[i,j,col] >= model.x[j,col] - model.x[i,col])

#         def obj_rule(m):
#             # 基础目标：最小化与原始数据的距离 (Alpha Precision)
#             dist_term = sum(current_weights.get(c, 1.0) * m.delta[i, c] for i in row_ids for c in cols)
#             # 排斥项：最大化样本间的距离 (Beta Recall)
#             # 注意：在 minimize 问题中，最大化等同于减去该项
#             repulse_term = self.gamma * sum(m.repulse[i,j,c] for i in row_ids for j in row_ids for c in cols if i < j)
#             return dist_term - repulse_term
        
#         model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
#         result = solver.solve(model, tee=False)
#         return result, model

#     def _parse_formula_to_pyomo_indexed(self, formula, model, row_idx, encoders):
#         """支持索引变量的公式解析"""
#         pyomo_expr = formula
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))
#         col_names = sorted(batch_cols_placeholder, key=len, reverse=True) # 使用全局列名
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x[{row_idx}, '{col}']", pyomo_expr)
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)

#     def run(self):
#         start_time = time.time()
#         print(f"🚀 [STAR] Phase 5: Diversity-Aware Alignment for {self.data_name}...")
        
#         # 1. 加载数据
#         df = pd.read_csv(self.csv_path)
#         with open(self.constraints_path, 'r') as f: constraints = json.load(f)
#         with open(self.metadata_path, 'r') as f: metadata = json.load(f)
#         with open(self.buckets_path, 'r') as f: buckets = json.load(f)
#         with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)
        
#         # 2. 核心修复：定义 df_encoded
#         df_encoded, encoders = self._encode_categoricals(df, metadata)
        
#         # 3. 更新全局变量供公式解析器使用
#         global batch_cols_placeholder
#         batch_cols_placeholder = df_encoded.columns.tolist()

#         # 4. 初始化求解器
#         try:
#             solver = SolverFactory('appsi_highs')
#             if not solver.available(): solver = SolverFactory('glpk')
#         except: solver = SolverFactory('glpk')

#         aligned_df = df_encoded.copy()
#         batch_size = 5 # 建议每 5-10 个样本为一个粒子组，兼顾速度与多样性

#         for fingerprint, row_indices in buckets.items():
#             weights = bucket_strategies.get(fingerprint, {}).get("weights", {})
#             # 将 bucket 内的行切分为多个 Batch
#             for b_idx in range(0, len(row_indices), batch_size):
#                 current_batch_rows = row_indices[b_idx : b_idx + batch_size]
#                 batch_data = df_encoded.loc[current_batch_rows]
                
#                 result, model = self._build_and_solve_batch(batch_data, weights, constraints, metadata, encoders, solver)
                
#                 if result.solver.termination_condition == pyo.TerminationCondition.optimal:
#                     for i, real_idx in enumerate(current_batch_rows):
#                         for col in batch_data.columns:
#                             aligned_df.loc[real_idx, col] = pyo.value(model.x[i, col])
                            
#                 # --- 核心修改：整数列的强制取整与还原 ---
#         final_df = aligned_df.copy()
#         for col in final_df.columns:
#             m_type = str(metadata.get(col, {}).get('type', '')).lower()
            
#             # 只要是整数类型或分类映射列，统一执行四舍五入并转为 int
#             if m_type == 'integer' or col in encoders:
#                 final_df[col] = final_df[col].round().astype(int)
            
#             # 如果是分类列，再执行映射还原
#             if col in encoders:
#                 final_df[col] = final_df[col].map(encoders[col])
        
#         output_path = self.syn_path / "aligned_data.csv"
#         final_df.to_csv(output_path, index=False)
#         print(f"✅ Phase 5 完成。结果已保存至 {output_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataname', type=str, default='abalone')
#     args = parser.parse_args()
#     STARPhase5(data_name=args.dataname).run()


import pandas as pd
import numpy as np
import json
import time
import argparse
import re
import os
from pathlib import Path
import pyomo.environ as pyo
from pyomo.opt import SolverFactory

# 定义全局变量以支持公式解析中的列名匹配
batch_cols_placeholder = []

class STARPhase5:
    def __init__(self, data_name="abalone", gamma=0.1):
        self.data_name = data_name
        self.gamma = gamma
        self.base_root = Path("/root/autodl-tmp/LCATS")
        self.base_path = self.base_root / "data" / data_name
        self.syn_path = self.base_root / "synthetic" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        
        self.csv_path = self.syn_path / "tabsyn.csv"
        self.constraints_path = self.base_path / "constraints.json"
        self.metadata_path = self.base_path / "metadata.json"
        self.buckets_path = self.base_path / "exclusive_buckets.json"
        self.weights_path = self.base_path / "bucket_weights.json"

    def _encode_categoricals(self, df, metadata):
        """通用逻辑：直接检测 Pandas 的数据类型（Dtype）。"""
        encoders = {}
        df_encoded = df.copy()
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                unique_vals = sorted(df[col].unique().tolist())
                mapping = {val: i for i, val in enumerate(unique_vals)}
                encoders[col] = {i: val for val, i in mapping.items()} 
                df_encoded[col] = df_encoded[col].map(mapping)
        return df_encoded, encoders

    def _load_exclusive_buckets(self):
        if not self.buckets_path.exists():
            print(f"⚠️ 未找到桶文件: {self.buckets_path}，将退化为全量逐行修复（不分桶）。")
            return None

        with open(self.buckets_path, 'r') as f:
            data = json.load(f)

        buckets = {}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list):
                    buckets[k] = v
                elif isinstance(v, dict) and "rows" in v and isinstance(v["rows"], list):
                    buckets[k] = v["rows"]

        if not buckets:
            print(f"⚠️ 桶文件存在但解析为空: {self.buckets_path}，将退化为全量逐行修复（不分桶）。")
            return None

        return buckets

    def _get_bucket_weights(self, bucket_strategies, bucket_key):
        entry = bucket_strategies.get(bucket_key, {})
        if isinstance(entry, dict) and "weights" in entry and isinstance(entry["weights"], dict):
            return entry["weights"]
        if isinstance(entry, dict):
            return entry
        return {}

    def _build_and_solve_row(self, row_data, current_weights, constraints, metadata, encoders, solver):
        """核心修复：逐行求解模型，并将 Diffusion 生成的小数作为起点进行整数对齐"""
        model = pyo.ConcreteModel()
        cols = row_data.index.tolist()
        row_idx = 0 
        
        model.x = pyo.Var([row_idx], cols, domain=pyo.Reals)
        model.delta = pyo.Var([row_idx], cols, domain=pyo.NonNegativeReals)
        model.cons = pyo.ConstraintList()

        total_constraints_attempted = 0
        actual_constraints_injected = 0

        for col in cols:
            meta = metadata.get(col, {})
            m_type = str(meta.get('type', '')).lower()
            
            is_integer_col = False
            if m_type in ['integer', 'categorical'] or col in encoders:
                is_integer_col = True
            
            for c_meta in constraints:
                if col in c_meta.get('cols', []) and re.search(r'\binteger\b', str(c_meta.get('formula', '')), re.IGNORECASE):
                    is_integer_col = True

            if is_integer_col:
                model.x[row_idx, col].domain = pyo.Integers

            x_gen = float(row_data[col])
            try:
                if model.x[row_idx, col].domain == pyo.Integers:
                    model.x[row_idx, col].set_value(int(round(x_gen)))
                else:
                    model.x[row_idx, col].set_value(x_gen)
            except:
                model.x[row_idx, col].set_value(0)

            model.cons.add(model.delta[row_idx, col] >= model.x[row_idx, col] - x_gen)
            model.cons.add(model.delta[row_idx, col] >= x_gen - model.x[row_idx, col])

            if m_type != 'categorical' and 'range' in meta:
                r = meta['range']
                if isinstance(r, list) and len(r) == 2:
                    try:
                        model.x[row_idx, col].setlb(float(r[0]))
                        model.x[row_idx, col].setub(float(r[1]))
                    except: 
                        pass

        for c_meta in constraints:
            total_constraints_attempted += 1
            expr_list = self._parse_formula_to_pyomo_indexed(c_meta.get('formula', ''), model, row_idx, encoders)
            if expr_list:
                for expr in expr_list:
                    try:
                        model.cons.add(expr)
                        actual_constraints_injected += 1
                    except:
                        pass
                        
        def obj_rule(m):
            return sum(float(current_weights.get(c, 1.0)) * m.delta[row_idx, c] for c in cols)
        
        model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
        result = solver.solve(model, tee=False)
        return result, model, actual_constraints_injected, total_constraints_attempted

    def _parse_formula_to_pyomo_indexed(self, formula, model, row_idx, encoders):
        """
        ✅ 增强版约束解析器：
        1) 支持 pandas 写法 df['col'] / df["col"]
        2) 支持列名包含 '.'（例如 education.num）
        3) 归一化 Unicode 符号：≤ ≥ ∧ ∨ ≠ ＝ 等 -> ASCII
        4) ✅ 新增：支持 .isin() 方法，转换为 OR 约束
        5) 跳过不支持的集合成员约束（∈ {..} / IN {..}）与整数集声明（ℤ）
        """
        if formula is None:
            return []

        # Unicode -> ASCII 归一化
        uni_map = {
            "≤": "<=",
            "≥": ">=",
            "≠": "!=",
            "＝": "=",
            "∧": " AND ",
            "∨": " OR ",
            "¬": " ~ ",
            "，": ",",
            "（": "(",
            "）": ")",
        }
        clean_f = str(formula)
        for k, v in uni_map.items():
            clean_f = clean_f.replace(k, v)

        clean_f = clean_f.replace("ℤ", " ZINT ")
        clean_f = clean_f.replace("∈", " IN ")

        # pandas 写法降级：df['col'] -> col
        clean_f = re.sub(r"df\[['\"]([^'\"]+)['\"]\]", r"\1", clean_f)

        # ✅ 新增：处理 .isin() 方法
        # 格式：col.isin([value1, value2, ...])
        # 转换为：(col == value1) | (col == value2) | ...
        isin_pattern = r'(\w+(?:\.\w+)?)\.isin\(\[([^\]]+)\]\)'
        
        def replace_isin(match):
            col_name = match.group(1)
            values_str = match.group(2)
            # 解析值列表
            values = []
            for v in values_str.split(','):
                v = v.strip()
                if v.startswith("'") or v.startswith('"'):
                    # 字符串值，保留引号用于后续编码器替换
                    values.append(v)
                else:
                    # 数值
                    values.append(v)
            
            # 构建 OR 表达式
            or_parts = [f"({col_name} == {v})" for v in values]
            return "(" + " | ".join(or_parts) + ")"
        
        clean_f = re.sub(isin_pattern, replace_isin, clean_f)

        # ✅ 新增：处理 (col != val1) & (col != val2) & ... 模式
        # 这种模式表示"col 不能是这些值"，我们需要转换为"col 必须是其他合法值"
        # 检测模式：多个 (col != value) 用 & 连接
        not_equal_pattern = r'\((\w+(?:\.\w+)?)\s*!=\s*([^)]+)\)'
        matches = list(re.finditer(not_equal_pattern, clean_f))
        
        if len(matches) >= 2:
            # 检查是否所有匹配都是同一个列
            col_name = matches[0].group(1)
            if all(m.group(1) == col_name for m in matches):
                # 提取所有不等于的值
                invalid_values = [m.group(2).strip() for m in matches]
                
                # 检查这个列是否在 encoders 中（分类列）
                if col_name in encoders:
                    # 获取所有合法值
                    all_values = set(encoders[col_name].keys())
                    # 将字符串值转换为编码值
                    invalid_codes = set()
                    for val in invalid_values:
                        val_clean = val.strip("'\"")
                        # 查找对应的编码
                        for code, label in encoders[col_name].items():
                            if label == val_clean:
                                invalid_codes.add(code)
                                break
                    
                    # 计算合法值（这些约束是"违反条件"，所以 invalid_codes 实际上是合法值）
                    # 例如：(sex != 'male') & (sex != 'female') 表示"sex 不能既不是 male 也不是 female"
                    # 即：sex 必须是 male 或 female
                    valid_codes = invalid_codes if invalid_codes else all_values
                    
                    if valid_codes and len(valid_codes) < len(all_values):
                        # 构建 OR 约束：col 必须是这些值之一
                        or_parts = [f"({col_name} == {code})" for code in sorted(valid_codes)]
                        new_constraint = "(" + " | ".join(or_parts) + ")"
                        clean_f = new_constraint
                        print(f"      ✅ 转换约束: {formula[:60]}... -> {new_constraint}")
                    else:
                        # 所有值都合法或没有约束，跳过
                        print(f"      ⚠️ 跳过约束（所有值都合法）: {formula[:60]}...")
                        return []

        # 剔除 LLM 生成的非代码干扰项
        clean_f = re.sub(r'\\u[0-9a-fA-F]{4}\s*\w+', '', clean_f)
        clean_f = re.sub(r'\b(and\s+)?(is\s+)?integer\b', '', clean_f, flags=re.IGNORECASE)

        # 安全替换符号
        clean_f = re.sub(r'(?<![<>=!])>(?!=)', '>=', clean_f)
        clean_f = re.sub(r'(?<![<>=!])<(?!=)', '<=', clean_f)
        clean_f = re.sub(r'(?<![<>!=])=(?![=])', '==', clean_f)
        clean_f = clean_f.replace('>==', '>=').replace('<==', '<=').replace('== ==', '==')

        # 处理逗号分隔的多条约束
        sub_formulas = [f.strip() for f in clean_f.split(',')]
        parsed_exprs = []

        global batch_cols_placeholder
        col_names = sorted(batch_cols_placeholder, key=len, reverse=True)

        for sub_f in sub_formulas:
            if not sub_f or len(sub_f) < 2:
                continue

            # 安全跳过：集合成员约束 / 整数集声明
            if re.search(r'\bIN\b', sub_f) or re.search(r'\bin\s*\{', sub_f, flags=re.IGNORECASE):
                print(f"      ⚠️ 跳过集合成员约束（当前版本不支持）：{sub_f}")
                continue
            if "ZINT" in sub_f:
                print(f"      ⚠️ 跳过整数集声明（用整数域处理）：{sub_f}")
                continue

            pyomo_expr = sub_f

            # 文本映射替换
            for col, mapping_rev in encoders.items():
                for code, label in mapping_rev.items():
                    pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))

            # 列名替换：不使用 \b，兼顾 col 中包含 '.' 等字符
            for col in col_names:
                pattern = rf"(?<![A-Za-z0-9_]){re.escape(col)}(?![A-Za-z0-9_])"
                pyomo_expr = re.sub(pattern, f"model.x[{row_idx}, '{col}']", pyomo_expr)

            # 逻辑符转换
            pyomo_expr = pyomo_expr.replace(" AND ", " & ").replace(" OR ", " | ")
            pyomo_expr = re.sub(r'\band\b', '&', pyomo_expr, flags=re.IGNORECASE)
            pyomo_expr = re.sub(r'\bor\b', '|', pyomo_expr, flags=re.IGNORECASE)

            try:
                parsed_exprs.append(eval(pyomo_expr.strip()))
            except Exception as e:
                print(f"      ❌ 解析子约束失败: {sub_f} | 尝试解析算式: {pyomo_expr} | Error: {e}")

        return parsed_exprs

    def run(self):
        start_time = time.time()
        print(f"🚀 [STAR] Phase 5: Sequential Alignment for {self.data_name}...")
        
        df = pd.read_csv(self.csv_path)
        with open(self.constraints_path, 'r') as f: constraints = json.load(f)
        with open(self.metadata_path, 'r') as f: metadata = json.load(f)
        with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)

        buckets = self._load_exclusive_buckets()
        
        df_encoded, encoders = self._encode_categoricals(df, metadata)
        
        global batch_cols_placeholder
        batch_cols_placeholder = df_encoded.columns.tolist()

        print(f"🔍 正在预检 {len(constraints)} 条业务约束...")
        for idx, c in enumerate(constraints):
            try:
                test_model = pyo.ConcreteModel()
                test_model.x = pyo.Var([0], batch_cols_placeholder, domain=pyo.Reals)
                self._parse_formula_to_pyomo_indexed(c.get('formula', ''), test_model, 0, encoders)
            except:
                pass
        print("✅ 约束预检完成。")

        # 初始化求解器，确保 PATH 包含 glpsol
        solver = None
        try:
            solver = SolverFactory('appsi_highs')
            if solver.available():
                print("✅ 使用 HiGHS 求解器")
            else:
                solver = None
        except:
            solver = None
        
        if solver is None:
            try:
                # 设置 GLPK 可执行文件路径
                glpk_path = "/root/miniconda3/envs/tabsyn/bin/glpsol"
                if os.path.exists(glpk_path):
                    os.environ['PATH'] = f"/root/miniconda3/envs/tabsyn/bin:{os.environ.get('PATH', '')}"
                solver = SolverFactory('glpk')
                if solver.available():
                    print("✅ 使用 GLPK 求解器")
                else:
                    raise RuntimeError("GLPK 求解器不可用")
            except Exception as e:
                raise RuntimeError(f"无法初始化求解器: {e}")

        aligned_df = df_encoded.copy()
        
        success_rows = 0
        total_rows = len(df_encoded)

        if buckets is not None:
            bucket_keys = list(buckets.keys())
            print(f"🧩 检测到 Phase3 分桶：{len(bucket_keys)} 个 bucket，将按 bucket 逐个求解。")

            for b_i, bucket_key in enumerate(bucket_keys, start=1):
                row_indices = buckets.get(bucket_key, [])
                if not row_indices:
                    continue

                weights = self._get_bucket_weights(bucket_strategies, bucket_key)
                if weights:
                    print(f"🧩 [Bucket {b_i}/{len(bucket_keys)}] key={bucket_key} | 行数={len(row_indices)} | 权重覆盖列={len(weights)}")
                else:
                    print(f"🧩 [Bucket {b_i}/{len(bucket_keys)}] key={bucket_key} | 行数={len(row_indices)} | 未找到权重，回退默认权重=1")

                for idx, i in enumerate(row_indices):
                    if i < 0 or i >= total_rows:
                        continue

                    row_data = df_encoded.iloc[i]
                    result, model, injected, attempted = self._build_and_solve_row(
                        row_data, weights, constraints, metadata, encoders, solver
                    )
                    
                    if result.solver.termination_condition == pyo.TerminationCondition.optimal:
                        success_rows += 1
                        for col in df_encoded.columns:
                            aligned_df.iloc[i, aligned_df.columns.get_loc(col)] = pyo.value(model.x[0, col])
                    
                    # 每100行打印一次进度
                    if (idx + 1) % 100 == 0:
                        print(f"  ⏳ Bucket {b_i} 进度: {idx+1}/{len(row_indices)} 行")

                print(f"✅ Bucket 完成: {bucket_key} | 累计成功对齐数: {success_rows}/{total_rows}")

        else:
            print("⚠️ 未使用分桶信息，退化为全量逐行修复。")
            for i in range(total_rows):
                row_data = df_encoded.iloc[i]
                weights = {}
                
                result, model, injected, attempted = self._build_and_solve_row(
                    row_data, weights, constraints, metadata, encoders, solver
                )
                
                if result.solver.termination_condition == pyo.TerminationCondition.optimal:
                    success_rows += 1
                    for col in df_encoded.columns:
                        aligned_df.iloc[i, aligned_df.columns.get_loc(col)] = pyo.value(model.x[0, col])
                
                if (i + 1) % 50 == 0:
                    print(f"⏳ 进度: {i+1}/{total_rows} 行 | 成功对齐数: {success_rows}")
                            
        final_df = aligned_df.copy()
        for col in final_df.columns:
            m_type = str(metadata.get(col, {}).get('type', '')).lower()
            if m_type == 'integer' or col in encoders:
                final_df[col] = final_df[col].round().astype(int)
            if col in encoders:
                final_df[col] = final_df[col].map(encoders[col])
        
        output_path = self.syn_path / "aligned_data.csv"
        final_df.to_csv(output_path, index=False)
        elapsed = time.time() - start_time
        print(f"✅ Phase 5 完成。成功: {success_rows}/{total_rows}. 耗时: {elapsed/60:.2f} 分钟")
        print(f"✅ 结果存至 {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataname', type=str, default='abalone')
    args = parser.parse_args()
    STARPhase5(data_name=args.dataname).run()
