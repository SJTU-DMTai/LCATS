# import pandas as pd
# import numpy as np
# import json
# import time
# import argparse
# import re
# from pathlib import Path
# import pyomo.environ as pyo
# from pyomo.opt import SolverFactory

# class LCATSPhase5:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         self.base_root = Path("/root/autodl-tmp/tabsyn_new")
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
#         """
#         encoders = {}
#         df_encoded = df.copy()
#         for col in df.columns:
#             if not pd.api.types.is_numeric_dtype(df[col]):
#                 unique_vals = sorted(df[col].unique().tolist())
#                 mapping = {val: i for i, val in enumerate(unique_vals)}
#                 encoders[col] = {i: val for val, i in mapping.items()} 
#                 df_encoded[col] = df_encoded[col].map(mapping)
#         return df_encoded, encoders

#     def _parse_formula_to_pyomo(self, formula, model, encoders):
#         """
#         """
#         pyomo_expr = formula
        
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))

#         col_names = sorted(model.x.keys(), key=len, reverse=True)
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x['{col}']", pyomo_expr)
            
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("====", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)

#     def _build_and_solve(self, row_data, current_weights, constraints, metadata, solver):
#         model = pyo.ConcreteModel()
#         cols = row_data.index.tolist()
#         model.x = pyo.Var(cols, domain=pyo.Reals)
#         model.delta = pyo.Var(cols, domain=pyo.NonNegativeReals)
#         model.cons = pyo.ConstraintList()

#         for col in cols:
#             meta = metadata.get(col, {})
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
#                 expr = self._parse_formula_to_pyomo(c_meta['formula'], model, encoders)
#                 model.cons.add(expr)
#             except: pass

#         def obj_rule(m):
#             return sum(current_weights.get(c, 1.0) * m.delta[c] for c in cols)
        
#         model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
#         result = solver.solve(model, tee=False)
#         return result, model

#     def solve_row(self, row_idx, row_data, weights, constraints, metadata, encoders, solver):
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
#         print(f"[LCATS] Phase 5: Two-Stage MIQP Alignment for {self.data_name}...")
        
#         df = pd.read_csv(self.csv_path)
#         with open(self.constraints_path, 'r') as f: constraints = json.load(f)
#         with open(self.metadata_path, 'r') as f: metadata = json.load(f)
#         with open(self.buckets_path, 'r') as f: buckets = json.load(f)
#         with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)
        
#         df_encoded, encoders = self._encode_categoricals(df, metadata)
        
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
#                 aligned_row, status = self.solve_row(idx, df_encoded.loc[idx], weights, constraints, metadata, encoders, solver)
#                 if status:
#                     aligned_df.loc[idx] = aligned_row
        
#         final_df = aligned_df.copy()
#         for col in final_df.columns:
#             m_type = str(metadata.get(col, {}).get('type', '')).lower()
            
#             if m_type == 'integer' or col in encoders:
#                 final_df[col] = final_df[col].round().astype(int)
            
#             if col in encoders:
#                 final_df[col] = final_df[col].map(encoders[col])
        
#         output_path = self.syn_path / "aligned_data.csv"
#         final_df.to_csv(output_path, index=False)

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataname', type=str, default='abalone')
#     args = parser.parse_args()
#     LCATSPhase5(data_name=args.dataname).run()




# import pandas as pd
# import numpy as np
# import json
# import time
# import argparse
# import re
# from pathlib import Path
# import pyomo.environ as pyo
# from pyomo.opt import SolverFactory

# class LCATSPhase5:
#         self.data_name = data_name
#         self.base_root = Path("/root/autodl-tmp/tabsyn_new")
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
#             """
#             encoders = {}
#             df_encoded = df.copy()
#             for col in df.columns:
#                 if not pd.api.types.is_numeric_dtype(df[col]):
#                     unique_vals = sorted(df[col].unique().tolist())
#                     mapping = {val: i for i, val in enumerate(unique_vals)}
#                     encoders[col] = {i: val for val, i in mapping.items()} 
#                     df_encoded[col] = df_encoded[col].map(mapping)
#             return df_encoded, encoders

#     def _parse_formula_to_pyomo(self, formula, model, encoders):
#         """
#         """
#         pyomo_expr = formula
        
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))

#         col_names = sorted(model.x.keys(), key=len, reverse=True)
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x['{col}']", pyomo_expr)
            
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("====", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)


#     def _build_and_solve_batch(self, batch_data, current_weights, constraints, metadata, encoders, solver):
#         model = pyo.ConcreteModel()
#         row_ids = list(range(len(batch_data)))
#         cols = batch_data.columns.tolist()
        
#         model.x = pyo.Var(row_ids, cols, domain=pyo.Reals)
#         model.delta = pyo.Var(row_ids, cols, domain=pyo.NonNegativeReals)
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
                
#                 model.cons.add(model.delta[i, col] >= model.x[i, col] - x_old)
#                 model.cons.add(model.delta[i, col] >= x_old - model.x[i, col])

#                 if m_type != 'categorical' and 'range' in meta:
#                     r = meta['range']
#                     if isinstance(r, list) and len(r) == 2:
#                         try:
#                             model.x[i, col].setlb(float(r[0]))
#                             model.x[i, col].setub(float(r[1]))
#                         except: pass

#             for c_meta in constraints:
#                 try:
#                     expr = self._parse_formula_to_pyomo_indexed(c_meta['formula'], model, i, encoders)
#                     model.cons.add(expr)
#                 except: pass

#         if len(row_ids) > 1:
#             for i in row_ids:
#                 for j in row_ids:
#                     if i < j:
#                         for col in cols:
#                             # repulse[i,j,col] >= |x[i] - x[j]|
#                             model.cons.add(model.repulse[i,j,col] >= model.x[i,col] - model.x[j,col])
#                             model.cons.add(model.repulse[i,j,col] >= model.x[j,col] - model.x[i,col])

#         def obj_rule(m):
#             dist_term = sum(current_weights.get(c, 1.0) * m.delta[i, c] for i in row_ids for c in cols)
#             repulse_term = self.gamma * sum(m.repulse[i,j,c] for i in row_ids for j in row_ids for c in cols if i < j)
#             return dist_term - repulse_term
        
#         model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
#         result = solver.solve(model, tee=False)
#         return result, model

#     def _parse_formula_to_pyomo_indexed(self, formula, model, row_idx, encoders):
#         pyomo_expr = formula
#         for col, mapping_rev in encoders.items():
#             for code, label in mapping_rev.items():
#                 pyomo_expr = pyomo_expr.replace(f"'{label}'", str(code)).replace(f'"{label}"', str(code))
#         for col in col_names:
#             pattern = rf"\b{re.escape(col)}\b"
#             pyomo_expr = re.sub(pattern, f"model.x[{row_idx}, '{col}']", pyomo_expr)
#         pyomo_expr = pyomo_expr.replace("=", "==").replace("AND", "&").replace("OR", "|")
#         return eval(pyomo_expr)

#     def run(self):
#         start_time = time.time()
#         print(f"[LCATS] Phase 5: Diversity-Aware Alignment for {self.data_name}...")
        
#         df = pd.read_csv(self.csv_path)
#         with open(self.constraints_path, 'r') as f: constraints = json.load(f)
#         with open(self.metadata_path, 'r') as f: metadata = json.load(f)
#         with open(self.buckets_path, 'r') as f: buckets = json.load(f)
#         with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)
        
#         df_encoded, encoders = self._encode_categoricals(df, metadata)
        
#         global batch_cols_placeholder
#         batch_cols_placeholder = df_encoded.columns.tolist()

#         try:
#             solver = SolverFactory('appsi_highs')
#             if not solver.available(): solver = SolverFactory('glpk')
#         except: solver = SolverFactory('glpk')

#         aligned_df = df_encoded.copy()

#         for fingerprint, row_indices in buckets.items():
#             weights = bucket_strategies.get(fingerprint, {}).get("weights", {})
#             for b_idx in range(0, len(row_indices), batch_size):
#                 current_batch_rows = row_indices[b_idx : b_idx + batch_size]
#                 batch_data = df_encoded.loc[current_batch_rows]
                
#                 result, model = self._build_and_solve_batch(batch_data, weights, constraints, metadata, encoders, solver)
                
#                 if result.solver.termination_condition == pyo.TerminationCondition.optimal:
#                     for i, real_idx in enumerate(current_batch_rows):
#                         for col in batch_data.columns:
#                             aligned_df.loc[real_idx, col] = pyo.value(model.x[i, col])
                            
#         final_df = aligned_df.copy()
#         for col in final_df.columns:
#             m_type = str(metadata.get(col, {}).get('type', '')).lower()
            
#             if m_type == 'integer' or col in encoders:
#                 final_df[col] = final_df[col].round().astype(int)
            
#             if col in encoders:
#                 final_df[col] = final_df[col].map(encoders[col])
        
#         output_path = self.syn_path / "aligned_data.csv"
#         final_df.to_csv(output_path, index=False)

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataname', type=str, default='abalone')
#     args = parser.parse_args()
#     LCATSPhase5(data_name=args.dataname).run()


import pandas as pd
import numpy as np
import json
import time
import argparse
import re
import os
import ast
from pathlib import Path
import pyomo.environ as pyo
from pyomo.opt import SolverFactory

batch_cols_placeholder = []

class LCATSPhase5:
    def __init__(self, data_name="abalone", gamma=0.1):
        self.data_name = data_name
        self.gamma = gamma
        script_dir = Path(__file__).resolve().parent
        auto_root = script_dir
        if (
            not (script_dir / "data" / data_name).exists()
            and (script_dir.parent / "data" / data_name).exists()
        ):
            auto_root = script_dir.parent
        self.base_root = Path(
            os.environ.get("LCATS_ROOT", auto_root)
        ).expanduser().resolve()
        self.base_path = self.base_root / "data" / data_name
        self.syn_path = self.base_root / "synthetic" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        
        self.csv_path = self.syn_path / "tabsyn.csv"
        self.constraints_path = self.base_path / "constraints.json"
        self.metadata_path = self.base_path / "metadata.json"
        self.buckets_path = self.base_path / "exclusive_buckets.json"
        self.weights_path = self.base_path / "bucket_weights.json"

    def _encode_categoricals(self, df, metadata):
        """Detect categorical columns from pandas dtypes."""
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
            print("No buckets found; using all rows")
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
            print("Empty bucket file; using all rows")
            return None

        return buckets

    def _get_trial_count(self, bucket_strategies):
        max_trials = 1
        for entry in bucket_strategies.values():
            if isinstance(entry, dict) and isinstance(entry.get("trials"), list):
                max_trials = max(max_trials, len(entry["trials"]))
        return max_trials

    def _get_bucket_weights(self, bucket_strategies, bucket_key, trial_idx=0):
        entry = bucket_strategies.get(bucket_key, {})
        if isinstance(entry, dict) and isinstance(entry.get("trials"), list) and entry["trials"]:
            trial = entry["trials"][min(trial_idx, len(entry["trials"]) - 1)]
            if isinstance(trial, dict) and isinstance(trial.get("weights"), dict):
                return trial["weights"]
        if isinstance(entry, dict) and "weights" in entry and isinstance(entry["weights"], dict):
            return entry["weights"]
        if isinstance(entry, dict):
            return entry
        return {}

    def _build_and_solve_row(self, row_data, current_weights, constraints, metadata, encoders, solver):
        """Solve one row and align integer variables from the diffusion sample."""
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

            if m_type == 'categorical' and col in encoders and 'range' in meta:
                allowed_codes = []
                allowed_labels = meta.get('range', [])
                if isinstance(allowed_labels, list):
                    for code, label in encoders[col].items():
                        if label in allowed_labels:
                            allowed_codes.append(int(code))
                if allowed_codes and allowed_codes == list(range(min(allowed_codes), max(allowed_codes) + 1)):
                    model.x[row_idx, col].setlb(min(allowed_codes))
                    model.x[row_idx, col].setub(max(allowed_codes))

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
            valid_formula = self._formula_for_milp(c_meta)
            expr_list = self._parse_formula_to_pyomo_indexed(valid_formula, model, row_idx, encoders)
            if expr_list:
                for expr in expr_list:
                    try:
                        model.cons.add(expr)
                        actual_constraints_injected += 1
                    except Exception as e:
                        print(f"MILP constraint error: {valid_formula} | {e}")
                        
        def obj_rule(m):
            return sum(float(current_weights.get(c, 1.0)) * m.delta[row_idx, c] for c in cols)
        
        model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)
        result = solver.solve(model, tee=False)
        return result, model, actual_constraints_injected, total_constraints_attempted

    def _normalize_formula(self, formula):
        if formula is None:
            return ""
        text = str(formula)
        for k, v in {
            "≤": "<=", "≥": ">=", "≠": "!=", "＝": "=",
            "∧": " & ", "∨": " | ", "¬": " ~ ",
            "，": ",", "（": "(", "）": ")",
        }.items():
            text = text.replace(k, v)
        text = re.sub(r"(?<![<>=!])=(?![=])", "==", text)
        return text.strip()

    def _legacy_violation_to_valid(self, formula):
        """Compatibility for older constraints.json where formula meant VIOLATED."""
        f = self._normalize_formula(formula)
        m_int = re.match(r"^\s*([A-Za-z_][\w.]*)\s*!=\s*\1\.astype\(int\)\s*$", f)
        if m_int:
            return f'is_integer(C["{m_int.group(1)}"])'

        neq_matches = re.findall(r"\(?\s*([A-Za-z_][\w.]*)\s*!=\s*(['\"][^'\"]+['\"])\s*\)?", f)
        if len(neq_matches) >= 2 and len({m[0] for m in neq_matches}) == 1:
            col = neq_matches[0][0]
            vals = [m[1] for m in neq_matches]
            return f'isin(C["{col}"], [{", ".join(vals)}])'

        m = re.match(r"^\s*(?:C\[['\"]([^'\"]+)['\"]\]|df\[['\"]([^'\"]+)['\"]\]|([A-Za-z_][\w.]*))\s*(<=|>=|<|>|==|!=)\s*(.+?)\s*$", f)
        if not m:
            return f

        col = m.group(1) or m.group(2) or m.group(3)
        op = m.group(4)
        rhs = m.group(5)
        inverse = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
        return f'C["{col}"] {inverse[op]} {rhs}'

    def _formula_for_milp(self, c_meta):
        formula = c_meta.get("formula", "")
        if c_meta.get("polarity") == "valid":
            return self._normalize_formula(formula)
        return self._legacy_violation_to_valid(formula)

    def _prepare_formula_ast(self, formula):
        expr = self._normalize_formula(formula)
        name_to_col = {}

        def repl_col(match):
            col = match.group(1) or match.group(2)
            key = f"__col_{len(name_to_col)}"
            name_to_col[key] = col
            return key

        expr = re.sub(r"C\[['\"]([^'\"]+)['\"]\]", repl_col, expr)
        expr = re.sub(r"df\[['\"]([^'\"]+)['\"]\]", repl_col, expr)

        global batch_cols_placeholder
        for col in sorted(batch_cols_placeholder, key=len, reverse=True):
            if not isinstance(col, str) or not col.isidentifier():
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(col)}(?![A-Za-z0-9_])", expr):
                key = f"__col_{len(name_to_col)}"
                name_to_col[key] = col
                expr = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(col)}(?![A-Za-z0-9_])", key, expr)

        return expr, name_to_col

    def _label_to_code(self, col, value, encoders):
        if col not in encoders:
            return value
        for code, label in encoders[col].items():
            if str(label) == str(value):
                return int(code)
        return value

    def _linear_expr_from_ast(self, node, model, row_idx, encoders, name_to_col):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in name_to_col:
                raise ValueError(f"Unknown variable {node.id}")
            return model.x[row_idx, name_to_col[node.id]]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._linear_expr_from_ast(node.operand, model, row_idx, encoders, name_to_col)
        if isinstance(node, ast.BinOp):
            left = self._linear_expr_from_ast(node.left, model, row_idx, encoders, name_to_col)
            right = self._linear_expr_from_ast(node.right, model, row_idx, encoders, name_to_col)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                if isinstance(left, (int, float)):
                    return left * right
                if isinstance(right, (int, float)):
                    return right * left
                raise ValueError("Nonlinear multiplication is not MILP-linearizable")
            if isinstance(node.op, ast.Div):
                if isinstance(right, (int, float)):
                    return left / right
                raise ValueError("Division by a variable is not MILP-linearizable")
        raise ValueError(f"Unsupported linear expression node: {type(node).__name__}")

    def _extract_col_name(self, node, name_to_col):
        if isinstance(node, ast.Name) and node.id in name_to_col:
            return name_to_col[node.id]
        return None

    def _comparison_to_pyomo(self, node, model, row_idx, encoders, name_to_col):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are not supported; split them into atomic constraints")

        left, op, right = self._comparison_parts(node, model, row_idx, encoders, name_to_col)
        eps = 1e-9
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.GtE):
            return left >= right
        if isinstance(op, ast.Lt):
            return left <= right - eps
        if isinstance(op, ast.Gt):
            return left >= right + eps
        if isinstance(op, ast.Eq):
            return left == right
        raise ValueError("Unsupported comparison operator for MILP")

    def _comparison_parts(self, node, model, row_idx, encoders, name_to_col):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Expected one atomic comparison")

        left_node, right_node = node.left, node.comparators[0]
        left_col = self._extract_col_name(left_node, name_to_col)
        right_col = self._extract_col_name(right_node, name_to_col)

        if isinstance(right_node, ast.Constant) and left_col:
            right = self._label_to_code(left_col, right_node.value, encoders)
        else:
            right = self._linear_expr_from_ast(right_node, model, row_idx, encoders, name_to_col)

        if isinstance(left_node, ast.Constant) and right_col:
            left = self._label_to_code(right_col, left_node.value, encoders)
        else:
            left = self._linear_expr_from_ast(left_node, model, row_idx, encoders, name_to_col)

        return left, node.ops[0], right

    def _new_binary(self, model, attr_name):
        if not hasattr(model, attr_name):
            setattr(model, attr_name, pyo.VarList(domain=pyo.Binary))
        return getattr(model, attr_name).add()

    def _big_m(self, model, row_idx, cols=None):
        vals = []
        for col in cols or []:
            try:
                lb = model.x[row_idx, col].lb
                ub = model.x[row_idx, col].ub
                if lb is not None and ub is not None:
                    vals.append(abs(float(ub) - float(lb)) + 10.0)
            except Exception:
                pass
        return max(vals + [1e6])

    def _cols_in_ast(self, node, name_to_col):
        cols = []
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id in name_to_col:
                col = name_to_col[child.id]
                if col not in cols:
                    cols.append(col)
        return cols

    def _antecedent_indicator(self, node, model, row_idx, encoders, name_to_col):
        if not isinstance(node, ast.Compare):
            raise ValueError("implies antecedent must be one atomic comparison")
        left, op, right = self._comparison_parts(node, model, row_idx, encoders, name_to_col)
        cols = self._cols_in_ast(node, name_to_col)
        m_val = self._big_m(model, row_idx, cols)
        eps = 1e-6
        y = self._new_binary(model, "implies_bin")
        constraints = []

        # y == 1 iff antecedent is true, within a small epsilon for strict split.
        if isinstance(op, ast.Eq):
            side = self._new_binary(model, "implies_side_bin")
            constraints.extend([
                left - right <= m_val * (1 - y),
                right - left <= m_val * (1 - y),
                left - right >= eps - m_val * (y + side),
                right - left >= eps - m_val * (y + 1 - side),
            ])
        elif isinstance(op, ast.LtE):
            constraints.extend([
                left - right <= m_val * (1 - y),
                left - right >= eps - m_val * y,
            ])
        elif isinstance(op, ast.Lt):
            constraints.extend([
                left - right <= -eps + m_val * (1 - y),
                left - right >= -m_val * y,
            ])
        elif isinstance(op, ast.GtE):
            constraints.extend([
                right - left <= m_val * (1 - y),
                right - left >= eps - m_val * y,
            ])
        elif isinstance(op, ast.Gt):
            constraints.extend([
                right - left <= -eps + m_val * (1 - y),
                right - left >= -m_val * y,
            ])
        else:
            raise ValueError("Unsupported antecedent operator in implies")

        return y, constraints

    def _relax_comparison_when_inactive(self, node, active_bin, model, row_idx, encoders, name_to_col):
        left, op, right = self._comparison_parts(node, model, row_idx, encoders, name_to_col)
        m_val = self._big_m(model, row_idx, self._cols_in_ast(node, name_to_col))
        eps = 1e-9
        if isinstance(op, ast.LtE):
            return [left <= right + m_val * (1 - active_bin)]
        if isinstance(op, ast.Lt):
            return [left <= right - eps + m_val * (1 - active_bin)]
        if isinstance(op, ast.GtE):
            return [left >= right - m_val * (1 - active_bin)]
        if isinstance(op, ast.Gt):
            return [left >= right + eps - m_val * (1 - active_bin)]
        if isinstance(op, ast.Eq):
            return [
                left <= right + m_val * (1 - active_bin),
                left >= right - m_val * (1 - active_bin),
            ]
        raise ValueError("Unsupported consequent operator in implies")

    def _relax_isclose_when_inactive(self, call_node, active_bin, model, row_idx, encoders, name_to_col):
        if len(call_node.args) < 2:
            raise ValueError("isclose(left, right) expects at least two arguments")
        left = self._linear_expr_from_ast(call_node.args[0], model, row_idx, encoders, name_to_col)
        right = self._linear_expr_from_ast(call_node.args[1], model, row_idx, encoders, name_to_col)
        m_val = self._big_m(model, row_idx, self._cols_in_ast(call_node, name_to_col))
        return [
            left <= right + m_val * (1 - active_bin),
            left >= right - m_val * (1 - active_bin),
        ]

    def _implies_constraints(self, call_node, model, row_idx, encoders, name_to_col):
        if len(call_node.args) != 2:
            raise ValueError("implies(antecedent, consequent) expects exactly two arguments")
        active, constraints = self._antecedent_indicator(call_node.args[0], model, row_idx, encoders, name_to_col)
        consequent = call_node.args[1]
        if isinstance(consequent, ast.Compare):
            constraints.extend(self._relax_comparison_when_inactive(consequent, active, model, row_idx, encoders, name_to_col))
            return constraints
        if isinstance(consequent, ast.Call) and isinstance(consequent.func, ast.Name) and consequent.func.id == "isclose":
            constraints.extend(self._relax_isclose_when_inactive(consequent, active, model, row_idx, encoders, name_to_col))
            return constraints
        raise ValueError("implies consequent must be an atomic comparison or isclose(...)")

    def _membership_constraints(self, call_node, model, row_idx, encoders, name_to_col):
        if len(call_node.args) != 2:
            raise ValueError("isin(series, values) expects exactly two arguments")
        col = self._extract_col_name(call_node.args[0], name_to_col)
        if not col:
            raise ValueError("isin first argument must be a column")
        values_node = call_node.args[1]
        if not isinstance(values_node, (ast.List, ast.Tuple)):
            raise ValueError("isin second argument must be a literal list")
        codes = [self._label_to_code(col, elt.value, encoders) for elt in values_node.elts if isinstance(elt, ast.Constant)]
        numeric_codes = sorted({int(v) for v in codes if isinstance(v, (int, np.integer)) or str(v).lstrip("-").isdigit()})
        if not numeric_codes:
            return []
        if numeric_codes == list(range(min(numeric_codes), max(numeric_codes) + 1)):
            return [model.x[row_idx, col] >= min(numeric_codes), model.x[row_idx, col] <= max(numeric_codes)]
        selectors = [self._new_binary(model, "membership_bin") for _ in numeric_codes]
        return [
            sum(selectors) == 1,
            model.x[row_idx, col] == sum(float(code) * y for code, y in zip(numeric_codes, selectors)),
        ]

    def _not_both_positive_constraints(self, call_node, model, row_idx, encoders, name_to_col):
        if len(call_node.args) != 2:
            raise ValueError("not_both_positive(left, right) expects two columns")
        left_col = self._extract_col_name(call_node.args[0], name_to_col)
        right_col = self._extract_col_name(call_node.args[1], name_to_col)
        if not left_col or not right_col:
            raise ValueError("not_both_positive currently requires column arguments")
        if not hasattr(model, "_mutex_counter"):
            model._mutex_counter = 0
            model.mutex_bin = pyo.VarList(domain=pyo.Binary)
        model._mutex_counter += 1
        y = model.mutex_bin.add()
        left_ub = model.x[row_idx, left_col].ub or 1e6
        right_ub = model.x[row_idx, right_col].ub or 1e6
        return [
            model.x[row_idx, left_col] <= float(left_ub) * y,
            model.x[row_idx, right_col] <= float(right_ub) * (1 - y),
        ]

    def _parse_ast_constraint(self, node, model, row_idx, encoders, name_to_col):
        if isinstance(node, ast.Expression):
            return self._parse_ast_constraint(node.body, model, row_idx, encoders, name_to_col)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return (
                self._parse_ast_constraint(node.left, model, row_idx, encoders, name_to_col)
                + self._parse_ast_constraint(node.right, model, row_idx, encoders, name_to_col)
            )
        if isinstance(node, ast.Compare):
            return [self._comparison_to_pyomo(node, model, row_idx, encoders, name_to_col)]
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else None
            if fn == "is_integer":
                return []
            if fn == "isclose":
                if len(node.args) < 2:
                    raise ValueError("isclose(left, right) expects at least two arguments")
                left = self._linear_expr_from_ast(node.args[0], model, row_idx, encoders, name_to_col)
                right = self._linear_expr_from_ast(node.args[1], model, row_idx, encoders, name_to_col)
                return [left == right]
            if fn == "isin":
                return self._membership_constraints(node, model, row_idx, encoders, name_to_col)
            if fn == "not_both_positive":
                return self._not_both_positive_constraints(node, model, row_idx, encoders, name_to_col)
            if fn == "implies":
                return self._implies_constraints(node, model, row_idx, encoders, name_to_col)
        raise ValueError(f"Unsupported constraint syntax for MILP: {type(node).__name__}")

    def _parse_formula_to_pyomo_indexed(self, formula, model, row_idx, encoders):
        if formula is None or str(formula).strip() == "":
            return []
        prepared, name_to_col = self._prepare_formula_ast(formula)
        try:
            tree = ast.parse(prepared, mode="eval")
            return self._parse_ast_constraint(tree, model, row_idx, encoders, name_to_col)
        except Exception as e:
            print(f"MILP parse error: {formula} | normalized={prepared} | {e}")
            return []

    def run(self):
        start_time = time.time()
        print(f"[Phase 5] Alignment: {self.data_name}")
        
        df = pd.read_csv(self.csv_path)
        with open(self.constraints_path, 'r') as f: constraints = json.load(f)
        with open(self.metadata_path, 'r') as f: metadata = json.load(f)
        with open(self.weights_path, 'r') as f: bucket_strategies = json.load(f)

        buckets = self._load_exclusive_buckets()
        
        df_encoded, encoders = self._encode_categoricals(df, metadata)
        
        global batch_cols_placeholder
        batch_cols_placeholder = df_encoded.columns.tolist()

        print(f"Checking {len(constraints)} constraints")
        for idx, c in enumerate(constraints):
            try:
                test_model = pyo.ConcreteModel()
                test_model.x = pyo.Var([0], batch_cols_placeholder, domain=pyo.Reals)
                self._parse_formula_to_pyomo_indexed(self._formula_for_milp(c), test_model, 0, encoders)
            except Exception as e:
                print(f"Constraint {idx} failed: {e}")

        solver = None
        try:
            solver = SolverFactory('appsi_highs')
            if solver.available():
                print("Solver: HiGHS")
            else:
                solver = None
        except Exception:
            solver = None
        
        if solver is None:
            try:
                solver = SolverFactory('glpk')
                if solver.available(exception_flag=False):
                    print("Solver: GLPK")
                else:
                    raise RuntimeError(
                        "No MILP solver available. Install highspy or GLPK."
                    )
            except Exception as e:
                raise RuntimeError(f"Solver initialization failed: {e}")

        total_rows = len(df_encoded)
        trial_count = self._get_trial_count(bucket_strategies)
        trial_outputs = []

        for trial_idx in range(trial_count):
            print(f"Trial {trial_idx + 1}/{trial_count}")
            aligned_df = df_encoded.copy()
            success_rows = 0

            if buckets is not None:
                bucket_keys = list(buckets.keys())
                print(f"Buckets: {len(bucket_keys)}")

                for b_i, bucket_key in enumerate(bucket_keys, start=1):
                    row_indices = buckets.get(bucket_key, [])
                    if not row_indices:
                        continue

                    weights = self._get_bucket_weights(bucket_strategies, bucket_key, trial_idx=trial_idx)
                    if weights:
                        print(
                            f"Bucket {b_i}/{len(bucket_keys)}: "
                            f"{len(row_indices)} rows, {len(weights)} weighted columns"
                        )
                    else:
                        print(
                            f"Bucket {b_i}/{len(bucket_keys)}: "
                            f"{len(row_indices)} rows, default weights"
                        )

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

            else:
                print("Using all rows")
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

            final_df = aligned_df.copy()
            for col in final_df.columns:
                m_type = str(metadata.get(col, {}).get('type', '')).lower()
                if m_type == 'integer' or col in encoders:
                    final_df[col] = final_df[col].round().astype(int)
                if col in encoders:
                    final_df[col] = final_df[col].map(encoders[col])

            trial_output = self.syn_path / f"aligned_data_trial_{trial_idx}.csv"
            final_df.to_csv(trial_output, index=False)
            trial_outputs.append(str(trial_output))
            print(f"Trial {trial_idx + 1} complete: {success_rows}/{total_rows}")

        output_path = self.syn_path / "aligned_data.csv"
        if trial_outputs:
            pd.read_csv(trial_outputs[0]).to_csv(output_path, index=False)
        elapsed = time.time() - start_time
        print(f"[Phase 5] Complete: {len(trial_outputs)} candidates")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataname', type=str, default='abalone')
    args = parser.parse_args()
    LCATSPhase5(data_name=args.dataname).run()
