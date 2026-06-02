# import pandas as pd
# import json
# import asyncio
# import time
# from pathlib import Path

# # 导入核心消息类
# from autogen_agentchat.messages import TextMessage
# from autogen_agentchat.agents import AssistantAgent
# from autogen_ext.models.openai import OpenAIChatCompletionClient

# # --- 核心配置 ---
# API_KEY = "[YOUR API KET]"
# MODEL_NAME = "deepseek/deepseek-v3.2"
# BASE_URL = "https://openrouter.ai/api/v1"

# class STARPhase1:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         self.base_path = Path(f"/root/autodl-tmp/LCATS/data/{data_name}")
#         self.csv_path = self.base_path / f"{data_name}.csv"
#         self.info_json_path = self.base_path / "info.json"
#         self.stats_path = self.base_path / "usage_stats.json" 
        
#         self.model_client = OpenAIChatCompletionClient(
#             model=MODEL_NAME,
#             api_key=API_KEY,
#             base_url=BASE_URL,
#             model_info={
#                 "vision": False,
#                 "function_calling": True,
#                 "json_output": True,
#                 "family": "unknown"
#             },
#             timeout=60.0
#         )
#         self.agent = AssistantAgent("KDA_Agent", model_client=self.model_client)

#     async def run(self):
#         start_time = time.time()
#         print(f"🚀 [STAR] Phase 1 Discovery with {MODEL_NAME} for {self.data_name}...")

#         if not self.csv_path.exists():
#             print(f"❌ 找不到 CSV 文件: {self.csv_path}")
#             return

#         with open(self.info_json_path, 'r') as f:
#             info_data = json.load(f)
        
#         sample_df = pd.read_csv(self.csv_path, nrows=10)
        
#         # --- 改进点 1: 润色 Prompt (仅修改 Task 3 的返回格式要求) ---
#         prompt_content = f"""
#         Execute a systematic Logic & Structure Audit on the '{self.data_name}' dataset to identify ROBUST, EXECUTABLE hard constraints.
        
#         ### 1. INPUT CONTEXT
#         - Headers: {sample_df.columns.tolist()}
#         - Numerical Indices: {info_data.get('num_col_idx')}
#         - Categorical Indices: {info_data.get('cat_col_idx')}
#         - Data Sample (Top 10 rows):
#         {sample_df.to_string()}

#         ### 2. CONSTRAINT DISCOVERY TAXONOMY
#         Scan the headers and sample data to identify the following 7 types of relationships:
        
#         1. **Identity Mappings**: Columns that are different representations of the same info (e.g., Text label vs. Numeric ID).
#         2. **Algebraic Equalities/Sums**: One column being the sum, difference, or product of others (e.g., Total = A + B). **Fallback Strategy**: If headers suggest a "Total" or "Whole", propose BOTH strict equality (A = sum) and robust inequalities (e.g., A >= sum - 1e-9) as separate candidate constraints.
#         3. **Relational Ordering**: Strict hierarchies between columns (e.g., Max_Val >= Avg_Val >= Min_Val; Start_Date <= End_Date).
#         4. **Conditional Implication**: If Col_A has value 'X', then Col_B MUST have value 'Y'.
#         5. **Mutual Exclusivity**: Pairs of columns that cannot both be non-zero (e.g., Gain vs. Loss).
#         6. **Aggregation Rules**: Groups of columns that must sum to a constant (e.g., One-Hot sets or Probabilities summing to 1.0).
#         7. **Domain Bounds**: Strict physical limits (e.g., Age must be >= 18) and type guards (e.g., 'Count' must be a non-negative Integer).

#         ### 3. GUIDELINES
#         - **Header Semantics**: Use column names to infer logic. If names suggest a relationship (e.g., 'Gross' and 'Net'), verify it against the sample. **Semantic Guessing**: Do not hesitate to propose multiple candidate forms (equalities and inequalities) for the same columns; the validation stage will filter out incorrect ones.
#         - **Precision**: For all mathematical equalities, use `np.isclose(..., rtol=1e-5, atol=1e-8)` in the code.
#         - **Inclusivity**: Capture both multi-column logic and critical single-column bounds. Do not ignore range constraints if they represent hard physical limits.
#         - **Boolean Logic (CRITICAL)**: In the 'verify' function, each result MUST be a Boolean Series where **True means VIOLATED** and **False means SATISFIED**. 
#         - **Summation Fallback**: If a total doesn't exactly equal the sum of its parts, propose a robust inequality (e.g., `df['Total'] >= df['A'] + df['B'] - 1e-9`) instead of dropping the constraint.
#         - **Integer Type Guard**: Identify columns that MUST be Integers (e.g., Age, Years, Counts). **Rule**: If a column's name implies a count or age, or if 100% of the sample values are integers, you MUST define its type as 'Integer' in metadata and use `res.append(df[col] % 1 != 0)` in verify logic.

#         ### 4. OUTPUT FORMAT (Strict JSON)
#         Return ONLY a JSON object:
#         {{
#           "column_metadata": {{ "col": {{"type": "continuous|categorical|integer", "range": [min, max]}} }},
#           "constraints": [ 
#             {{ "desc": "Human readable description", "formula": "Mathematical representation", "type": "mapping|algebraic|logic|bound", "cols": ["col_A", "col_B"] }} 
#           ],
#           "validation_code": "import pandas as pd\\nimport numpy as np\\ndef verify(df):\\n    res = []\\n    # Each res.append must result in a Boolean Series where True = VIOLATED.\\n    # Example: res.append(~(df['Total'] >= df['A'] + df['B'] - 1e-9))\\n    return res"
#         }}
#         """
#         msg = TextMessage(content=prompt_content, source="user")
        
#         try:
#             print(f"📡 Requesting OpenRouter...")
#             response = await self.agent.on_messages([msg], None)
            
#             raw_text = response.chat_message.content
#             print(f"--- RAW RESPONSE START ---\n{raw_text}\n--- RAW RESPONSE END ---") # 新加这一行
#             clean_json = raw_text.strip().replace("```json", "").replace("```", "")
#             result = json.loads(clean_json)
#             print("✅ LLM Discovery successful.")

#             print("🧪 Running validation script on full dataset...")
#             full_df = pd.read_csv(self.csv_path)
            
#             namespace = {"pd": pd, "np": __import__('numpy')}
#             exec(result['validation_code'], namespace)
            
#             # --- 核心修改点：处理返回的 Series 清单并计算总违例数 ---
#             raw_masks = namespace['verify'](full_df)
#             violation_results = [m.sum() for m in raw_masks] # 将清单转换为总数进行验证
            
#             # --- 改进点 2: 动态过滤并重构脚本 ---
#             valid_constraints = []
#             cbg_list = []
#             kept_indices = []

#             for i, count in enumerate(violation_results):
#                 violation_rate = count / len(full_df)
#                 if violation_rate < 0.01:
#                     cons = result['constraints'][i]
#                     valid_constraints.append(cons)
#                     cbg_list.append({"constraint": cons['desc'], "involved_columns": cons['cols']})
#                     kept_indices.append(i)
#                     print(f"   ✔️  Kept: {cons['desc']}")
#                 else:
#                     print(f"   ❌ Dropped: {result['constraints'][i]['desc']} (Violation rate: {violation_rate:.4f})")

#             # 重构 verify_script.py，仅保留 Kept 的行
#             final_script = self._reconstruct_script(result['validation_code'], kept_indices)

#             # 5. 持久化存储
#             duration = time.time() - start_time
#             tokens = {"in": 0, "out": 0}
#             if hasattr(response, 'models_usage') and response.models_usage:
#                 tokens["in"] = response.models_usage.prompt_tokens
#                 tokens["out"] = response.models_usage.completion_tokens

#             self._save_files(result['column_metadata'], valid_constraints, cbg_list, final_script, duration, tokens)
            
#             print(f"\n--- Phase 1 Summary ---")
#             print(f"Dataset: {self.data_name} | Valid Constraints: {len(valid_constraints)}")
#             print(f"Results saved to: {self.base_path}")

#         except Exception as e:
#             print(f"💥 Error in Phase 1: {str(e)}")

#     def _reconstruct_script(self, original_code, kept_indices):
#         """
#         解析原始代码，提取 res.append 行，仅保留通过验证的行。
#         """
#         lines = original_code.split('\n')
#         new_lines = []
#         append_count = 0
        
#         for line in lines:
#             if 'res.append' in line:
#                 if append_count in kept_indices:
#                     new_lines.append(line)
#                 append_count += 1
#             else:
#                 new_lines.append(line)
        
#         return '\n'.join(new_lines)

#     def _save_files(self, meta, cons, cbg, script, duration, tokens):
#         with open(self.base_path / "metadata.json", "w") as f: json.dump(meta, f, indent=4)
#         with open(self.base_path / "constraints.json", "w") as f: json.dump(cons, f, indent=4)
#         with open(self.base_path / "cbg_list.json", "w") as f: json.dump(cbg, f, indent=4)
#         with open(self.base_path / "verify_script.py", "w") as f: f.write(script)
        
#         stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
#         if self.stats_path.exists():
#             try:
#                 with open(self.stats_path, "r") as f: stats = json.load(f)
#             except: pass
        
#         stats["total_time"] += duration
#         stats["total_prompt_tokens"] += tokens["in"]
#         stats["total_completion_tokens"] += tokens["out"]
#         if "Phase 1" not in stats["phases_completed"]:
#             stats["phases_completed"].append("Phase 1")
            
#         with open(self.stats_path, "w") as f: json.dump(stats, f, indent=4)

# if __name__ == "__main__":
#     import argparse
    
#     # 1. 设置命令行参数解析
#     parser = argparse.ArgumentParser(description="STAR Phase 1: Constraint Discovery")
#     parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
#     args = parser.parse_args()

#     # 2. 将解析到的 args.dataname 传给类构造函数
#     kda = STARPhase1(data_name=args.dataname)
    
#     # 3. 运行
#     asyncio.run(kda.run())

# import pandas as pd
# import numpy as np
# import json
# import asyncio
# import time
# from pathlib import Path
# import re

# # 导入核心消息类
# from autogen_agentchat.messages import TextMessage
# from autogen_agentchat.agents import AssistantAgent
# from autogen_ext.models.openai import OpenAIChatCompletionClient

# # --- 核心配置 ---
# API_KEY = "[YOUR API KET]"
# MODEL_NAME = "deepseek/deepseek-v3.2"
# BASE_URL = "https://openrouter.ai/api/v1"


# class STARPhase1:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         self.base_path = Path(f"/root/autodl-tmp/LCATS/data/{data_name}")
#         self.csv_path = self.base_path / f"{data_name}.csv"
#         self.info_json_path = self.base_path / "info.json"
#         self.stats_path = self.base_path / "usage_stats.json"

#         self.model_client = OpenAIChatCompletionClient(
#             model=MODEL_NAME,
#             api_key=API_KEY,
#             base_url=BASE_URL,
#             model_info={
#                 "vision": False,
#                 "function_calling": True,
#                 "json_output": True,
#                 "family": "unknown"
#             },
#             timeout=60.0
#         )
#         self.agent = AssistantAgent("KDA_Agent", model_client=self.model_client)

#     # ✅【新增】统一将 Unicode 数学符号归一化成 ASCII，避免 Phase5 parser 直接炸
#     def _replace_unicode_math_symbols(self, s: str) -> str:
#         if s is None:
#             return s
#         s = str(s)

#         uni_map = {
#             "≤": "<=",
#             "≥": ">=",
#             "≠": "!=",
#             "＝": "=",       # 全角等号
#             "∧": " AND ",
#             "∨": " OR ",
#             "¬": " ~ ",
#             "∈": " IN ",     # 仅符号替换；语义支持后续再做
#             "ℤ": " ZINT ",   # 仅符号替换；语义支持后续再做
#             "≡": " == ",
#             "，": ",",
#             "（": "(",
#             "）": ")",
#         }
#         for k, v in uni_map.items():
#             s = s.replace(k, v)

#         return s

#     # ✅【修复】formula 可以做轻微空白清理，但不要动换行（避免影响 code）
#     def _normalize_formula_ascii(self, s: str) -> str:
#         s = self._replace_unicode_math_symbols(s)
#         if s is None:
#             return s
#         # 只压缩空格/Tab，不压缩换行
#         s = re.sub(r"[ \t]+", " ", s).strip()
#         return s

#     # ✅【新增】对 LLM 输出做兜底清洗：constraints 里的 formula + validation_code 一起归一化
#     def _sanitize_llm_output(self, result: dict) -> dict:
#         if not isinstance(result, dict):
#             return result

#         # 1) constraints formula 归一化（不会破坏结构）
#         cons = result.get("constraints", [])
#         if isinstance(cons, list):
#             new_cons = []
#             for c in cons:
#                 if not isinstance(c, dict):
#                     continue
#                 c2 = dict(c)
#                 if "formula" in c2:
#                     c2["formula"] = self._normalize_formula_ascii(c2["formula"])
#                 new_cons.append(c2)
#             result["constraints"] = new_cons

#         # 2) validation_code：只替换 Unicode 符号，不压扁换行/缩进
#         if "validation_code" in result and isinstance(result["validation_code"], str):
#             result["validation_code"] = self._replace_unicode_math_symbols(result["validation_code"])

#         # 3) type 字段统一小写（不改 schema）
#         meta = result.get("column_metadata", {})
#         if isinstance(meta, dict):
#             for col, m in meta.items():
#                 if isinstance(m, dict) and "type" in m and isinstance(m["type"], str):
#                     m["type"] = m["type"].lower()

#         return result

#     # ✅【新增】从 full_df 修正 metadata 的 range（以及可选的 integer 类型）
#     def _refine_metadata_with_full_data(self, full_df: pd.DataFrame, llm_meta: dict):
#         """
#         目标：
#         - 对所有数值列，用 full_df 的全量 min/max 覆盖 llm_meta[col]["range"]
#         - 如果某列在 full_df 上全部为整数值（允许 1.0 这种浮点表现），且不是 categorical，则把 type 纠正为 'integer'
#         - 非数值列保持原样（不改变 schema，避免影响后续）
#         """
#         refined = dict(llm_meta) if isinstance(llm_meta, dict) else {}

#         for col in full_df.columns:
#             meta = refined.get(col, {})
#             m_type = str(meta.get("type", "")).lower()

#             s = full_df[col]
#             if pd.api.types.is_numeric_dtype(s):
#                 s2 = s.dropna()
#                 if not s2.empty:
#                     mn = float(np.min(s2.values))
#                     mx = float(np.max(s2.values))
#                     meta["range"] = [mn, mx]

#                     # 保守型整数识别：全量数据均为整数值 -> integer
#                     if m_type != "categorical":
#                         is_all_int = np.all(np.isclose(s2.values, np.round(s2.values), rtol=0.0, atol=1e-9))
#                         if is_all_int:
#                             meta["type"] = "integer"

#             refined[col] = meta if isinstance(meta, dict) else {"type": "continuous"}

#         return refined

#     async def run(self):
#         start_time = time.time()
#         print(f"🚀 [STAR] Phase 1 Discovery with {MODEL_NAME} for {self.data_name}...")

#         if not self.csv_path.exists():
#             print(f"❌ 找不到 CSV 文件: {self.csv_path}")
#             return

#         with open(self.info_json_path, 'r') as f:
#             info_data = json.load(f)

#         sample_df = pd.read_csv(self.csv_path, nrows=10)

#         # ✅【修改】Prompt 加一条“ASCII-only formula”硬约束（其余不动）
#         prompt_content = f"""
#         Execute a systematic Logic & Structure Audit on the '{self.data_name}' dataset to identify ROBUST, EXECUTABLE hard constraints.

#         ### 1. INPUT CONTEXT
#         - Headers: {sample_df.columns.tolist()}
#         - Numerical Indices: {info_data.get('num_col_idx')}
#         - Categorical Indices: {info_data.get('cat_col_idx')}
#         - Data Sample (Top 10 rows):
#         {sample_df.to_string()}

#         ### 2. CONSTRAINT DISCOVERY TAXONOMY
#         Scan the headers and sample data to identify the following 7 types of relationships:

#         1. **Identity Mappings**: Columns that are different representations of the same info (e.g., Text label vs. Numeric ID).
#         2. **Algebraic Equalities/Sums**: One column being the sum, difference, or product of others (e.g., Total = A + B). **Fallback Strategy**: If headers suggest a "Total" or "Whole", propose BOTH strict equality (A = sum) and robust inequalities (e.g., A >= sum - 1e-9) as separate candidate constraints.
#         3. **Relational Ordering**: Strict hierarchies between columns (e.g., Max_Val >= Avg_Val >= Min_Val; Start_Date <= End_Date).
#         4. **Conditional Implication**: If Col_A has value 'X', then Col_B MUST have value 'Y'.
#         5. **Mutual Exclusivity**: Pairs of columns that cannot both be non-zero (e.g., Gain vs. Loss).
#         6. **Aggregation Rules**: Groups of columns that must sum to a constant (e.g., One-Hot sets or Probabilities summing to 1.0).
#         7. **Domain Bounds**: Strict physical limits (e.g., Age must be >= 18) and type guards (e.g., 'Count' must be a non-negative Integer).

#         ### 3. GUIDELINES
#         - **Header Semantics**: Use column names to infer logic. If names suggest a relationship (e.g., 'Gross' and 'Net'), verify it against the sample. **Semantic Guessing**: Do not hesitate to propose multiple candidate forms (equalities and inequalities) for the same columns; the validation stage will filter out incorrect ones.
#         - **Precision**: For all mathematical equalities, use `np.isclose(..., rtol=1e-5, atol=1e-8)` in the code.
#         - **Inclusivity**: Capture both multi-column logic and critical single-column bounds. Do not ignore range constraints if they represent hard physical limits.
#         - **Boolean Logic (CRITICAL)**: In the 'verify' function, each result MUST be a Boolean Series where **True means VIOLATED** and **False means SATISFIED**.
#         - **Summation Fallback**: If a total doesn't exactly equal the sum of its parts, propose a robust inequality (e.g., `df['Total'] >= df['A'] + df['B'] - 1e-9`) instead of dropping the constraint.
#         - **Integer Type Guard**: Identify columns that MUST be Integers (e.g., Age, Years, Counts). **Rule**: If a column's name implies a count or age, or if 100% of the sample values are integers, you MUST define its type as 'Integer' in metadata and use `res.append(df[col] % 1 != 0)` in verify logic.
#         - ✅ **ASCII-ONLY FORMULA (CRITICAL)**: In `constraints[*].formula`, you MUST use ONLY ASCII operators valid in Python:
#           use <= >= == != + - * / and boolean operators & | ~ .
#           DO NOT use Unicode math symbols like ≤ ≥ ∈ ∧ ∨ ℤ ≡, and DO NOT use LaTeX.

#         ### 4. OUTPUT FORMAT (Strict JSON)
#         Return ONLY a JSON object:
#         {{
#           "column_metadata": {{ "col": {{"type": "continuous|categorical|integer", "range": [min, max]}} }},
#           "constraints": [
#             {{ "desc": "Human readable description", "formula": "Mathematical representation", "type": "mapping|algebraic|logic|bound", "cols": ["col_A", "col_B"] }}
#           ],
#           "validation_code": "import pandas as pd\\nimport numpy as np\\ndef verify(df):\\n    res = []\\n    # Each res.append must result in a Boolean Series where True = VIOLATED.\\n    # Example: res.append(~(df['Total'] >= df['A'] + df['B'] - 1e-9))\\n    return res"
#         }}
#         """
#         msg = TextMessage(content=prompt_content, source="user")

#         try:
#             print(f"📡 Requesting OpenRouter...")
#             response = await self.agent.on_messages([msg], None)

#             raw_text = response.chat_message.content
#             print(f"--- RAW RESPONSE START ---\n{raw_text}\n--- RAW RESPONSE END ---")

#             clean_json = raw_text.strip().replace("```json", "").replace("```", "")

#             # ✅【新增】鲁棒性：若 LLM 在 JSON 外多说话，提取第一个 {...}
#             m = re.search(r"\{.*\}", clean_json, flags=re.DOTALL)
#             if m:
#                 clean_json = m.group(0)

#             result = json.loads(clean_json)

#             # ✅【新增】兜底清洗：把 Unicode 符号转成 ASCII
#             result = self._sanitize_llm_output(result)

#             print("✅ LLM Discovery successful.")

#             print("🧪 Running validation script on full dataset...")
#             full_df = pd.read_csv(self.csv_path)

#             # ✅【已有】在 full_df 上修正 metadata 的 range（以及可选 integer 类型）
#             refined_metadata = self._refine_metadata_with_full_data(full_df, result.get("column_metadata", {}))

#             namespace = {"pd": pd, "np": __import__('numpy')}
#             exec(result['validation_code'], namespace)

#             raw_masks = namespace['verify'](full_df)

#             # ✅【已有】鲁棒性：constraints 数量与 masks 数量可能不一致，需对齐
#             cons_list = result.get("constraints", [])
#             if not isinstance(raw_masks, list):
#                 raise ValueError("verify(df) must return a list of boolean Series.")

#             if len(raw_masks) != len(cons_list):
#                 print(f"⚠️ 警告：verify 返回的规则数({len(raw_masks)}) 与 constraints 数({len(cons_list)}) 不一致，将按最小长度对齐。")
#             L = min(len(raw_masks), len(cons_list))
#             raw_masks = raw_masks[:L]
#             cons_list = cons_list[:L]

#             violation_results = [int(m.sum()) for m in raw_masks]

#             valid_constraints = []
#             cbg_list = []
#             kept_indices = []

#             for i, count in enumerate(violation_results):
#                 violation_rate = count / len(full_df)
#                 if violation_rate < 0.01:
#                     cons = cons_list[i]
#                     valid_constraints.append(cons)
#                     cbg_list.append({"constraint": cons.get('desc', ''), "involved_columns": cons.get('cols', [])})
#                     kept_indices.append(i)
#                     print(f"   ✔️  Kept: {cons.get('desc', '')}")
#                 else:
#                     print(f"   ❌ Dropped: {cons_list[i].get('desc', '')} (Violation rate: {violation_rate:.4f})")

#             final_script = self._reconstruct_script(result['validation_code'], kept_indices)

#             duration = time.time() - start_time
#             tokens = {"in": 0, "out": 0}
#             if hasattr(response, 'models_usage') and response.models_usage:
#                 tokens["in"] = response.models_usage.prompt_tokens
#                 tokens["out"] = response.models_usage.completion_tokens

#             # ✅ metadata 用 refined_metadata；constraints 用 valid_constraints（已 sanitize）
#             self._save_files(refined_metadata, valid_constraints, cbg_list, final_script, duration, tokens)

#             print(f"\n--- Phase 1 Summary ---")
#             print(f"Dataset: {self.data_name} | Valid Constraints: {len(valid_constraints)}")
#             print(f"Results saved to: {self.base_path}")

#         except Exception as e:
#             print(f"💥 Error in Phase 1: {str(e)}")

#     def _reconstruct_script(self, original_code, kept_indices):
#         lines = original_code.split('\n')
#         new_lines = []
#         append_count = 0

#         for line in lines:
#             if 'res.append' in line:
#                 if append_count in kept_indices:
#                     new_lines.append(line)
#                 append_count += 1
#             else:
#                 new_lines.append(line)

#         return '\n'.join(new_lines)

#     def _save_files(self, meta, cons, cbg, script, duration, tokens):
#         with open(self.base_path / "metadata.json", "w") as f:
#             json.dump(meta, f, indent=4)

#         with open(self.base_path / "constraints.json", "w") as f:
#             json.dump(cons, f, indent=4)

#         with open(self.base_path / "cbg_list.json", "w") as f:
#             json.dump(cbg, f, indent=4)

#         with open(self.base_path / "verify_script.py", "w") as f:
#             f.write(script)

#         stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
#         if self.stats_path.exists():
#             try:
#                 with open(self.stats_path, "r") as f:
#                     stats = json.load(f)
#             except:
#                 pass

#         stats["total_time"] += duration
#         stats["total_prompt_tokens"] += tokens["in"]
#         stats["total_completion_tokens"] += tokens["out"]
#         if "Phase 1" not in stats["phases_completed"]:
#             stats["phases_completed"].append("Phase 1")

#         with open(self.stats_path, "w") as f:
#             json.dump(stats, f, indent=4)


# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser(description="STAR Phase 1: Constraint Discovery")
#     parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
#     args = parser.parse_args()

#     kda = STARPhase1(data_name=args.dataname)
#     asyncio.run(kda.run())


import pandas as pd
import numpy as np
import json
import asyncio
import time
from pathlib import Path
import re

# 导入核心消息类
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# --- 核心配置 ---
API_KEY = "[YOUR API KET]"
MODEL_NAME = "deepseek/deepseek-v3.2"
BASE_URL = "https://openrouter.ai/api/v1"


class STARPhase1:
    def __init__(self, data_name="abalone"):
        self.data_name = data_name
        self.base_path = Path(f"/root/autodl-tmp/LCATS/data/{data_name}")
        self.csv_path = self.base_path / f"{data_name}.csv"
        self.info_json_path = self.base_path / "info.json"
        self.stats_path = self.base_path / "usage_stats.json"

        self.model_client = OpenAIChatCompletionClient(
            model=MODEL_NAME,
            api_key=API_KEY,
            base_url=BASE_URL,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown"
            },
            timeout=60.0
        )
        self.agent = AssistantAgent("KDA_Agent", model_client=self.model_client)

    # ✅ 统一将 Unicode 数学符号归一化成 ASCII（避免 Phase5 parser 直接炸）
    def _replace_unicode_math_symbols(self, s: str) -> str:
        if s is None:
            return s
        s = str(s)

        uni_map = {
            "≤": "<=",
            "≥": ">=",
            "≠": "!=",
            "＝": "=",       # 全角等号
            "∧": " AND ",
            "∨": " OR ",
            "¬": " ~ ",
            "∈": " IN ",     # 仅符号替换；语义支持后续再做
            "ℤ": " ZINT ",   # 仅符号替换；语义支持后续再做
            "≡": " == ",
            "，": ",",
            "（": "(",
            "）": ")",
        }
        for k, v in uni_map.items():
            s = s.replace(k, v)

        return s

    # ✅ formula 做轻微空白清理，但不要动换行（避免影响 code）
    def _normalize_formula_ascii(self, s: str) -> str:
        s = self._replace_unicode_math_symbols(s)
        if s is None:
            return s
        s = re.sub(r"[ \t]+", " ", s).strip()
        return s

    # ✅ 对 LLM 输出做兜底清洗：constraints 里的 formula + validation_code 一起归一化
    def _sanitize_llm_output_constraints(self, result: dict) -> dict:
        if not isinstance(result, dict):
            return result

        cons = result.get("constraints", [])
        if isinstance(cons, list):
            new_cons = []
            for c in cons:
                if not isinstance(c, dict):
                    continue
                c2 = dict(c)
                if "formula" in c2:
                    c2["formula"] = self._normalize_formula_ascii(c2["formula"])
                # type 字段统一小写
                if "type" in c2 and isinstance(c2["type"], str):
                    c2["type"] = c2["type"].lower().strip()
                new_cons.append(c2)
            result["constraints"] = new_cons

        meta = result.get("column_metadata", {})
        if isinstance(meta, dict):
            for col, m in meta.items():
                if isinstance(m, dict) and "type" in m and isinstance(m["type"], str):
                    m["type"] = m["type"].lower().strip()

        return result

    def _sanitize_llm_output_code(self, result: dict) -> dict:
        if not isinstance(result, dict):
            return result
        if "validation_code" in result and isinstance(result["validation_code"], str):
            result["validation_code"] = self._replace_unicode_math_symbols(result["validation_code"])
        return result

    # ✅ 从 full_df 修正 metadata 的 range（以及可选的 integer 类型）
    def _refine_metadata_with_full_data(self, full_df: pd.DataFrame, llm_meta: dict):
        refined = dict(llm_meta) if isinstance(llm_meta, dict) else {}

        for col in full_df.columns:
            meta = refined.get(col, {})
            if not isinstance(meta, dict):
                meta = {}

            m_type = str(meta.get("type", "")).lower()

            s = full_df[col]
            if pd.api.types.is_numeric_dtype(s):
                s2 = s.dropna()
                if not s2.empty:
                    mn = float(np.min(s2.values))
                    mx = float(np.max(s2.values))
                    meta["range"] = [mn, mx]

                    # 保守型整数识别：全量数据均为整数值 -> integer
                    if m_type != "categorical":
                        is_all_int = np.all(np.isclose(s2.values, np.round(s2.values), rtol=0.0, atol=1e-9))
                        if is_all_int:
                            meta["type"] = "integer"
                    if "type" not in meta or not meta["type"]:
                        meta["type"] = "continuous"

            refined[col] = meta

        return refined

    # ✅ 解析 JSON：提取第一个 {...} 块
    def _extract_first_json_obj(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        t = text.strip().replace("```json", "").replace("```", "")
        m = re.search(r"\{.*\}", t, flags=re.DOTALL)
        return m.group(0) if m else t

    # ✅ CID 精准重构 verify_script：只保留 keep 的 CID 行
    def _reconstruct_script_by_cid(self, original_code: str, kept_cids: set):
        lines = original_code.splitlines()
        new_lines = []
        cid_pat = re.compile(r"#\s*CID\s*=\s*(\d+)\s*$")

        for line in lines:
            if "res.append" in line:
                m = cid_pat.search(line)
                if m:
                    cid = int(m.group(1))
                    if cid in kept_cids:
                        new_lines.append(line)
                else:
                    # 没 CID 的 res.append 行：默认丢弃（避免 mismatch）
                    continue
            else:
                new_lines.append(line)

        return "\n".join(new_lines) + "\n"

    # ✅ 统计更新（沿用你原逻辑）
    def _update_stats(self, duration, tokens):
        stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
        if self.stats_path.exists():
            try:
                with open(self.stats_path, "r") as f:
                    stats = json.load(f)
            except:
                pass

        stats["total_time"] += duration
        stats["total_prompt_tokens"] += tokens.get("in", 0)
        stats["total_completion_tokens"] += tokens.get("out", 0)
        if "Phase 1" not in stats["phases_completed"]:
            stats["phases_completed"].append("Phase 1")

        with open(self.stats_path, "w") as f:
            json.dump(stats, f, indent=4)

    async def run(self):
        start_time = time.time()
        print(f"🚀 [STAR] Phase 1 Discovery with {MODEL_NAME} for {self.data_name}...")

        if not self.csv_path.exists():
            print(f"❌ 找不到 CSV 文件: {self.csv_path}")
            return

        with open(self.info_json_path, 'r') as f:
            info_data = json.load(f)

        sample_df = pd.read_csv(self.csv_path, nrows=10)

        # ============================================================
        # 1) LLM Call #1: Discover metadata + atomic constraints (NO code)
        #    ✅ 尽量保持你原 prompt 不动，只最小化修改输出格式 & atomic 规则 & id
        # ============================================================
        prompt_constraints = "[YOUR PROMPT]"

        print("📡 [Call #1] Requesting constraints...")
        msg1 = TextMessage(content=prompt_constraints, source="user")
        resp1 = await self.agent.on_messages([msg1], None)
        raw1 = resp1.chat_message.content
        print(f"--- RAW RESPONSE (Call #1) START ---\n{raw1}\n--- RAW RESPONSE (Call #1) END ---")

        json1 = self._extract_first_json_obj(raw1)
        result1 = json.loads(json1)
        result1 = self._sanitize_llm_output_constraints(result1)

        llm_meta = result1.get("column_metadata", {})
        cons_list = result1.get("constraints", [])
        if not isinstance(cons_list, list) or not cons_list:
            raise ValueError("LLM did not return a valid non-empty constraints list.")

        # 强制：每条 constraint 必须有 id（否则补齐）
        for i, c in enumerate(cons_list):
            if not isinstance(c, dict):
                raise ValueError("constraints[*] must be dict.")
            if "id" not in c:
                c["id"] = i
            # 归一化 formula
            if "formula" in c:
                c["formula"] = self._normalize_formula_ascii(c["formula"])

        # ============================================================
        # 2) LLM Call #2: Generate verify code from given constraints (with CID)
        # ============================================================
        # 只提供 constraints（含 id/cols/formula），让它严格一对一生成 res.append，并写 CID 注释
        prompt_verify = "[YOUR PROMPT]"

        print("📡 [Call #2] Requesting verify script...")
        msg2 = TextMessage(content=prompt_verify, source="user")
        resp2 = await self.agent.on_messages([msg2], None)
        raw2 = resp2.chat_message.content
        print(f"--- RAW RESPONSE (Call #2) START ---\n{raw2}\n--- RAW RESPONSE (Call #2) END ---")

        json2 = self._extract_first_json_obj(raw2)
        result2 = json.loads(json2)
        result2 = self._sanitize_llm_output_code(result2)

        if "validation_code" not in result2 or not isinstance(result2["validation_code"], str):
            raise ValueError("LLM did not return validation_code in Call #2.")

        validation_code = result2["validation_code"]

        # ============================================================
        # 3) Validate on full dataset; print keep/drop; THEN save filtered outputs
        # ============================================================
        print("🧪 Running validation script on full dataset...")
        full_df = pd.read_csv(self.csv_path)

        # ✅ 用全量数据修正 metadata range / integer
        refined_metadata = self._refine_metadata_with_full_data(full_df, llm_meta)

        namespace = {"pd": pd, "np": np}
        exec(validation_code, namespace)

        if "verify" not in namespace or not callable(namespace["verify"]):
            raise ValueError("validation_code must define a callable verify(df).")

        raw_masks = namespace["verify"](full_df)
        if not isinstance(raw_masks, list):
            raise ValueError("verify(df) must return a list of boolean Series.")

        # ✅ CID 对齐：从脚本中解析 CID 顺序，避免顺序/数量 mismatch
        cid_pat = re.compile(r"#\s*CID\s*=\s*(\d+)\s*$")
        code_lines = validation_code.splitlines()
        code_cids = []
        for ln in code_lines:
            if "res.append" in ln:
                m = cid_pat.search(ln)
                if m:
                    code_cids.append(int(m.group(1)))

        cons_ids = [int(c["id"]) for c in cons_list if isinstance(c, dict) and "id" in c]

        if len(raw_masks) != len(code_cids) or len(code_cids) != len(cons_ids):
            print(f"⚠️ 警告：verify 返回规则数={len(raw_masks)} | code CID 行数={len(code_cids)} | constraints 数={len(cons_ids)}")
            # 这里不“强行裁剪”，因为裁剪会再次引入错配
            # 直接报错更安全：你宁可知道哪里不一致
            raise ValueError("Mismatch between constraints count, CID-annotated res.append lines, and verify() outputs.")

        # 建立 id -> constraint dict
        id_to_cons = {int(c["id"]): c for c in cons_list}

        kept_cids = set()
        kept_constraints = []
        cbg_list = []

        for idx, cid in enumerate(code_cids):
            mask = raw_masks[idx]
            if not hasattr(mask, "sum"):
                raise ValueError(f"verify output at index {idx} is not a pandas Series.")

            count = int(mask.sum())
            violation_rate = count / len(full_df)

            cons = id_to_cons.get(cid, None)
            desc = cons.get("desc", "") if isinstance(cons, dict) else f"CID={cid}"

            # 你原先策略：violation_rate < 0.01 认为是“硬约束”
            if violation_rate < 0.01:
                print(f"   ✔️  Kept: {desc}")
                kept_cids.add(cid)
                if cons is not None:
                    kept_constraints.append(cons)
                    cbg_list.append({"constraint": desc, "involved_columns": cons.get("cols", [])})
            else:
                print(f"   ❌ Dropped: {desc} (Violation rate: {violation_rate:.4f})")

        # ✅ 重构 verify_script：只保留 keep 的 CID 行
        final_script = self._reconstruct_script_by_cid(validation_code, kept_cids)

        # ============================================================
        # 4) Save files (ONLY AFTER validation)
        # ============================================================
        self._save_files(refined_metadata, kept_constraints, cbg_list, final_script)

        duration = time.time() - start_time
        tokens = {"in": 0, "out": 0}
        # 两次调用的 token 累加（有则加）
        if hasattr(resp1, 'models_usage') and resp1.models_usage:
            tokens["in"] += getattr(resp1.models_usage, "prompt_tokens", 0) or 0
            tokens["out"] += getattr(resp1.models_usage, "completion_tokens", 0) or 0
        if hasattr(resp2, 'models_usage') and resp2.models_usage:
            tokens["in"] += getattr(resp2.models_usage, "prompt_tokens", 0) or 0
            tokens["out"] += getattr(resp2.models_usage, "completion_tokens", 0) or 0

        self._update_stats(duration, tokens)

        print(f"\n--- Phase 1 Summary ---")
        print(f"Dataset: {self.data_name} | Valid Constraints: {len(kept_constraints)}")
        print(f"Results saved to: {self.base_path}")

    def _save_files(self, meta, cons, cbg, script):
        with open(self.base_path / "metadata.json", "w") as f:
            json.dump(meta, f, indent=4)

        with open(self.base_path / "constraints.json", "w") as f:
            json.dump(cons, f, indent=4)

        with open(self.base_path / "cbg_list.json", "w") as f:
            json.dump(cbg, f, indent=4)

        with open(self.base_path / "verify_script.py", "w") as f:
            f.write(script)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="STAR Phase 1: Constraint Discovery")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    kda = STARPhase1(data_name=args.dataname)
    asyncio.run(kda.run())