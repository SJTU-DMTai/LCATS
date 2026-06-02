import os
import re
import json
import asyncio
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage 
from autogen_ext.models.openai import OpenAIChatCompletionClient

# --- 核心配置 ---
API_KEY = "[YOUR API KET]"
MODEL_NAME = "deepseek/deepseek-v3.2"
BASE_URL = "https://openrouter.ai/api/v1"


class STARPhase6:
    def __init__(self, data_name):
        self.data_name = data_name
        self.base_root = Path("/root/autodl-tmp/LCATS")
        self.data_dir = self.base_root / "synthetic" / data_name
        self.meta_dir = self.base_root / "data" / data_name
        self.constraints_path = self.meta_dir / "constraints.json"
        self.verify_script_path = self.meta_dir / "verify_script.py"
        self.feedback_path = self.data_dir / "reflexion_feedback.json"
        self.memory_path = self.data_dir / "memory_buffer.txt"

        # ✅【新增】读取 Phase4 写入的 theta 轨迹
        self.theta_trace_path = self.data_dir / "theta_trace.json"

        self.task_type = self._get_task_type() 
        self.impacted_cols = self._load_constraints_cols()

        # ✅【最小改动】允许环境变量覆盖（不删除原有 API_KEY）
        api_key_eff = os.getenv("OPENROUTER_API_KEY", API_KEY)

        self.model_client = OpenAIChatCompletionClient(
            model=MODEL_NAME, api_key=api_key_eff, base_url=BASE_URL,
            model_info={"vision": False, "function_calling": True, "json_output": True, "family": "unknown"},
            timeout=120.0
        )
        self.agent = AssistantAgent("Reflexion_Expert", model_client=self.model_client)

    def _get_task_type(self):
        with open(self.meta_dir / "info.json", 'r') as f:
            return json.load(f).get('task_type', 'classification')

    def _load_constraints_cols(self):
        if not self.constraints_path.exists():
            return []
        with open(self.constraints_path, 'r') as f:
            return list({col for c in json.load(f) for col in c.get('cols', [])})

    # ✅【新增】读取 constraints meta（用于 C_i 编号、worst constraints、focus columns）
    def _load_constraints_meta(self):
        if not self.constraints_path.exists():
            return []
        with open(self.constraints_path, 'r') as f:
            obj = json.load(f)
        return obj if isinstance(obj, list) else []

    # ✅【新增】读取上一轮 theta（给 Phase4 warm-start；Phase6写回 last_theta）
    def _load_last_theta(self):
        if not self.theta_trace_path.exists():
            return None
        try:
            trace = json.load(open(self.theta_trace_path, "r"))
            if isinstance(trace, list) and len(trace) > 0:
                return trace[-1].get("theta", None)
        except:
            pass
        return None

    # ✅【新增】迭代计数（从 feedback 里读 iter，否则从 memory 里估计）
    def _get_iter_idx(self):
        if self.feedback_path.exists():
            try:
                with open(self.feedback_path, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict) and "iter" in obj:
                    return int(obj["iter"]) + 1
            except:
                pass
        # fallback：用 memory 分隔符估计
        if self.memory_path.exists():
            try:
                txt = open(self.memory_path, "r", encoding="utf-8").read()
                return txt.count("---") + 1
            except:
                pass
        return 1

    def _audit_hard_constraints(self, df):
        """动态加载 verify_script.py 执行审计"""
        if not self.verify_script_path.exists():
            return {"error": "verify_script.py missing"}
        try:
            with open(self.verify_script_path, 'r', encoding='utf-8') as f:
                code = f.read()
            namespace = {"pd": pd, "np": np}
            exec(code, namespace)
            violation_masks = namespace['verify'](df)
            with open(self.constraints_path, 'r') as f:
                constraints_meta = json.load(f)
            return {constraints_meta[i].get('desc', f"C_{i}"): float(mask.mean()) for i, mask in enumerate(violation_masks)}
        except Exception as e:
            return {"error": str(e)}

    def _audit_displacements(self, df_orig, df_algn):
        """
        全能审计器：处理数值、文本、二分类、多分类。
        """
        displacements = {}
        cols = self.impacted_cols if self.impacted_cols else df_orig.columns

        for col in cols:
            if pd.api.types.is_numeric_dtype(df_orig[col]):
                col_range = df_orig[col].max() - df_orig[col].min() + 1e-6
                intensity = (df_algn[col] - df_orig[col]).abs().mean() / col_range
            else:
                intensity = (df_orig[col].astype(str) != df_algn[col].astype(str)).mean()

            displacements[col] = round(float(intensity), 6)
        return displacements

    def run_eval_all(self, data_path, namespace):
        print(f"\n>>> [Eval] 分析分身: {namespace} (Task: {self.task_type})")
        subprocess.run(["/root/miniconda3/envs/synthcity/bin/python", "eval/eval_density.py", "--dataname", self.data_name, "--model", namespace, "--path", data_path], cwd=self.base_root, check=True)
        
        # ✅【修复】正确处理带索引列的CSV文件，添加 index_col=0
        shape_df = pd.read_csv(self.base_root / f"eval/density/{self.data_name}/{namespace}/shape.csv", index_col=0)
        if 'Score' in shape_df.columns:
            shape_score = shape_df['Score'].mean()
        elif 'Quality Score' in shape_df.columns:
            shape_score = shape_df['Quality Score'].mean()
        else:
            numeric_cols = shape_df.select_dtypes(include=[np.number]).columns
            shape_score = shape_df[numeric_cols[0]].mean() if len(numeric_cols) > 0 else 0.0
            print(f"⚠️ shape.csv 中未找到 'Score' 或 'Quality Score' 列，使用 {numeric_cols[0] if len(numeric_cols) > 0 else 'default'}")
        
        # ✅【修复】正确处理带索引列的CSV文件，添加 index_col=0
        trend_df = pd.read_csv(self.base_root / f"eval/density/{self.data_name}/{namespace}/trend.csv", index_col=0)
        if 'Score' in trend_df.columns:
            trend_score = trend_df['Score'].mean()
        elif 'Quality Score' in trend_df.columns:
            trend_score = trend_df['Quality Score'].mean()
        else:
            numeric_cols = trend_df.select_dtypes(include=[np.number]).columns
            trend_score = trend_df[numeric_cols[0]].mean() if len(numeric_cols) > 0 else 0.0
            print(f"⚠️ trend.csv 中未找到 'Score' 或 'Quality Score' 列，使用 {numeric_cols[0] if len(numeric_cols) > 0 else 'default'}")

        proc = subprocess.Popen(["/root/miniconda3/envs/synthcity/bin/python", "eval/eval_quality.py", "--dataname", self.data_name, "--model", namespace, "--path", data_path], 
                                cwd=self.base_root, stdout=subprocess.PIPE, text=True)
        stdout, _ = proc.communicate()
        alpha = float(re.search(r"alpha precision:\s*([\d.]+)", stdout).group(1))
        beta = float(re.search(r"beta recall:\s*([\d.]+)", stdout).group(1))

        subprocess.run(["/root/miniconda3/envs/synthcity/bin/python", "eval/eval_mle.py", "--dataname", self.data_name, "--model", namespace, "--path", data_path], cwd=self.base_root, check=True)
        mle_file = self.base_root / f"eval/mle/{self.data_name}/{namespace}.json"
        with open(mle_file, 'r') as f:
            mle_data = json.load(f)
            section = mle_data.get('best_rmse_scores', {}) if self.task_type == 'regression' else mle_data.get('best_acc_scores', {})
            first_model = list(section.keys())[0] if section else None
            mle_val = section[first_model].get('RMSE', 999) if self.task_type == 'regression' else section[first_model].get('accuracy', 0)

        return {
            "alpha": alpha, "beta": beta, "mle": mle_val,
            "shapes": shape_score, "trends": trend_score
        }

    async def generate_feedback_f(self, baseline, current, diffs, audit_results):
        history_context = ""
        if self.memory_path.exists():
            with open(self.memory_path, 'r', encoding='utf-8') as f:
                history_context = f"\n历史迭代记录:\n{f.read()}\n"

        prompt = "[YOUR PROMPT]"
        msg = TextMessage(content=prompt, source="user")
        response = await self.agent.on_messages([msg], None)
        return response.chat_message.content

    # ✅【新增】把 violations_algn(desc->rate) 转成 C_i->rate，并挑 worst_constraints
    def _build_constraint_rates_and_worst(self, violations_algn_by_desc, constraints_meta, topk=8):
        rates = {}
        # 兼容 error 情况
        if isinstance(violations_algn_by_desc, dict) and "error" in violations_algn_by_desc:
            return {}, []

        for i, c in enumerate(constraints_meta):
            desc = c.get("desc", f"C_{i}")
            rates[f"C_{i}"] = float(violations_algn_by_desc.get(desc, 0.0))

        # worst: 按 after 违约率降序，过滤 0
        worst = sorted([(cid, r) for cid, r in rates.items() if r > 0.0], key=lambda x: x[1], reverse=True)
        worst_ids = [cid for cid, _ in worst[:topk]]
        return rates, worst_ids

    # ✅【新增】focus_columns：由位移 topK + worst_constraints 相关列联合得到
    def _build_focus_columns(self, displacements, constraints_meta, worst_constraints, topk_disp=10):
        # top displacement cols
        items = sorted(displacements.items(), key=lambda x: x[1], reverse=True)
        top_cols = [c for c, v in items[:topk_disp] if v > 0.0]

        # worst constraints -> cols
        worst_cols = []
        for cid in worst_constraints:
            try:
                idx = int(cid.replace("C_", ""))
                if 0 <= idx < len(constraints_meta):
                    for col in constraints_meta[idx].get("cols", []) or []:
                        if isinstance(col, str) and col not in worst_cols:
                            worst_cols.append(col)
            except:
                pass

        # union
        seen = set()
        out = []
        for c in top_cols + worst_cols:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:30]

    # ✅【新增】单标量 score（越大越好），用于 Phase4 调 θ
    def _compute_score(self, diffs, constraint_rates, displacements):
        # diff 越大越好；违约率与位移强度作为惩罚项
        diff_sum = float(sum(float(v) for v in diffs.values()))
        vio_pen = float(sum(float(v) for v in constraint_rates.values())) if constraint_rates else 0.0
        disp_pen = float(np.mean(list(displacements.values()))) if displacements else 0.0

        # 系数尽量保守（不改变你原 stop 逻辑，只提供一个有用标量）
        score = diff_sum - 2.0 * vio_pen - 0.5 * disp_pen
        return round(float(score), 6)

    async def run_reflexion_loop(self):
        baseline = self.run_eval_all(str(self.data_dir / "tabsyn.csv"), "tabsyn_original")
        current = self.run_eval_all(str(self.data_dir / "aligned_data.csv"), "tabsyn_aligned")
        
        # 加载数据进行逻辑审计
        df_orig = pd.read_csv(self.data_dir / "tabsyn.csv")
        df_algn = pd.read_csv(self.data_dir / "aligned_data.csv")

        # 执行硬约束审计
        print("\n🧪 [Audit] 正在执行全量硬约束检验...")
        violations_orig = self._audit_hard_constraints(df_orig)
        violations_algn = self._audit_hard_constraints(df_algn)

        # 先计算 diffs（必须在使用之前定义）
        diffs = {
            "alpha": round(current['alpha'] - baseline['alpha'], 4),
            "beta": round(current['beta'] - baseline['beta'], 4),
            "shapes": round(current['shapes'] - baseline['shapes'], 4),
            "trends": round(current['trends'] - baseline['trends'], 4),
        }
        diffs["mle_imp"] = round(baseline['mle'] - current['mle'] if self.task_type == 'regression' else current['mle'] - baseline['mle'], 4)

        # --- 核心修改：增加终端可视化输出 ---
        print("\n" + "="*80)
        print(f"📊 [STAR] Final Quality Audit: {self.data_name}")
        print("="*80)
        
        print(f"\n🎯 核心质量指标:")
        print(f"   α (Alpha Precision): {current['alpha']:.4f} (Baseline: {baseline['alpha']:.4f}, Δ: {diffs['alpha']:+.4f})")
        print(f"   β (Beta Recall):     {current['beta']:.4f} (Baseline: {baseline['beta']:.4f}, Δ: {diffs['beta']:+.4f})")
        print(f"   Shapes Score:        {current['shapes']:.4f} (Baseline: {baseline['shapes']:.4f}, Δ: {diffs['shapes']:+.4f})")
        print(f"   Trends Score:        {current['trends']:.4f} (Baseline: {baseline['trends']:.4f}, Δ: {diffs['trends']:+.4f})")
        if self.task_type == 'regression':
            print(f"   MLE (RMSE):          {current['mle']:.4f} (Baseline: {baseline['mle']:.4f}, Improvement: {diffs['mle_imp']:+.4f})")
        else:
            print(f"   MLE (Accuracy):      {current['mle']:.4f} (Baseline: {baseline['mle']:.4f}, Improvement: {diffs['mle_imp']:+.4f})")
        
        print(f"\n📋 约束满足率对比:")
        print("-" * 80)
        print(f"{'Constraint Description':<50} | {'Before':<10} | {'After':<10}")
        print("-" * 80)
        for desc, rate_after in violations_algn.items():
            rate_before = violations_orig.get(desc, 0)
            status = "✅" if rate_after == 0 else "⚠️"
            print(f"{status} {desc[:47]:<48} | {rate_before:>9.2%} | {rate_after:>9.2%}")
        print("="*80 + "\n")

        displacements = self._audit_displacements(df_orig, df_algn)

        # ✅【新增】结构化反馈构造：C_i 违约率、worst_constraints、focus_columns、score、last_theta、iter
        constraints_meta = self._load_constraints_meta()
        constraint_rates, worst_constraints = self._build_constraint_rates_and_worst(
            violations_algn_by_desc=violations_algn,
            constraints_meta=constraints_meta,
            topk=8
        )
        focus_columns = self._build_focus_columns(
            displacements=displacements,
            constraints_meta=constraints_meta,
            worst_constraints=worst_constraints,
            topk_disp=10
        )
        last_theta = self._load_last_theta()
        iter_idx = self._get_iter_idx()
        score = self._compute_score(diffs=diffs, constraint_rates=constraint_rates, displacements=displacements)

        output_payload = {
            # ✅ 原有字段：不删减
            "metrics": {k: round(v, 4) for k, v in current.items()},
            "diffs": diffs,
            "audit_displacements": displacements,
            "advice": "",

            # ✅ 新增字段：给 Phase4 用（Optimization-grounded Agent）
            "iter": iter_idx,
            "score": score,
            "global_deltas": diffs,  # diffs 的别名，Phase4 直接读这个也行
            "constraint_violation_rates": constraint_rates,  # C_i -> rate_after
            "column_displacements": displacements,           # audit_displacements 的别名
            "worst_constraints": worst_constraints,
            "focus_columns": focus_columns,
            "last_theta": last_theta
        }

        # ✅ 保留你原有停止逻辑（不改行为）
        if all(v >= 0 for v in diffs.values()):
            print("\n🎉 表现优异：停止反思。")
            with open(self.feedback_path, 'w') as f:
                json.dump(output_payload, f, indent=4, ensure_ascii=False)
            return True

        print("⚠️ 正在生成硬核反馈信号...")
        feedback = await self.generate_feedback_f(baseline, current, diffs, displacements)
        output_payload["advice"] = feedback
        
        with open(self.feedback_path, 'w') as f:
            json.dump(output_payload, f, indent=4, ensure_ascii=False)
            
        with open(self.memory_path, 'a', encoding='utf-8') as f:
            f.write(f"\n差异: {json.dumps(diffs)}\n位移: {json.dumps(displacements)}\n反馈: {feedback}\n---")
            
        return False

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="STAR Phase 6: Reflexion & Evaluation")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    phase6 = STARPhase6(data_name=args.dataname) 
    await phase6.run_reflexion_loop()

if __name__ == "__main__":
    asyncio.run(main())
