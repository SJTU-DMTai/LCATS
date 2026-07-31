import os
import re
import json
import asyncio
import subprocess
import shutil
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage 
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Model configuration
API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("LCATS_LLM_MODEL", "deepseek/deepseek-v3.2")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


class LCATSPhase6:
    def __init__(self, data_name):
        if not API_KEY:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set."
            )
        self.data_name = data_name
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
        self.data_dir = self.base_root / "synthetic" / data_name
        self.meta_dir = self.base_root / "data" / data_name
        self.constraints_path = self.meta_dir / "constraints.json"
        self.verify_script_path = self.meta_dir / "verify_script.py"
        self.real_data_path = self._resolve_real_data_path()
        self.feedback_path = self.data_dir / "reflexion_feedback.json"
        self.memory_path = self.data_dir / "memory_buffer.txt"

        self.theta_trace_path = self.data_dir / "theta_trace.json"

        self.task_type = self._get_task_type() 
        self.impacted_cols = self._load_constraints_cols()

        self.model_client = OpenAIChatCompletionClient(
            model=MODEL_NAME, api_key=API_KEY, base_url=BASE_URL,
            model_info={"vision": False, "function_calling": True, "json_output": True, "structured_output": True, "family": "unknown"},
            timeout=120.0
        )
        self.agent = AssistantAgent("Reflexion_Expert", model_client=self.model_client)

    def _get_task_type(self):
        with open(self.meta_dir / "info.json", 'r') as f:
            return json.load(f).get('task_type', 'classification')

    def _resolve_real_data_path(self):
        candidates = [
            self.meta_dir / f"{self.data_name}.csv",
            self.meta_dir / "train.csv",
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"No real data CSV found in {self.meta_dir}")

    def _load_constraints_cols(self):
        if not self.constraints_path.exists():
            return []
        with open(self.constraints_path, 'r') as f:
            return list({col for c in json.load(f) for col in c.get('cols', [])})

    def _load_constraints_meta(self):
        if not self.constraints_path.exists():
            return []
        with open(self.constraints_path, 'r') as f:
            obj = json.load(f)
        return obj if isinstance(obj, list) else []

    def _load_last_theta(self):
        if not self.theta_trace_path.exists():
            return None
        try:
            trace = json.load(open(self.theta_trace_path, "r"))
            if isinstance(trace, list) and len(trace) > 0:
                return trace[-1].get("trials", trace[-1].get("theta", None))
        except:
            pass
        return None

    def _get_iter_idx(self):
        if self.feedback_path.exists():
            try:
                with open(self.feedback_path, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict) and "iter" in obj:
                    return int(obj["iter"]) + 1
            except:
                pass
        if self.memory_path.exists():
            try:
                txt = open(self.memory_path, "r", encoding="utf-8").read()
                return txt.count("---") + 1
            except:
                pass
        return 1

    def _audit_hard_constraints(self, df):
        """Load the generated verifier and return violation rates."""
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

    def _ks_distance(self, a, b):
        a = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
        b = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
        if len(a) == 0 or len(b) == 0:
            return 0.0
        values = np.sort(np.unique(np.concatenate([a, b])))
        cdf_a = np.searchsorted(np.sort(a), values, side="right") / len(a)
        cdf_b = np.searchsorted(np.sort(b), values, side="right") / len(b)
        return float(np.max(np.abs(cdf_a - cdf_b)))

    def _tv_distance(self, a, b):
        pa = a.astype(str).value_counts(normalize=True)
        pb = b.astype(str).value_counts(normalize=True)
        cats = sorted(set(pa.index) | set(pb.index))
        return float(0.5 * sum(abs(float(pa.get(c, 0.0)) - float(pb.get(c, 0.0))) for c in cats))

    def _audit_marginal_deviation(self, df_real, df_algn):
        """
        Paper Eq.(14): column-level feedback F_j = Dist(P_j^t, P_j^real).
        Numerical columns use empirical KS distance; categorical columns use TV distance.
        """
        deviations = {}
        cols = [c for c in df_algn.columns if c in df_real.columns]
        for col in cols:
            if pd.api.types.is_numeric_dtype(df_real[col]) and pd.api.types.is_numeric_dtype(df_algn[col]):
                deviations[col] = round(self._ks_distance(df_algn[col], df_real[col]), 6)
            else:
                deviations[col] = round(self._tv_distance(df_algn[col], df_real[col]), 6)

        if not deviations:
            return {}
        lo, hi = min(deviations.values()), max(deviations.values())
        if hi > lo:
            return {c: round((v - lo) / (hi - lo), 6) for c, v in deviations.items()}
        return {c: 0.0 for c in deviations}

    def run_eval_all(self, data_path, namespace):
        subprocess.run(
            [
                sys.executable,
                "eval/eval_density.py",
                "--dataname",
                self.data_name,
                "--model",
                namespace,
                "--path",
                data_path,
            ],
            cwd=self.base_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        
        shape_df = pd.read_csv(self.base_root / f"eval/density/{self.data_name}/{namespace}/shape.csv", index_col=0)
        if 'Score' in shape_df.columns:
            shape_score = shape_df['Score'].mean()
        elif 'Quality Score' in shape_df.columns:
            shape_score = shape_df['Quality Score'].mean()
        else:
            numeric_cols = shape_df.select_dtypes(include=[np.number]).columns
            shape_score = shape_df[numeric_cols[0]].mean() if len(numeric_cols) > 0 else 0.0
            print(f"Shape score column fallback: {numeric_cols[0] if len(numeric_cols) > 0 else 'default'}")
        
        trend_df = pd.read_csv(self.base_root / f"eval/density/{self.data_name}/{namespace}/trend.csv", index_col=0)
        if 'Score' in trend_df.columns:
            trend_score = trend_df['Score'].mean()
        elif 'Quality Score' in trend_df.columns:
            trend_score = trend_df['Quality Score'].mean()
        else:
            numeric_cols = trend_df.select_dtypes(include=[np.number]).columns
            trend_score = trend_df[numeric_cols[0]].mean() if len(numeric_cols) > 0 else 0.0
            print(f"Trend score column fallback: {numeric_cols[0] if len(numeric_cols) > 0 else 'default'}")

        proc = subprocess.Popen([sys.executable, "eval/eval_quality.py", "--dataname", self.data_name, "--model", namespace, "--path", data_path], 
                                cwd=self.base_root, stdout=subprocess.PIPE, text=True)
        stdout, _ = proc.communicate()
        alpha = float(re.search(r"alpha precision:\s*([\d.]+)", stdout).group(1))
        beta = float(re.search(r"beta recall:\s*([\d.]+)", stdout).group(1))

        subprocess.run(
            [
                sys.executable,
                "eval/eval_mle.py",
                "--dataname",
                self.data_name,
                "--model",
                namespace,
                "--path",
                data_path,
            ],
            cwd=self.base_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        mle_file = self.base_root / f"eval/mle/{self.data_name}/{namespace}.json"
        with open(mle_file, 'r') as f:
            mle_data = json.load(f)
            section = mle_data.get('best_rmse_scores', {}) if self.task_type == 'regression' else mle_data.get('best_acc_scores', {})
            if not section:
                raise RuntimeError(f"Utility evaluator returned no model scores: {mle_file}")
            metric_name = 'RMSE' if self.task_type == 'regression' else 'accuracy'
            scored_models = [
                (name, float(values[metric_name]))
                for name, values in section.items()
                if metric_name in values
            ]
            if not scored_models:
                raise RuntimeError(f"Utility result has no {metric_name} values: {mle_file}")
            if self.task_type == 'regression':
                _, mle_val = min(scored_models, key=lambda item: item[1])
            else:
                _, mle_val = max(scored_models, key=lambda item: item[1])

        return {
            "alpha": alpha, "beta": beta, "mle": mle_val,
            "shapes": shape_score, "trends": trend_score
        }

    async def generate_feedback_f(self, baseline, current, diffs, marginal_deviation):
        history_context = ""
        if self.memory_path.exists():
            with open(self.memory_path, 'r', encoding='utf-8') as f:
                history_context = f"\nPrevious iterations:\n{f.read()}\n"

        prompt = f"""
        ### ROLE: LCATS System Reflexion Expert
        ### TASK: Audit alignment for **{self.task_type}**.
        
        ### 1. PERFORMANCE DELTA (Current - Baseline)
        {json.dumps(diffs, indent=2)}

        ### 2. COLUMN-LEVEL MARGINAL DISTRIBUTION DEVIATION F
        *Numerical columns use KS distance; categorical columns use total variation distance. Values are normalized to [0, 1].*
        {json.dumps(marginal_deviation, indent=2)}

        ### 3. ACTIONABLE FEEDBACK
        Focus on columns with high marginal deviation because they indicate distributional distortion after repair.
        Suggest 'weight_multipliers' (e.g., 2.5 or 10.0) to protect these columns from excessive modification in the next iteration.
        Return ONLY a JSON object:
        {{
            "diagnosis": "Analysis of Fidelity vs Constraint trade-off.",
            "weight_adjustments": {{ "column_name": multiplier }},
            "strategic_advice": "Advice for next iteration's weight reasoning."
        }}
        """
        msg = TextMessage(content=prompt, source="user")
        response = await self.agent.on_messages([msg], None)
        return response.chat_message.content

    def _build_constraint_rates_and_worst(self, violations_algn_by_desc, constraints_meta, topk=8):
        rates = {}
        if isinstance(violations_algn_by_desc, dict) and "error" in violations_algn_by_desc:
            return {}, []

        for i, c in enumerate(constraints_meta):
            desc = c.get("desc", f"C_{i}")
            rates[f"C_{i}"] = float(violations_algn_by_desc.get(desc, 0.0))

        worst = sorted([(cid, r) for cid, r in rates.items() if r > 0.0], key=lambda x: x[1], reverse=True)
        worst_ids = [cid for cid, _ in worst[:topk]]
        return rates, worst_ids

    def _build_focus_columns(self, marginal_deviation, constraints_meta, worst_constraints, topk_disp=10):
        items = sorted(marginal_deviation.items(), key=lambda x: x[1], reverse=True)
        top_cols = [c for c, v in items[:topk_disp] if v > 0.0]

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

        seen = set()
        out = []
        for c in top_cols + worst_cols:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:30]

    def _compute_score(self, diffs, constraint_rates, marginal_deviation):
        diff_sum = float(sum(float(v) for v in diffs.values()))
        vio_pen = float(sum(float(v) for v in constraint_rates.values())) if constraint_rates else 0.0
        dist_pen = float(np.mean(list(marginal_deviation.values()))) if marginal_deviation else 0.0

        score = diff_sum - 2.0 * vio_pen - 0.5 * dist_pen
        return round(float(score), 6)

    def _candidate_paths(self):
        trial_paths = sorted(self.data_dir.glob("aligned_data_trial_*.csv"))
        if trial_paths:
            return trial_paths
        fallback = self.data_dir / "aligned_data.csv"
        return [fallback] if fallback.exists() else []

    def _json_safe(self, obj):
        if isinstance(obj, dict):
            return {str(k): self._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._json_safe(v) for v in obj]
        if isinstance(obj, tuple):
            return [self._json_safe(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    def _metric_improvements(self, baseline, current):
        diffs = {
            "alpha": round(current['alpha'] - baseline['alpha'], 6),
            "beta": round(current['beta'] - baseline['beta'], 6),
            "shapes": round(current['shapes'] - baseline['shapes'], 6),
            "trends": round(current['trends'] - baseline['trends'], 6),
        }
        diffs["utility"] = round(
            baseline['mle'] - current['mle'] if self.task_type == 'regression'
            else current['mle'] - baseline['mle'],
            6
        )
        return diffs

    def _select_best_candidate(self, baseline):
        candidates = []
        for idx, path in enumerate(self._candidate_paths()):
            namespace = f"tabsyn_aligned_trial_{idx}"
            metrics = self.run_eval_all(str(path), namespace)
            improvements = self._metric_improvements(baseline, metrics)
            candidates.append({
                "trial_id": idx,
                "path": str(path),
                "namespace": namespace,
                "metrics": metrics,
                "improvements": improvements,
            })

        if not candidates:
            raise FileNotFoundError(f"No aligned candidate CSV found in {self.data_dir}")

        metric_keys = ["alpha", "beta", "shapes", "trends", "utility"]
        for key in metric_keys:
            vals = [c["improvements"][key] for c in candidates]
            lo, hi = min(vals), max(vals)
            for c in candidates:
                if hi > lo:
                    norm = (c["improvements"][key] - lo) / (hi - lo)
                else:
                    norm = 1.0 if c["improvements"][key] >= 0 else 0.0
                c.setdefault("normalized_improvements", {})[key] = round(float(norm), 6)

        for c in candidates:
            c["diagnostic_score"] = round(float(sum(c["normalized_improvements"].values())), 6)

        best = max(candidates, key=lambda x: x["diagnostic_score"])
        shutil.copyfile(best["path"], self.data_dir / "aligned_data.csv")
        return best, candidates

    async def run_reflexion_loop(self):
        baseline = self.run_eval_all(str(self.data_dir / "tabsyn.csv"), "tabsyn_original")
        selected, candidate_evaluations = self._select_best_candidate(baseline)
        current = selected["metrics"]
        
        df_real = pd.read_csv(self.real_data_path)
        df_algn = pd.read_csv(self.data_dir / "aligned_data.csv")

        violations_algn = self._audit_hard_constraints(df_algn)
        if "error" in violations_algn:
            raise RuntimeError(f"Constraint audit failed: {violations_algn['error']}")

        diffs = {
            "alpha": round(current['alpha'] - baseline['alpha'], 4),
            "beta": round(current['beta'] - baseline['beta'], 4),
            "shapes": round(current['shapes'] - baseline['shapes'], 4),
            "trends": round(current['trends'] - baseline['trends'], 4),
        }
        diffs["utility"] = round(
            baseline['mle'] - current['mle']
            if self.task_type == 'regression'
            else current['mle'] - baseline['mle'],
            4,
        )

        marginal_deviation = self._audit_marginal_deviation(df_real, df_algn)

        constraints_meta = self._load_constraints_meta()
        constraint_rates, worst_constraints = self._build_constraint_rates_and_worst(
            violations_algn_by_desc=violations_algn,
            constraints_meta=constraints_meta,
            topk=8
        )
        focus_columns = self._build_focus_columns(
            marginal_deviation=marginal_deviation,
            constraints_meta=constraints_meta,
            worst_constraints=worst_constraints,
            topk_disp=10
        )
        last_theta = self._load_last_theta()
        iter_idx = self._get_iter_idx()
        score = self._compute_score(diffs=diffs, constraint_rates=constraint_rates, marginal_deviation=marginal_deviation)
        constraint_satisfaction = [
            {
                "id": f"C_{i}",
                "description": constraint.get("desc", f"C_{i}"),
                "satisfaction_rate": round(
                    1.0 - float(violations_algn.get(constraint.get("desc", f"C_{i}"), 0.0)),
                    6,
                ),
            }
            for i, constraint in enumerate(constraints_meta)
        ]

        output_payload = {
            "metrics": {
                "alpha": round(float(current["alpha"]), 4),
                "beta": round(float(current["beta"]), 4),
                "shapes": round(float(current["shapes"]), 4),
                "trends": round(float(current["trends"]), 4),
                "utility": round(float(current["mle"]), 4),
            },
            "diffs": diffs,
            "constraint_satisfaction": constraint_satisfaction,
            "column_marginal_deviation": marginal_deviation,
            "feedback_signal_F": marginal_deviation,
            "advice": "",
            "selected_candidate": {
                "trial_id": selected["trial_id"],
                "path": selected["path"],
                "diagnostic_score": selected["diagnostic_score"],
                "normalized_improvements": selected.get("normalized_improvements", {}),
                "raw_improvements": selected.get("improvements", {})
            },
            "candidate_evaluations": candidate_evaluations,

            "iter": iter_idx,
            "score": score,
            "global_deltas": diffs,
            "constraint_violation_rates": constraint_rates,
            "column_distribution_deviation": marginal_deviation,
            "worst_constraints": worst_constraints,
            "focus_columns": focus_columns,
            "last_theta": last_theta
        }
        output_payload = self._json_safe(output_payload)

        if all(v >= 0 for v in diffs.values()):
            with open(self.feedback_path, 'w') as f:
                json.dump(output_payload, f, indent=4, ensure_ascii=False)
            return True

        print("[Feedback] Generating")
        feedback = await self.generate_feedback_f(baseline, current, diffs, marginal_deviation)
        output_payload["advice"] = feedback
        
        with open(self.feedback_path, 'w') as f:
            json.dump(output_payload, f, indent=4, ensure_ascii=False)
            
        with open(self.memory_path, 'a', encoding='utf-8') as f:
            f.write(
                f"\nDeltas: {json.dumps(diffs)}"
                f"\nDistribution feedback: {json.dumps(marginal_deviation)}"
                f"\nFeedback: {feedback}\n---"
            )
            
        return False

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="LCATS Phase 6: Reflexion & Evaluation")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    phase6 = LCATSPhase6(data_name=args.dataname) 
    await phase6.run_reflexion_loop()

if __name__ == "__main__":
    asyncio.run(main())
