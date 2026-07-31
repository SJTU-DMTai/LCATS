import json
import asyncio
import os
import time
import argparse
from pathlib import Path
from collections import Counter
import re

# AutoGen components
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Model configuration
API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("LCATS_LLM_MODEL", "deepseek/deepseek-v3.2")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
N_TRIAL = 3

class LCATSPhase4:
    def __init__(self, data_name="abalone"):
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
        project_root = Path(
            os.environ.get("LCATS_ROOT", auto_root)
        ).expanduser().resolve()
        self.base_path = project_root / "data" / data_name
        self.syn_path = project_root / "synthetic" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        
        self.buckets_path = self.base_path / "exclusive_buckets.json"
        self.cbg_path = self.base_path / "cbg_list.json"
        self.uncertainty_path = self.syn_path / "tabsyn_E.json"
        self.constraints_path = self.base_path / "constraints.json"
        self.metadata_path = self.base_path / "metadata.json"
        
        self.feedback_path = self.syn_path / "reflexion_feedback.json"
        self.memory_path = self.syn_path / "memory_buffer.txt"
        self.theta_trace_path = self.syn_path / "theta_trace.json"
        
        self.model_client = OpenAIChatCompletionClient(
            model=MODEL_NAME,
            api_key=API_KEY,
            base_url=BASE_URL,
            model_info={"vision": False, "function_calling": True, "json_output": True, "structured_output": True, "family": "unknown"},
            extra_kwargs={"extra_headers": {"HTTP-Referer": "https://autodl.com", "X-Title": "LCATS"}},
            timeout=60.0
        )
        self.agent = AssistantAgent("ReasonerAgent", model_client=self.model_client)

    def _calculate_degrees(self):
        """Compute column degree from the constraint bipartite graph."""
        with open(self.cbg_path, 'r') as f:
            cbg_list = json.load(f)
        
        all_cols = []
        for item in cbg_list:
            all_cols.extend(item['involved_columns'])
        
        return dict(Counter(all_cols))
    
    def _parse_fingerprint(self, fingerprint: str):
        """
        Parse "(4,)" or "(1, 4, 7)" into integer IDs.
        """
        nums = re.findall(r'\d+', str(fingerprint))
        return [int(x) for x in nums]

    def _get_constraint_specs(self, constraints, indices):
        """
        Select prompt fields for the violated constraint IDs.
        """
        specs = []
        for idx in indices:
            if 0 <= idx < len(constraints):
                c = constraints[idx]
                specs.append({
                    "idx": idx,
                    "type": c.get("type", ""),
                    "desc": c.get("desc", ""),
                    "formula": c.get("formula", ""),
                    "cols": c.get("cols", [])
                })
        return specs

    def _load_all_columns(self):
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r') as f:
                metadata = json.load(f)
            if isinstance(metadata, dict) and metadata:
                return list(metadata.keys())
        with open(self.constraints_path, 'r') as f:
            constraints = json.load(f)
        cols = []
        for c in constraints:
            for col in c.get("cols", []) or []:
                if col not in cols:
                    cols.append(col)
        return cols

    def _build_bucket_column_sets(self, constraints, violated_ids, all_columns):
        involved = set()
        for idx in violated_ids:
            if 0 <= idx < len(constraints):
                involved.update(constraints[idx].get("cols", []) or [])

        neighbors = set()
        for c in constraints:
            cols = set(c.get("cols", []) or [])
            if cols & involved:
                neighbors.update(cols)
        neighbors -= involved
        outer = set(all_columns) - involved - neighbors

        return {
            "I_k": sorted(involved),
            "N_k": sorted(neighbors),
            "O_k": sorted(outer),
        }

    def _normalize_signal(self, values, columns):
        if not isinstance(values, dict):
            return {c: 0.0 for c in columns}
        raw = {}
        for c in columns:
            try:
                raw[c] = float(values.get(c, 0.0))
            except (TypeError, ValueError):
                raw[c] = 0.0
        max_v = max(raw.values()) if raw else 0.0
        min_v = min(raw.values()) if raw else 0.0
        if max_v <= min_v:
            return {c: 0.0 for c in columns}
        return {c: round((v - min_v) / (max_v - min_v), 6) for c, v in raw.items()}

    def _load_iteration_context(self):
        feedback = {"status": "None (first iteration)."}
        memory = "No historical context."
        
        if self.feedback_path.exists():
            with open(self.feedback_path, 'r', encoding='utf-8') as f:
                try:
                    feedback = json.load(f)
                except Exception:
                    feedback = {"raw": f.read()}
        
        if self.memory_path.exists():
            with open(self.memory_path, 'r', encoding='utf-8') as f:
                memory = f.read()
        
        return feedback, memory

    async def run(self):
        start_time = time.time()
        print(f"[Phase 4] Reasoning: {self.data_name}")

        with open(self.buckets_path, 'r') as f:
            buckets = json.load(f)
        with open(self.uncertainty_path, 'r') as f:
            uncertainty_e = json.load(f)
        with open(self.constraints_path, 'r') as f:
            constraints = json.load(f)
        
        degrees_raw = self._calculate_degrees()
        target_columns = self._load_all_columns()
        degrees = self._normalize_signal(degrees_raw, target_columns)
        uncertainty_e = self._normalize_signal(uncertainty_e, target_columns)
        
        feedback_f, memory_buffer = self._load_iteration_context()
        
        bucket_strategies = {}
        total_tokens = {"in": 0, "out": 0}

        for fingerprint, row_indices in buckets.items():
            print(f"Bucket {fingerprint}: {len(row_indices)} rows")
            
            violated_ids = self._parse_fingerprint(fingerprint)
            violated_constraints = self._get_constraint_specs(constraints, violated_ids)
            column_sets = self._build_bucket_column_sets(constraints, violated_ids, target_columns)
            prompt = f"""
            Role: You are the LCATS Optimization Module's weight-generation agent.
            Your job is to propose {N_TRIAL} candidate column-wise repair-weight configurations
            for one violation bucket, following Eq.(8) and Eq.(9) in the paper.
            
            [Input Context]
            1. Bucket Fingerprint: {fingerprint}
            1.1 Violated Constraints (from constraints.json): {json.dumps(violated_constraints)}
            2. All Valid Column Names: {json.dumps(target_columns)}
            3. Bucket Column Sets:
               - I_k direct violated columns: {json.dumps(column_sets["I_k"])}
               - N_k neighbor columns sharing verified constraints with I_k: {json.dumps(column_sets["N_k"])}
               - O_k outer columns: {json.dumps(column_sets["O_k"])}
            4. Column-Degree Signal D normalized to [0,1]: {json.dumps(degrees)}
            5. Uncertainty Signal E normalized to [0,1]: {json.dumps(uncertainty_e)}
            6. Feedback Signal F from Evolution: {json.dumps(feedback_f, ensure_ascii=False)}
            7. Iteration Memory: {memory_buffer}

            [Paper-Aligned Weight Rule]
            For every trial q and every column j:
              w_j = w_base,j + theta_1*D_j + theta_2*E_j + theta_3*S_j + theta_4*F_j
            where S_j is semantic sensitivity in [0,1], inferred by you.

            Base weights must satisfy W_in <= W_nei <= W_out:
              - I_k columns: lower base weights, so the solver can repair directly relevant fields.
              - N_k columns: medium base weights, because changing them may cascade to related constraints.
              - O_k columns: high base weights, to discourage unrelated distributional distortion.

            [Candidate Diversity]
            Produce exactly {N_TRIAL} trials with meaningfully different theta/base-weight choices:
              - one conservative trial protecting high-degree and high-feedback columns,
              - one uncertainty-flexible trial allowing high-E columns to move,
              - one balanced trial.

            [Hard Requirements]
            - Include EVERY column in weights, base_weights, semantic_signal, and theta-derived calculation.
            - Use only the exact names in All Valid Column Names. No numeric indices, no invented columns.
            - Final weights must be floats in [0.1, 20.0].
            - Larger weights mean "do not change this column unless necessary".

            [Output Format - Strict JSON]
            {{
              "bucket": "{fingerprint}",
              "trials": [
                {{
                  "trial_id": 0,
                  "profile": "conservative|uncertainty_flexible|balanced",
                  "theta": {{ "D": 1.0, "E": 0.5, "S": 1.0, "F": 1.0 }},
                  "base_weights": {{ "Col_A": 1.0 }},
                  "semantic_signal": {{ "Col_A": 0.7 }},
                  "weights": {{ "Col_A": 3.2 }},
                  "reasoning": "brief, no hidden chain-of-thought"
                }}
              ]
            }}
            """

            msg = TextMessage(content=prompt, source="user")
            response = await self.agent.on_messages([msg], None)
            
            res_content = response.chat_message.content.strip()
            json_match = re.search(r'\{.*\}', res_content, re.DOTALL)
            raw_strategy = {}
            if json_match:
                try:
                    raw_strategy = json.loads(json_match.group())
                except Exception as e:
                    print(f"Bucket {fingerprint}: invalid JSON, using fallback weights")
            else:
                print(f"Bucket {fingerprint}: no JSON, using fallback weights")

            clean_trials = []
            raw_trials = raw_strategy.get("trials", [])
            if not isinstance(raw_trials, list):
                raw_trials = []

            for q, trial in enumerate(raw_trials[:N_TRIAL]):
                if not isinstance(trial, dict):
                    continue
                weights_in = trial.get("weights", {})
                base_in = trial.get("base_weights", {})
                sem_in = trial.get("semantic_signal", {})
                theta_in = trial.get("theta", {})

                clean_weights = {}
                clean_base = {}
                clean_semantic = {}
                for col in target_columns:
                    try:
                        w = float(weights_in.get(col, 1.0))
                    except (TypeError, ValueError):
                        w = 1.0
                    clean_weights[col] = max(0.1, min(20.0, w))
                    clean_base[col] = float(base_in.get(col, 1.0)) if isinstance(base_in, dict) else 1.0
                    clean_semantic[col] = max(0.0, min(1.0, float(sem_in.get(col, 0.0)))) if isinstance(sem_in, dict) else 0.0

                clean_trials.append({
                    "trial_id": int(trial.get("trial_id", q)),
                    "profile": trial.get("profile", f"trial_{q}"),
                    "theta": {
                        "D": float(theta_in.get("D", 1.0)) if isinstance(theta_in, dict) else 1.0,
                        "E": float(theta_in.get("E", 1.0)) if isinstance(theta_in, dict) else 1.0,
                        "S": float(theta_in.get("S", 1.0)) if isinstance(theta_in, dict) else 1.0,
                        "F": float(theta_in.get("F", 1.0)) if isinstance(theta_in, dict) else 1.0,
                    },
                    "base_weights": clean_base,
                    "semantic_signal": clean_semantic,
                    "weights": clean_weights,
                    "reasoning": trial.get("reasoning", "")
                })

            if not clean_trials:
                default_weights = {col: 1.0 for col in target_columns}
                clean_trials = [{
                    "trial_id": 0,
                    "profile": "fallback",
                    "theta": {"D": 1.0, "E": 1.0, "S": 1.0, "F": 1.0},
                    "base_weights": default_weights,
                    "semantic_signal": {col: 0.0 for col in target_columns},
                    "weights": default_weights,
                    "reasoning": "Fallback because LLM output could not be parsed."
                }]

            bucket_strategies[fingerprint] = {
                "violated_constraints": violated_constraints,
                "column_sets": column_sets,
                "trials": clean_trials,
                "weights": clean_trials[0]["weights"]
            }

            if hasattr(response, 'models_usage'):
                total_tokens["in"] += response.models_usage.prompt_tokens
                total_tokens["out"] += response.models_usage.completion_tokens

        output_path = self.base_path / "bucket_weights.json"
        with open(output_path, 'w') as f:
            json.dump(bucket_strategies, f, indent=4)

        theta_snapshot = []
        for bucket, strategy in bucket_strategies.items():
            for trial in strategy.get("trials", []):
                theta_snapshot.append({
                    "bucket": bucket,
                    "trial_id": trial.get("trial_id"),
                    "profile": trial.get("profile"),
                    "theta": trial.get("theta", {})
                })
        theta_trace = []
        if self.theta_trace_path.exists():
            try:
                with open(self.theta_trace_path, 'r') as f:
                    theta_trace = json.load(f)
            except Exception:
                theta_trace = []
        theta_trace.append({"timestamp": time.time(), "trials": theta_snapshot})
        with open(self.theta_trace_path, 'w') as f:
            json.dump(theta_trace, f, indent=4)

        duration = time.time() - start_time
        self._update_stats(duration, total_tokens)
        
        print("[Phase 4] Complete")

    def _update_stats(self, duration, tokens):
        stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
        if self.stats_path.exists():
            with open(self.stats_path, "r") as f: stats = json.load(f)

        stats["total_time"] += duration
        stats["total_prompt_tokens"] += tokens["in"]
        stats["total_completion_tokens"] += tokens["out"]
        if "Phase 4" not in stats["phases_completed"]: stats["phases_completed"].append("Phase 4")
        with open(self.stats_path, "w") as f: json.dump(stats, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LCATS Phase 4: Reasoner Agent')
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    asyncio.run(LCATSPhase4(data_name=args.dataname).run())
