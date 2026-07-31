import pandas as pd
import numpy as np
import ast
import json
import asyncio
import os
import time
from pathlib import Path
import re

# Agent message types
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Model configuration
API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("LCATS_LLM_MODEL", "deepseek/deepseek-v3.2")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MAX_DISCOVERY_ROUNDS = 3


class LCATSPhase1:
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
                "structured_output": True,
                "family": "unknown"
            },
            timeout=60.0
        )
        self.agent = AssistantAgent("KDA_Agent", model_client=self.model_client)

    def _replace_unicode_math_symbols(self, s: str) -> str:
        if s is None:
            return s
        s = str(s)

        uni_map = {
            "≤": "<=",
            "≥": ">=",
            "≠": "!=",
            "＝": "=",       # Full-width equals sign
            "∧": " AND ",
            "∨": " OR ",
            "¬": " ~ ",
            "∈": " IN ",     # Symbol normalization only
            "ℤ": " ZINT ",   # Symbol normalization only
            "≡": " == ",
            "，": ",",
            "（": "(",
            "）": ")",
        }
        for k, v in uni_map.items():
            s = s.replace(k, v)

        return s

    def _normalize_formula_ascii(self, s: str) -> str:
        s = self._replace_unicode_math_symbols(s)
        if s is None:
            return s
        s = re.sub(r"[ \t]+", " ", s).strip()
        return s

    def _canonicalize_formula(self, formula: str) -> str:
        """Rewrite only unambiguous LLM deviations into the LCATS DSL."""
        formula = self._normalize_formula_ascii(formula)
        if not formula:
            raise ValueError("empty formula")

        try:
            node = ast.parse(formula, mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"invalid syntax: {exc.msg}") from exc

        # C["x"] == v1 or C["x"] == v2 -> isin(C["x"], [v1, v2])
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, ast.Or):
                raise ValueError("native 'and' is unsupported")
            subject = None
            values = []
            for term in node.values:
                if (
                    not isinstance(term, ast.Compare)
                    or len(term.ops) != 1
                    or not isinstance(term.ops[0], ast.Eq)
                    or len(term.comparators) != 1
                    or not isinstance(term.comparators[0], ast.Constant)
                ):
                    raise ValueError(
                        "native 'or' is only accepted for same-column equality membership"
                    )
                if subject is None:
                    subject = term.left
                elif ast.dump(subject, include_attributes=False) != ast.dump(
                    term.left, include_attributes=False
                ):
                    raise ValueError(
                        "native 'or' must compare the same column in every branch"
                    )
                values.append(term.comparators[0])
            node = ast.Call(
                func=ast.Name(id="isin", ctx=ast.Load()),
                args=[subject, ast.List(elts=values, ctx=ast.Load())],
                keywords=[],
            )

        # C["x"] == int(C["x"]) -> is_integer(C["x"])
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Eq)
            and len(node.comparators) == 1
        ):
            left = node.left
            right = node.comparators[0]
            if (
                isinstance(right, ast.Call)
                and isinstance(right.func, ast.Name)
                and right.func.id == "int"
                and len(right.args) == 1
                and not right.keywords
                and ast.dump(left, include_attributes=False)
                == ast.dump(right.args[0], include_attributes=False)
            ):
                node = ast.Call(
                    func=ast.Name(id="is_integer", ctx=ast.Load()),
                    args=[left],
                    keywords=[],
                )

        return self._normalize_formula_ascii(
            ast.unparse(ast.fix_missing_locations(node))
        )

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
                    try:
                        c2["formula"] = self._canonicalize_formula(c2["formula"])
                    except ValueError as exc:
                        c2["formula"] = self._normalize_formula_ascii(c2["formula"])
                        c2["_formula_error"] = str(exc)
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

                    if m_type != "categorical":
                        is_all_int = np.all(np.isclose(s2.values, np.round(s2.values), rtol=0.0, atol=1e-9))
                        if is_all_int:
                            meta["type"] = "integer"
                    if "type" not in meta or not meta["type"]:
                        meta["type"] = "continuous"

            refined[col] = meta

        return refined

    def _extract_constraint_result(self, text: str) -> dict:
        """
        Recover the last complete constraint JSON object from an LLM response.

        Models sometimes emit an invalid draft and then a corrected JSON block.
        A greedy ``{.*}`` regex merges both blocks and makes valid corrections
        unparseable, so scan every object start with JSONDecoder instead.
        """
        if not isinstance(text, str):
            raise ValueError("LLM response is not text")

        decoder = json.JSONDecoder()
        candidates = []
        for start, char in enumerate(text):
            if char != "{":
                continue
            try:
                obj, end = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                continue
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("constraints"), list)
                and (
                    "column_metadata" not in obj
                    or isinstance(obj.get("column_metadata"), dict)
                )
            ):
                candidates.append((start + end, obj))

        if not candidates:
            raise ValueError(
                "LLM response contains no complete JSON object with a constraints list"
            )
        return max(candidates, key=lambda item: item[0])[1]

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
                    continue
            else:
                new_lines.append(line)

        return "\n".join(new_lines) + "\n"

    def _build_validation_script(self, constraints):
        """
        Build verify_script.py locally from structured constraints.

        Contract used by downstream phases:
        - constraints[*].formula is a VALIDITY predicate, not a violation mask.
        - verify(df) returns list[pd.Series], where True means VIOLATED.
        - Each res.append line keeps CID=<id> so Phase 1 can filter exactly.
        """
        safe_constraints = []
        for i, c in enumerate(constraints):
            c2 = dict(c)
            c2["id"] = int(c2.get("id", i))
            c2["formula"] = self._normalize_formula_ascii(c2.get("formula", ""))
            c2["polarity"] = "valid"
            safe_constraints.append(c2)

        constraints_literal = json.dumps(safe_constraints, ensure_ascii=False, indent=4)
        body = []
        for c in safe_constraints:
            formula = json.dumps(c["formula"], ensure_ascii=False)
            cid = int(c["id"])
            body.append(f"    res.append(pd.Series(~_eval_valid({formula}, df), index=df.index))  # CID={cid}")

        return (
            f"""import ast
import pandas as pd
import numpy as np

CONSTRAINTS = {constraints_literal}

class _ColumnAccessor:
    def __init__(self, df):
        self._df = df

    def __getitem__(self, key):
        return self._df[key]

def isclose(left, right, rtol=1e-5, atol=1e-8):
    idx = getattr(left, "index", getattr(right, "index", None))
    return pd.Series(np.isclose(left, right, rtol=rtol, atol=atol), index=idx)

def isin(series, values):
    return series.isin(values)

def is_integer(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.Series(np.isclose(numeric, np.round(numeric), rtol=0.0, atol=1e-9), index=series.index)

def not_both_positive(left, right):
    return (left <= 0) | (right <= 0)

def implies(antecedent, consequent):
    return (~antecedent.astype(bool)) | consequent.astype(bool)

def _validate_ast(node):
    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare,
        ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Subscript,
        ast.Attribute, ast.Call, ast.keyword,
        ast.BitAnd, ast.BitOr, ast.Invert,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.USub,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    )
    allowed_calls = {{"isclose", "isin", "is_integer", "not_both_positive", "implies"}}
    for child in ast.walk(node):
        if not isinstance(child, allowed_nodes):
            raise ValueError(f"Unsupported syntax in constraint formula: {{type(child).__name__}}")
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                if child.func.id not in allowed_calls:
                    raise ValueError(f"Unsupported function call: {{child.func.id}}")
            elif isinstance(child.func, ast.Attribute):
                if child.func.attr != "isin":
                    raise ValueError(f"Unsupported method call: {{child.func.attr}}")
            else:
                raise ValueError("Unsupported call target in constraint formula")

def _as_bool_series(value, index):
    if isinstance(value, pd.Series):
        out = value.reindex(index)
    elif isinstance(value, np.ndarray):
        out = pd.Series(value, index=index)
    else:
        out = pd.Series(bool(value), index=index)
    if out.isna().any():
        out = out.fillna(False)
    return out.astype(bool)

def _eval_valid(formula, df):
    env = {{
        "C": _ColumnAccessor(df),
        "np": np,
        "pd": pd,
        "isclose": isclose,
        "isin": isin,
        "is_integer": is_integer,
        "not_both_positive": not_both_positive,
        "implies": implies,
    }}
    for col in df.columns:
        if isinstance(col, str) and col.isidentifier() and col not in env:
            env[col] = df[col]
    tree = ast.parse(str(formula), mode="eval")
    _validate_ast(tree)
    value = eval(compile(tree, "<constraint>", "eval"), {{"__builtins__": {{}}}}, env)
    return _as_bool_series(value, df.index)

def verify(df):
    res = []
{chr(10).join(body)}
    return res
"""
        )

    def _constraint_key(self, c):
        cols = tuple(sorted(c.get("cols", []) or []))
        formula = self._normalize_formula_ascii(c.get("formula", ""))
        return (formula, cols, str(c.get("type", "")).lower())

    def _build_discovery_prompt(self, sample_df, info_data, verified_constraints, rejected_constraints, round_idx):
        verified_summary = [
            {"desc": c.get("desc", ""), "formula": c.get("formula", ""), "type": c.get("type", ""), "cols": c.get("cols", [])}
            for c in verified_constraints[-20:]
        ]
        rejected_summary = [
            {"desc": c.get("desc", ""), "formula": c.get("formula", ""), "reason": c.get("reason", "")}
            for c in rejected_constraints[-20:]
        ]
        return f"""
        Execute round {round_idx + 1}/{MAX_DISCOVERY_ROUNDS} of the LCATS Analysis Module for the '{self.data_name}' dataset.
        Discover candidate deterministic integrity constraints following ONLY the primitive templates in Table 1.

        ### 1. INPUT CONTEXT
        - Headers: {sample_df.columns.tolist()}
        - Numerical Indices: {info_data.get('num_col_idx')}
        - Categorical Indices: {info_data.get('cat_col_idx')}
        - Data Sample:
        {sample_df.to_string()}

        ### 2. ALREADY VERIFIED CONSTRAINTS
        Do not repeat these constraints or trivial rewrites of them:
        {json.dumps(verified_summary, ensure_ascii=False, indent=2)}

        ### 3. PREVIOUSLY REJECTED CANDIDATES
        Do not repeat these failed candidates:
        {json.dumps(rejected_summary, ensure_ascii=False, indent=2)}

        ### 4. ALLOWED LCATS TABLE-1 PRIMITIVES AND FORMULA TEMPLATES
        You MUST output every constraint as one of these templates. Do not invent other syntax.

        1. identity_mapping:
           Formula: `C["A"] == C["B"]`
           Use only for equivalent representations of the same value.

        2. algebraic:
           Formula: `isclose(C["Total"], C["A"] + C["B"])`
           Or a linear valid inequality such as `C["Total"] >= C["A"] + C["B"] - 1e-9`.
           Only linear expressions are allowed.

        3. order:
           Formula: `C["A"] <= C["B"]` or `C["A"] >= C["B"]`.

        4. conditional:
           Formula: `implies(C["trigger_col"] == "trigger_value", C["target_col"] == "required_value")`
           Also allowed: numeric consequent such as `implies(C["status"] == "paid", C["balance"] == 0)`.
           Antecedent must be one atomic comparison.
           Consequent must be one atomic comparison or `isclose(...)`.

        5. exclusive:
           Formula: `not_both_positive(C["gain"], C["loss"])`.
           Use only for non-negative numeric columns where simultaneous positive values are impossible.

        6. aggregation:
           Formula: `isclose(C["A"] + C["B"] + C["C"], 1.0)` or another linear sum equality.

        7. domain_bound:
           Formula: `C["age"] >= 18`, `C["age"] <= 120`, `isin(C["region"], ["north", "south"])`, or `is_integer(C["count"])`.

        ### 5. HARD OUTPUT RULES
        - `formula` MUST be a VALID condition, not a violation condition.
        - Reference columns exactly as `C["exact_column_name"]`.
        - Use only ASCII Python syntax and the helper functions listed above.
        - NEVER use Python `or`, `and`, `int(...)`, or `float(...)`.
          Wrong: `C["sex"] == "male" or C["sex"] == "female"`.
          Correct: `isin(C["sex"], ["male", "female"])`.
          Wrong: `C["count"] == int(C["count"])`.
          Correct: `is_integer(C["count"])`.
        - Do not use chained comparisons, commas to join constraints, arbitrary Python methods, `.astype`, `.isin`, `in`, lambdas, loops, regex, or natural language formulas.
        - Split lower and upper bounds into separate constraints.
        - Prefer a small set of high-confidence candidates. The full real-data validation stage will keep only r_i = 0 constraints.
        - If no new high-confidence candidate remains, return `"constraints": []`.

        ### 6. STRICT JSON OUTPUT
        Return ONLY ONE final JSON object. Do not use Markdown fences, prose,
        drafts, self-corrections, or a second JSON object. If you revise an
        answer internally, emit only the corrected final object:
        {{
          "column_metadata": {{ "col": {{"type": "continuous|categorical|integer", "range": [min, max]}} }},
          "constraints": [
            {{
              "id": 0,
              "desc": "Human readable description",
              "formula": "one allowed valid-condition formula",
              "polarity": "valid",
              "type": "identity_mapping|algebraic|order|conditional|exclusive|aggregation|domain_bound|integer|domain",
              "cols": ["col_A", "col_B"]
            }}
          ]
        }}
        """

    def _validate_candidate_constraints(self, full_df, constraints):
        kept = []
        rejected = []
        for c in constraints:
            try:
                if c.get("_formula_error"):
                    raise ValueError(c["_formula_error"])

                validation_code = self._build_validation_script([c])
                namespace = {"pd": pd, "np": np}
                exec(validation_code, namespace)
                if "verify" not in namespace or not callable(namespace["verify"]):
                    raise ValueError("generated validator does not define verify(df)")

                raw_masks = namespace["verify"](full_df)
                if not isinstance(raw_masks, list) or len(raw_masks) != 1:
                    raise ValueError("generated validator returned an invalid mask list")
                mask = raw_masks[0]
                if not isinstance(mask, pd.Series):
                    raise ValueError("validator output is not a pandas Series")
                if len(mask) != len(full_df):
                    raise ValueError("validator output has the wrong row count")
                if mask.isna().any():
                    raise ValueError("validator output contains NaN")
            except Exception as exc:
                c2 = {k: v for k, v in c.items() if k != "_formula_error"}
                c2["reason"] = f"encoding_error={type(exc).__name__}: {exc}"
                rejected.append(c2)
                continue

            count = int(mask.astype(bool).sum())
            if count == 0:
                kept.append({k: v for k, v in c.items() if k != "_formula_error"})
            else:
                c2 = {k: v for k, v in c.items() if k != "_formula_error"}
                c2["reason"] = f"violation_rate={count / len(full_df):.6f}"
                rejected.append(c2)
        return kept, rejected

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
        print(f"[Phase 1] Discovery: {self.data_name}")

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Dataset CSV not found: {self.csv_path}. "
                "Set LCATS_ROOT to the project root containing data/<dataname>/."
            )

        with open(self.info_json_path, 'r') as f:
            info_data = json.load(f)

        sample_df = pd.read_csv(self.csv_path, nrows=20)
        full_df = pd.read_csv(self.csv_path)
        llm_meta = {}
        kept_constraints = []
        rejected_constraints = []
        seen_keys = set()
        next_cid = 0
        tokens = {"in": 0, "out": 0}

        for round_idx in range(MAX_DISCOVERY_ROUNDS):
            prompt_constraints = self._build_discovery_prompt(
                sample_df=sample_df,
                info_data=info_data,
                verified_constraints=kept_constraints,
                rejected_constraints=rejected_constraints,
                round_idx=round_idx,
            )

            print(f"[Discovery {round_idx + 1}/{MAX_DISCOVERY_ROUNDS}] Requesting constraints")
            msg = TextMessage(content=prompt_constraints, source="user")
            resp = await self.agent.on_messages([msg], None)
            raw = resp.chat_message.content

            if hasattr(resp, 'models_usage') and resp.models_usage:
                tokens["in"] += getattr(resp.models_usage, "prompt_tokens", 0) or 0
                tokens["out"] += getattr(resp.models_usage, "completion_tokens", 0) or 0

            try:
                result = self._extract_constraint_result(raw)
            except ValueError as exc:
                print(
                    f"Round {round_idx + 1} response could not be parsed: {exc}. "
                    "Discarding this round without losing previously verified constraints."
                )
                continue
            result = self._sanitize_llm_output_constraints(result)
            round_meta = result.get("column_metadata", {})
            if isinstance(round_meta, dict):
                llm_meta.update(round_meta)

            raw_constraints = result.get("constraints", [])
            if not isinstance(raw_constraints, list):
                raw_constraints = []

            candidates = []
            for c in raw_constraints:
                if not isinstance(c, dict):
                    continue
                c["polarity"] = "valid"
                try:
                    c["formula"] = self._canonicalize_formula(c.get("formula", ""))
                except ValueError as exc:
                    c["formula"] = self._normalize_formula_ascii(c.get("formula", ""))
                    c["_formula_error"] = str(exc)
                c["cols"] = c.get("cols", []) or []
                key = self._constraint_key(c)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                c["id"] = next_cid
                next_cid += 1
                candidates.append(c)

            if not candidates:
                print("No new constraints.")
                break

            print(f"Validating {len(candidates)} constraints")
            round_kept, round_rejected = self._validate_candidate_constraints(full_df, candidates)

            for c in round_kept:
                print(f"Kept: {c.get('desc', '')}")
            for c in round_rejected:
                print(f"Dropped: {c.get('desc', '')} ({c.get('reason', '')})")

            kept_constraints.extend(round_kept)
            rejected_constraints.extend(round_rejected)

            if not round_kept:
                print("No verified constraints.")
                break

        refined_metadata = self._refine_metadata_with_full_data(full_df, llm_meta)
        cbg_list = []
        for cons in kept_constraints:
            cbg_list.append({"constraint": cons.get("desc", ""), "involved_columns": cons.get("cols", [])})
        final_script = self._build_validation_script(kept_constraints)
        self._save_files(refined_metadata, kept_constraints, cbg_list, final_script)

        duration = time.time() - start_time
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

    parser = argparse.ArgumentParser(description="LCATS Phase 1: Constraint Discovery")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    kda = LCATSPhase1(data_name=args.dataname)
    asyncio.run(kda.run())
