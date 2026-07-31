# import pandas as pd
# import numpy as np
# import json
# import os
# import time
# import argparse
# from pathlib import Path

# class LCATSPhase3:
#     def __init__(self, data_name="abalone"):
#         self.data_name = data_name
#         self.project_root = Path("/root/autodl-tmp/tabsyn_new")
#         self.base_path = self.project_root / "data" / data_name
#         self.stats_path = self.base_path / "usage_stats.json"
        
#         self.verify_script_path = self.base_path / "verify_script.py"
#         self.constraints_path = self.base_path / "constraints.json"
#         self.csv_path = self.project_root / "synthetic" / data_name / "tabsyn.csv"

#     def _load_verify_script(self):
#         if not self.verify_script_path.exists():
#             raise FileNotFoundError(f"Verify script not found at {self.verify_script_path}")
        
#         with open(self.verify_script_path, 'r') as f:
#             script_content = f.read()
        
#         namespace = {"pd": pd, "np": np}
#         try:
#             exec(script_content, namespace)
#             return namespace['verify']
#         except Exception as e:

#     def run(self):
#         start_time = time.time()
#         print(f"[LCATS] Phase 3: Diagnostic & Bucketing for {self.data_name}...")

#         if not self.csv_path.exists():
#             return
        
#         df = pd.read_csv(self.csv_path)
#         verify_func_row_level = self._load_verify_script()

#         print("Scanning for violations (Row-level)...")
#         violation_masks = verify_func_row_level(df)
        
#         violation_matrix = pd.DataFrame(violation_masks).T 
        
#         with open(self.constraints_path, 'r') as f:
#             constraints_meta = json.load(f)
        
#         violation_matrix.columns = [f"constraint_{i}" for i in range(len(constraints_meta))]

#         row_diagnostics = {} 
#         buckets = {}         
#         clean_indices = [] 

#         for idx, row in violation_matrix.iterrows():
#             violated_indices = [i for i, is_violated in enumerate(row) if is_violated]
            
#             if violated_indices:
#                 row_diagnostics[int(idx)] = violated_indices
#                 fingerprint = str(tuple(sorted(violated_indices)))
#                 if fingerprint not in buckets:
#                     buckets[fingerprint] = []
#                 buckets[fingerprint].append(int(idx))
#             else:
#                 clean_indices.append(int(idx))

#         self._save_results(row_diagnostics, buckets, clean_indices)

#         duration = time.time() - start_time
#         self._update_stats(duration)
        
#         print(f"Phase 3 Complete.")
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
#     parser = argparse.ArgumentParser(description='LCATS Phase 3: Diagnostic Bucketing')
#     parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
#     args = parser.parse_args()

#     p3 = LCATSPhase3(data_name=args.dataname)
#     p3.run()


import pandas as pd
import numpy as np
import json
import os
import time
import argparse
from pathlib import Path

class LCATSPhase3:
    def __init__(self, data_name="abalone"):
        self.data_name = data_name
        script_dir = Path(__file__).resolve().parent
        auto_root = script_dir
        if (
            not (script_dir / "data" / data_name).exists()
            and (script_dir.parent / "data" / data_name).exists()
        ):
            auto_root = script_dir.parent
        self.project_root = Path(
            os.environ.get("LCATS_ROOT", auto_root)
        ).expanduser().resolve()
        self.base_path = self.project_root / "data" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        
        self.verify_script_path = self.base_path / "verify_script.py"
        self.constraints_path = self.base_path / "constraints.json"
        self.csv_path = self.project_root / "synthetic" / data_name / "tabsyn.csv"

    def _load_verify_script(self):
        """Load the verifier generated by Phase 1."""
        if not self.verify_script_path.exists():
            raise FileNotFoundError(f"Verify script not found at {self.verify_script_path}")
        
        with open(self.verify_script_path, 'r') as f:
            script_content = f.read()
        
        namespace = {"pd": pd, "np": np}
        try:
            exec(script_content, namespace)
            return namespace['verify']
        except Exception as e:
            raise RuntimeError(f"Failed to load verify_script.py: {e}")

    def _validate_and_align_masks(self, violation_masks, df_len, constraints_meta_len):
        if not isinstance(violation_masks, list):
            raise ValueError("verify(df) must return a list of boolean Series")

        if constraints_meta_len is None:
            constraints_meta_len = len(violation_masks)

        if len(violation_masks) != constraints_meta_len:
            print(
                "Verifier count mismatch: "
                f"{len(violation_masks)} masks, {constraints_meta_len} constraints"
            )

        L = min(len(violation_masks), constraints_meta_len)
        violation_masks = violation_masks[:L]

        for i, m in enumerate(violation_masks):
            if not isinstance(m, pd.Series):
                raise TypeError(f"Verifier item {i} is {type(m)}, expected pd.Series")
            if len(m) != df_len:
                raise ValueError(
                    f"Verifier item {i} has {len(m)} rows, expected {df_len}"
                )
            if m.dtype != bool:
                try:
                    m2 = m.astype(bool)
                    if m.isna().any():
                        raise ValueError("contains NaN")
                    violation_masks[i] = m2
                except Exception:
                    raise TypeError(
                        f"Verifier item {i} cannot be converted safely to bool"
                    )

        return violation_masks, L

    def run(self):
        start_time = time.time()
        print(f"[Phase 3] Diagnostics: {self.data_name}")

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Synthetic data not found: {self.csv_path}. "
                "Phase 2 must generate tabsyn.csv."
            )
        
        df = pd.read_csv(self.csv_path)

        with open(self.constraints_path, 'r') as f:
            constraints_meta = json.load(f)

        verify_func_row_level = self._load_verify_script()

        print("Scanning constraints")
        violation_masks = verify_func_row_level(df)

        violation_masks, L = self._validate_and_align_masks(
            violation_masks=violation_masks,
            df_len=len(df),
            constraints_meta_len=len(constraints_meta)
        )
        constraints_meta = constraints_meta[:L]

        violation_matrix = pd.concat(
            [m.reset_index(drop=True) for m in violation_masks],
            axis=1
        )

        violation_matrix.columns = [f"constraint_{i}" for i in range(len(constraints_meta))]

        row_diagnostics = {} 
        buckets = {}         
        clean_indices = [] 

        for idx, row in violation_matrix.iterrows():
            violated_indices = [i for i, is_violated in enumerate(row) if bool(is_violated)]
            
            if violated_indices:
                row_diagnostics[int(idx)] = violated_indices
                fingerprint = str(tuple(sorted(violated_indices)))
                if fingerprint not in buckets:
                    buckets[fingerprint] = []
                buckets[fingerprint].append(int(idx))
            else:
                clean_indices.append(int(idx))

        self._save_results(row_diagnostics, buckets, clean_indices)

        duration = time.time() - start_time
        self._update_stats(duration)
        
        print("[Phase 3] Complete")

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
    parser = argparse.ArgumentParser(description='LCATS Phase 3: Diagnostic Bucketing')
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    p3 = LCATSPhase3(data_name=args.dataname)
    p3.run()
