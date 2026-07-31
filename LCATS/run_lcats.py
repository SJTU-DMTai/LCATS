import subprocess
import os
import json
import argparse
import time
from pathlib import Path

# Runtime environments
ENV_TABSYN = os.getenv("LCATS_TABSYN_ENV", "tabsyn")
ENV_SYNTHCITY = os.getenv("LCATS_EVAL_ENV", "synthcity")

class LCATSOrchestrator:
    def __init__(self, dataname, force_phases=None):
        self.dataname = dataname
        self.force_phases = {str(x) for x in (force_phases or set())}
        self.lcats_dir = Path(__file__).resolve().parent
        auto_root = self.lcats_dir
        parent_root = self.lcats_dir.parent
        if (
            not (auto_root / "data" / dataname).exists()
            and (parent_root / "data" / dataname).exists()
        ):
            auto_root = parent_root
        self.base_root = Path(
            os.environ.get("LCATS_ROOT", auto_root)
        ).expanduser().resolve()
        self.tabsyn_root = Path(
            os.environ.get("TABSYN_ROOT", self.base_root)
        ).expanduser().resolve()
        
        self.syn_dir = self.base_root / "synthetic" / dataname
        self.data_dir = self.base_root / "data" / dataname
        self.feedback_path = self.syn_dir / "reflexion_feedback.json"
        self.metrics_history = []
        self.phase_outputs = {
            "1": [
                self.data_dir / "metadata.json",
                self.data_dir / "constraints.json",
                self.data_dir / "cbg_list.json",
                self.data_dir / "verify_script.py",
            ],
            "2": [
                self.syn_dir / "tabsyn.csv",
                self.syn_dir / "tabsyn_E.json",
                self.syn_dir / "real.csv",
                self.syn_dir / "test.csv",
                self.tabsyn_root / "tabsyn" / "vae" / "ckpt" / dataname / "decoder.pt",
                self.tabsyn_root / "tabsyn" / "vae" / "ckpt" / dataname / "train_z.npy",
                self.tabsyn_root / "tabsyn" / "ckpt" / dataname / "model.pt",
            ],
            "3": [
                self.data_dir / "diagnostic_report.json",
                self.data_dir / "exclusive_buckets.json",
                self.data_dir / "clean_indices.json",
            ],
            "4": [
                self.data_dir / "bucket_weights.json",
                self.syn_dir / "theta_trace.json",
            ],
            "5": [self.syn_dir / "aligned_data.csv"],
            "6": [self.feedback_path],
        }

    def _output_is_valid(self, path):
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if path.suffix == ".json":
            try:
                with open(path, "r", encoding="utf-8") as f:
                    json.load(f)
            except (OSError, json.JSONDecodeError):
                return False
        return True

    def phase_is_complete(self, phase_id):
        outputs = self.phase_outputs.get(str(phase_id), [])
        return bool(outputs) and all(self._output_is_valid(path) for path in outputs)

    def execute_phase(self, phase_id, script_name, env=None):
        """Run one phase in its configured environment."""
        phase_id = str(phase_id)
        if phase_id not in self.force_phases and self.phase_is_complete(phase_id):
            print(f"[Phase {phase_id}] Skipped")
            return

        print(f"[Phase {phase_id}] Running")
        
        script_path = self.lcats_dir / script_name
        base_cmd = f"python {script_path} --dataname {self.dataname}"
        
        if env:
            cmd = f"conda run -n {env} --no-capture-output {base_cmd}"
        else:
            cmd = base_cmd
        
        process = subprocess.Popen(cmd, shell=True)
        process.wait()
        
        if process.returncode != 0:
            raise RuntimeError(f"Phase {phase_id} failed: {script_name}")

    def initialize_system(self):
        """Run discovery, generation, and diagnostics."""
        self.execute_phase("1", "phase_1.py", env=ENV_TABSYN)
        self.execute_phase("2", "phase_2.py", env=ENV_TABSYN) 
        self.execute_phase("3", "phase_3.py", env=ENV_TABSYN)

    def run_iterative_loop(self, max_iters=1):
        """Run reasoning, alignment, and evaluation."""
        for i in range(1, max_iters + 1):
            print(f"[Iteration {i}/{max_iters}]")
            self.execute_phase("4", "phase_4.py", env=ENV_TABSYN)
            self.execute_phase("5", "phase_5.py", env=ENV_TABSYN)
            self.execute_phase("6", "phase_6.py", env=ENV_SYNTHCITY)

            if self.feedback_path.exists():
                try:
                    with open(self.feedback_path, "r", encoding="utf-8") as f:
                        fb_data = json.load(f)
                        diffs = fb_data.get("diffs", {})
                        metrics = fb_data.get("metrics", {})
                        if not metrics:
                            metrics = fb_data.get("current_metrics", {})

                        if metrics:
                            self.metrics_history.append({"iter": i, **metrics})
                        
                        if diffs and all(v >= 0 for v in diffs.values()):
                            break
                except Exception as e:
                    print(f"Feedback error: {e}")

    def display_final_report(self):
        """Print only the public final metrics and constraint satisfaction."""
        if not self.feedback_path.exists():
            print("\nNo final metrics.")
            return

        with open(self.feedback_path, "r", encoding="utf-8") as f:
            result = json.load(f)

        metrics = result.get("metrics", {})
        utility = metrics.get("utility", metrics.get("mle"))
        print("\nQuality")
        rows = [
            ("Alpha Precision", metrics.get("alpha")),
            ("Beta Recall", metrics.get("beta")),
            ("Shapes Score", metrics.get("shapes")),
            ("Trends Score", metrics.get("trends")),
            ("Utility", utility),
        ]
        for label, value in rows:
            if value is not None:
                print(f"{label}: {float(value):.4f}")

        constraints = result.get("constraint_satisfaction", [])
        if constraints:
            print("\nConstraints")
            for item in constraints:
                description = str(item.get("description", ""))
                satisfaction = float(item.get("satisfaction_rate", 0.0))
                print(f"{description}: {satisfaction:.2%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LCATS pipeline")
    parser.add_argument("--dataname", type=str, default="abalone", help="Dataset name")
    parser.add_argument("--max_iters", type=int, default=1, help="Maximum iterations")
    parser.add_argument(
        '--force-phases',
        type=str,
        default='',
        help='Comma-separated phase ids to rerun even when outputs exist, e.g. 1,2'
    )
    args = parser.parse_args()

    force_phases = {
        item.strip() for item in args.force_phases.split(",") if item.strip()
    }
    invalid_phases = force_phases.difference({"1", "2", "3", "4", "5", "6"})
    if invalid_phases:
        parser.error(
            f"--force-phases contains invalid ids: {sorted(invalid_phases)}"
        )
    master = LCATSOrchestrator(args.dataname, force_phases=force_phases)

    start_time = time.time()
    try:
        master.initialize_system()
        master.run_iterative_loop(max_iters=args.max_iters)
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        master.display_final_report()
        print(f"\nTotal time: {(time.time() - start_time)/60:.2f} min")
