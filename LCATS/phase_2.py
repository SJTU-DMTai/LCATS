import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

class LCATSPhase2:
    def __init__(self, data_name="abalone", tabsyn_root=None):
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

        configured_tabsyn_root = (
            tabsyn_root
            or os.environ.get("TABSYN_ROOT")
            or self.project_root
        )
        self.tabsyn_root = Path(configured_tabsyn_root).expanduser().resolve()

        configured_main = os.environ.get("TABSYN_MAIN")
        self.main_path = (
            Path(configured_main).expanduser().resolve()
            if configured_main
            else self.tabsyn_root / "tabsyn" / "cli.py"
        )

        self.base_path = self.project_root / "data" / data_name
        self.stats_path = self.base_path / "usage_stats.json"
        self.source_syn_path = self.tabsyn_root / "synthetic" / data_name
        self.target_syn_path = self.project_root / "synthetic" / data_name
        self.vae_ckpt_dir = self.tabsyn_root / "tabsyn" / "vae" / "ckpt" / data_name
        self.diffusion_ckpt_dir = self.tabsyn_root / "tabsyn" / "ckpt" / data_name

    def run_command(self, cmd):
        """Run a command from the TabSyn project root."""
        print(f"Command: {' '.join(map(str, cmd))}")

        env = os.environ.copy()
        current_pythonpath = env.get("PYTHONPATH", "")
        python_paths = [str(self.tabsyn_root)]
        if self.project_root != self.tabsyn_root:
            python_paths.append(str(self.project_root))
        if current_pythonpath:
            python_paths.append(current_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(python_paths)


        process = subprocess.Popen(
            [str(part) for part in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, 
            text=True,
            cwd=str(self.tabsyn_root),
            env=env
        )

        for line in process.stdout:
            print(line, end="")

        process.wait()

        if process.returncode != 0:
            raise RuntimeError(f"Command failed with exit code {process.returncode}")

    def _validate_layout(self):
        if not self.tabsyn_root.is_dir():
            raise FileNotFoundError(
                f"TabSyn root not found: {self.tabsyn_root}\n"
                "Set TABSYN_ROOT to the LCATS repository root."
            )
        if not self.main_path.is_file():
            raise FileNotFoundError(
                f"TabSyn entry point not found: {self.main_path}\n"
                "Set TABSYN_ROOT to the TabSyn repository root. "
                "Set TABSYN_MAIN to override the default tabsyn/cli.py entry point."
            )

    @staticmethod
    def _valid_artifact(path):
        return path.is_file() and path.stat().st_size > 0

    def _run_tabsyn(self, method, mode):
        self.run_command([
            sys.executable,
            self.main_path,
            "--dataname",
            self.data_name,
            "--method",
            method,
            "--mode",
            mode,
        ])

    def _ensure_trained_artifacts(self):
        vae_artifacts = [
            self.vae_ckpt_dir / "decoder.pt",
            self.vae_ckpt_dir / "train_z.npy",
        ]
        diffusion_artifact = self.diffusion_ckpt_dir / "model.pt"

        missing_vae = [path for path in vae_artifacts if not self._valid_artifact(path)]
        vae_retrained = bool(missing_vae)
        if vae_retrained:
            print("\n--- Step 1: VAE artifacts missing; training VAE ---")
            print("Missing:", ", ".join(str(path) for path in missing_vae))
            self._run_tabsyn("vae", "train")
            still_missing = [path for path in vae_artifacts if not self._valid_artifact(path)]
            if still_missing:
                raise FileNotFoundError(
                    "VAE training finished but required artifacts were not produced:\n  - "
                    + "\n  - ".join(str(path) for path in still_missing)
                )
        else:
            print("\n--- Step 1: Found VAE decoder and latent embeddings; skipping VAE training ---")

        if vae_retrained or not self._valid_artifact(diffusion_artifact):
            reason = (
                "VAE was retrained, so the diffusion model must match the new latent space"
                if vae_retrained
                else f"missing checkpoint: {diffusion_artifact}"
            )
            print("\n--- Step 2: Training TabSyn diffusion model ---")
            print(f"Reason: {reason}")
            self._run_tabsyn("tabsyn", "train")
            if not self._valid_artifact(diffusion_artifact):
                raise FileNotFoundError(
                    "Diffusion training finished but model checkpoint was not produced: "
                    f"{diffusion_artifact}"
                )
        else:
            print("\n--- Step 2: Found diffusion checkpoint; skipping diffusion training ---")

    def _collect_outputs(self):
        required_names = ("tabsyn.csv", "tabsyn_E.json")
        missing = [
            str(self.source_syn_path / name)
            for name in required_names
            if not (self.source_syn_path / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "TabSyn sampling completed without required outputs:\n  - "
                + "\n  - ".join(missing)
                + "\nEnsure sampling generates tabsyn.csv and tabsyn_E.json."
            )

        if self.source_syn_path != self.target_syn_path:
            self.target_syn_path.mkdir(parents=True, exist_ok=True)
            for name in required_names:
                shutil.copy2(
                    self.source_syn_path / name,
                    self.target_syn_path / name
                )
            print(f"Outputs: {self.target_syn_path}")

    def _prepare_eval_inputs(self):
        self.target_syn_path.mkdir(parents=True, exist_ok=True)
        source_to_target = {
            self.base_path / "train.csv": self.target_syn_path / "real.csv",
            self.base_path / "test.csv": self.target_syn_path / "test.csv",
        }
        missing = [str(path) for path in source_to_target if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing real-data splits required for evaluation:\n  - "
                + "\n  - ".join(missing)
                + "\nRun src/process_dataset.py to generate train.csv and test.csv."
            )
        for source, target in source_to_target.items():
            shutil.copy2(source, target)

    def run(self):
        start_time = time.time()
        print(f"[Phase 2] Sampling: {self.data_name}")

        try:
            self._validate_layout()
            self._ensure_trained_artifacts()

            # 3. Sampling with Uncertainty Hook
            print("\n--- Step 3: Sampling & Capturing Uncertainty (E.json) ---")
            self._run_tabsyn("tabsyn", "sample")
            self._collect_outputs()
            self._prepare_eval_inputs()

            duration = time.time() - start_time
            self._update_stats(duration, {"in": 0, "out": 0})
            
            print("[Phase 2] Complete")

        except Exception as e:
            print(f"Phase 2 error: {e}")
            raise

    def _update_stats(self, duration, tokens):
        if not self.stats_path.exists():
            stats = {"total_time": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "phases_completed": []}
        else:
            with open(self.stats_path, "r") as f:
                stats = json.load(f)

        stats["total_time"] += duration
        stats["total_prompt_tokens"] += tokens["in"]
        stats["total_completion_tokens"] += tokens["out"]
        if "Phase 2" not in stats["phases_completed"]:
            stats["phases_completed"].append("Phase 2")

        with open(self.stats_path, "w") as f:
            json.dump(stats, f, indent=4)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LCATS Phase 2: Probabilistic Sampling")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    parser.add_argument(
        '--tabsyn-root',
        type=str,
        default=None,
        help='LCATS repository root containing tabsyn/cli.py (or set TABSYN_ROOT)'
    )
    args = parser.parse_args()

    p2 = LCATSPhase2(data_name=args.dataname, tabsyn_root=args.tabsyn_root)
    p2.run()
