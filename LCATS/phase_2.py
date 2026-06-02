import json
import os
import subprocess
import time
from pathlib import Path

class STARPhase2:
    def __init__(self, data_name="abalone"):
        self.data_name = data_name
        # --- 核心修改：定义项目根目录，供 run_command 使用 ---
        self.project_root = Path("/root/autodl-tmp/LCATS")
        
        self.base_path = Path(f"/root/autodl-tmp/LCATS/data/{data_name}")
        self.stats_path = self.base_path / "usage_stats.json"
        # 定义执行命令的基础路径
        self.main_path = "/root/autodl-tmp/LCATS/tabsyn/main.py"

    def run_command(self, cmd):
        """执行 shell 命令，并强制指定工作目录和 Python 搜索路径"""
        print(f"🏃 Executing: {cmd}")
        # 现在这里不会报错了，因为 self.project_root 已定义
        print(f"📍 Working Directory: {self.project_root}")
        
        # 1. 获取当前系统的环境变量
        env = os.environ.copy()
        
        # 2. 关键：将项目根目录加入 PYTHONPATH
        # 这样 main.py 运行的时候就能“看见”并导入 tabsyn 文件夹了
        current_pythonpath = env.get("PYTHONPATH", "")
        if current_pythonpath:
            env["PYTHONPATH"] = str(self.project_root) + ":" + current_pythonpath
        else:
            env["PYTHONPATH"] = str(self.project_root)
        
        print(f"🔧 PYTHONPATH: {env['PYTHONPATH']}")
        
        process = subprocess.Popen(
            cmd, 
            shell=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True,
            cwd=str(self.project_root),
            env=env  # <--- 传入修改后的环境变量
        )
        
        for line in process.stdout:
            print(line, end="")
        
        process.wait()
        
        if process.returncode != 0:
            raise RuntimeError(f"❌ 命令执行失败，退出码: {process.returncode}")

    def run(self):
        start_time = time.time()
        print(f"🚀 [STAR] Phase 2: Probabilistic Sampling for {self.data_name}...")

        try:
            # Step 1 & 2: 如果之前没训练过，可以取消注释
            # print("\n--- Step 1: Training VAE ---")
            # self.run_command(f"python {self.main_script} --dataname {self.data_name} --method vae --mode train")

            # print("\n--- Step 2: Training Diffusion ---")
            # self.run_command(f"python {self.main_script} --dataname {self.data_name} --method tabsyn --mode train")

            # 3. Sampling with Uncertainty Hook
            print("\n--- Step 3: Sampling & Capturing Uncertainty (E.json) ---")
            # 使用完整的 Python 解释器路径确保环境正确
            python_path = "/root/miniconda3/envs/tabsyn/bin/python"
            self.run_command(f"{python_path} {self.main_path} --dataname {self.data_name} --method tabsyn --mode sample")

            # 4. 统计更新
            duration = time.time() - start_time
            self._update_stats(duration, {"in": 0, "out": 0})
            
            print(f"\n✅ Phase 2 Complete. tabsyn.csv and E.json generated in synthetic folder.")

        except Exception as e:
            print(f"💥 Error in Phase 2: {str(e)}")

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
    
    # 1. 建立解析器
    parser = argparse.ArgumentParser(description="STAR Phase 2: Probabilistic Sampling")
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    # 2. 传入命令行解析出的数据集名称
    p2 = STARPhase2(data_name=args.dataname)
    p2.run()