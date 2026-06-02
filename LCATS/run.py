import subprocess
import os
import json
import argparse
import time
import pandas as pd
from pathlib import Path

# --- 1. 环境与路径配置 ---
ENV_TABSYN = "tabsyn"      # Phase 1-5 运行环境
ENV_SYNTHCITY = "synthcity"  # Phase 6 运行环境

class STARMasterOrchestrator:
    def __init__(self, dataname):
        self.dataname = dataname
        self.base_root = Path("/root/autodl-tmp/LCATS")
        self.star_dir = self.base_root / "LCATS"
        
        # 结果与反馈存储路径
        self.syn_dir = self.base_root / "synthetic" / dataname
        self.feedback_path = self.syn_dir / "reflexion_feedback.json"
        self.metrics_history = []

    def execute_phase(self, phase_id, script_name, env=None):
        """通用执行器：直接使用环境的 Python 解释器"""
        print(f"\n{'#'*10} [Phase {phase_id}] 启动: {script_name} {'#'*10}")
        
        # 构造执行命令
        script_path = self.star_dir / script_name
        base_cmd = f"python {script_path} --dataname {self.dataname}"
        
        if env:
            cmd = f"conda run -n {env} --no-capture-output {base_cmd}"
        else:
            cmd = base_cmd
        
        # 使用 Popen 实现流式输出，方便观察进度和报错
        process = subprocess.Popen(cmd, shell=True)
        process.wait()
        
        if process.returncode != 0:
            raise RuntimeError(f"❌ Phase {phase_id} ({script_name}) 执行失败，进程退出。")

    def initialize_system(self):
        """STEP 1: 运行初始化流程 (Phase 1-3)"""
        print(f"\n{'='*20} STEP 1: 初始化元数据与数据生成 {'='*20}")
        
        # Phase 1: 约束发现 (DeepSeek LLM)
        self.execute_phase("1", "phase_1.py", env=ENV_TABSYN)
        
        # Phase 2: 原始合成数据生成 (TabSyn Inference)
        self.execute_phase("2", "phase_2.py", env=ENV_TABSYN) 
        
        # Phase 3: 数据格式化与对齐准备
        self.execute_phase("3", "phase_3.py", env=ENV_TABSYN)

    def run_iterative_loop(self, max_iters=1):
        """STEP 2: 运行 Reflexion 反馈与对齐循环 (Phase 4-6)"""
        print(f"\n{'='*20} STEP 2: 进入智能对齐反馈循环 {'='*20}")
        
        for i in range(1, max_iters + 1):
            print(f"\n🔄 [Iteration {i}/{max_iters}] 开始优化轮次...")

            # Phase 4: Reasoner Agent (权重分配)
            self.execute_phase("4", "phase_4.py", env=ENV_TABSYN)
            
            # Phase 5: MIQP Solver (数据对齐)
            self.execute_phase("5", "phase_5.py", env=ENV_TABSYN)
            
            # Phase 6: Reflexion & Audit
            self.execute_phase("6", "phase_6.py", env=ENV_SYNTHCITY)

            # 检查 Phase 6 生成的反馈信号以决定是否提前停止
            if self.feedback_path.exists():
                try:
                    with open(self.feedback_path, 'r') as f:
                        fb_data = json.load(f)
                        diffs = fb_data.get("diffs", {})
                        
                        # 核心修改：确保抓取到指标绝对值
                        # 1. 优先找 "metrics" 键
                        metrics = fb_data.get("metrics", {})
                        
                        # 2. 如果 metrics 是空的，尝试从 "current_metrics" 或直接从顶级结构抓取 (防止 Phase 6 键名写错)
                        if not metrics:
                            metrics = fb_data.get("current_metrics", {})

                        if metrics:
                            # 将轮次和指标合并存入历史
                            self.metrics_history.append({"iter": i, **metrics})
                            print(f"📊 第 {i} 轮指标已记录: {metrics}")
                        else:
                            print(f"⚠️ 警告：第 {i} 轮反馈文件中未找到 'metrics' 键，请检查 phase_6.py 的输出格式。")
                        
                        # 停止条件判断
                        if diffs and all(v >= 0 for v in diffs.values()):
                            print(f"🎉 提前达成目标：第 {i} 轮优化结果已达到平衡。")
                            break
                except Exception as e:
                    print(f"⚠️ 读取反馈文件出错: {e}")
            else:
                print("⚠️ 本轮未发现反馈文件，将继续下一轮或结束。")

    def display_final_report(self):
        """展示多轮迭代的性能演进汇总"""
        if self.metrics_history:
            print(f"\n{'='*25} 最终评估报告汇总 {'='*25}")
            df = pd.DataFrame(self.metrics_history)
            print(df.to_string(index=False))
        else:
            print("\n⚠️ 迭代记录为空（可能 Phase 6 未生成指标）。")

# --- 2. 脚本入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="STAR 全流程自动执行器")
    parser.add_argument('--dataname', type=str, default='abalone', help='数据集名称')
    parser.add_argument('--max_iters', type=int, default=1, help='最大迭代轮次')
    args = parser.parse_args()

    master = STARMasterOrchestrator(args.dataname)
    
    # 启动前清理旧的反馈文件
    if master.feedback_path.exists():
        master.feedback_path.unlink()

    start_time = time.time()
    try:
        master.initialize_system()
        master.run_iterative_loop(max_iters=args.max_iters)
    except Exception as e:
        print(f"\n💥 系统运行中断: {e}")
    finally:
        master.display_final_report()
        print(f"\n✅ 总耗时: {(time.time() - start_time)/60:.2f} 分钟")
