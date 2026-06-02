import json
import asyncio
import time
import argparse
from pathlib import Path
from collections import Counter
import re

# 导入 AutoGen 相关组件
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# --- 核心配置 ---
API_KEY = "[YOUR API KET]"
MODEL_NAME = "deepseek/deepseek-v3.2"
BASE_URL = "https://openrouter.ai/api/v1"

class STARPhase4:
    def __init__(self, data_name="abalone"):
        self.data_name = data_name
        self.base_path = Path(f"/root/autodl-tmp/LCATS/data/{data_name}")
        self.syn_path = Path(f"/root/autodl-tmp/LCATS/synthetic/{data_name}")
        self.stats_path = self.base_path / "usage_stats.json"
        
        # 输入文件路径
        self.buckets_path = self.base_path / "exclusive_buckets.json"
        self.cbg_path = self.base_path / "cbg_list.json"
        self.uncertainty_path = self.syn_path / "tabsyn_E.json"
        self.constraints_path = self.base_path / "constraints.json"
        
        # --- 新增：反馈与记忆文件路径 ---
        self.feedback_path = self.syn_path / "reflexion_feedback.json"
        self.memory_path = self.syn_path / "memory_buffer.txt"
        
        # 初始化模型客户端
        self.model_client = OpenAIChatCompletionClient(
            model=MODEL_NAME,
            api_key=API_KEY,
            base_url=BASE_URL,
            model_info={"vision": False, "function_calling": True, "json_output": True, "family": "unknown"},
            extra_kwargs={"extra_headers": {"HTTP-Referer": "https://autodl.com", "X-Title": "STAR_RA"}},
            timeout=60.0
        )
        self.agent = AssistantAgent("ReasonerAgent", model_client=self.model_client)

    def _calculate_degrees(self):
        """从 CBG 列表中计算每列的出度（连接数）"""
        with open(self.cbg_path, 'r') as f:
            cbg_list = json.load(f)
        
        all_cols = []
        for item in cbg_list:
            all_cols.extend(item['involved_columns'])
        
        return dict(Counter(all_cols))
    
    def _parse_fingerprint(self, fingerprint: str):
        """
        将 "(4,)" / "(1, 4, 7)" 解析为 [4] / [1,4,7]
        """
        nums = re.findall(r'\d+', str(fingerprint))
        return [int(x) for x in nums]

    def _get_constraint_specs(self, constraints, indices):
        """
        根据索引列表抽取 constraints.json 中对应约束的关键信息，供 prompt 使用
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

    # --- 新增：加载外部反馈的私有方法 ---
    def _load_iteration_context(self):
        feedback = "None (First iteration)."
        memory = "No historical context."
        
        if self.feedback_path.exists():
            with open(self.feedback_path, 'r', encoding='utf-8') as f:
                feedback = f.read()
        
        if self.memory_path.exists():
            with open(self.memory_path, 'r', encoding='utf-8') as f:
                memory = f.read()
        
        return feedback, memory

    async def run(self):
        start_time = time.time()
        print(f"🚀 [STAR] Phase 4: Statistical Reasoning for {self.data_name}...")

        # 1. 加载所有必要的上下文数据
        with open(self.buckets_path, 'r') as f:
            buckets = json.load(f)
        with open(self.uncertainty_path, 'r') as f:
            uncertainty_e = json.load(f)
        with open(self.constraints_path, 'r') as f:
            constraints = json.load(f)
        
        degrees = self._calculate_degrees()
        target_columns = list(degrees.keys()) # 获取合法的列名清单
        
        # --- 核心修改：加载 Phase 6 的反馈与共享 Memory ---
        feedback_f, memory_buffer = self._load_iteration_context()
        
        bucket_strategies = {}
        total_tokens = {"in": 0, "out": 0}

        # 2. 针对每个违规桶进行推理
        for fingerprint, row_indices in buckets.items():
            print(f"🧠 Reasoning for bucket: {fingerprint} ({len(row_indices)} rows)...")
            
            violated_ids = self._parse_fingerprint(fingerprint)
            violated_constraints = self._get_constraint_specs(constraints, violated_ids)
            # --- 核心修改：将反馈与记忆注入 Prompt ---
            prompt = "[YOUR PROMPT]"

            # 调用 LLM
            msg = TextMessage(content=prompt, source="user")
            response = await self.agent.on_messages([msg], None)
            
            # 解析响应并累加 Token
            res_content = response.chat_message.content.strip()
            # 鲁棒性清理：提取 JSON 块
            json_match = re.search(r'\{.*\}', res_content, re.DOTALL)
            if json_match:
                raw_strategy = json.loads(json_match.group())
                
                # --- 核心修复：强制过滤非目标列名 ---
                clean_weights = {
                    col: weight 
                    for col, weight in raw_strategy.get("weights", {}).items() 
                    if col in target_columns
                }
                
                bucket_strategies[fingerprint] = {
                    "reasoning": raw_strategy.get("reasoning", ""),
                    "weights": clean_weights
                }
            
            if hasattr(response, 'models_usage'):
                total_tokens["in"] += response.models_usage.prompt_tokens
                total_tokens["out"] += response.models_usage.completion_tokens

        # 3. 保存最终策略
        output_path = self.base_path / "bucket_weights.json"
        with open(output_path, 'w') as f:
            json.dump(bucket_strategies, f, indent=4)

        # 4. 更新统计账本
        duration = time.time() - start_time
        self._update_stats(duration, total_tokens)
        
        print(f"✅ Phase 4 Complete. Strategies saved to {output_path}")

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
    parser = argparse.ArgumentParser(description='STAR Phase 4: Reasoner Agent')
    parser.add_argument('--dataname', type=str, default='abalone', help='Name of the dataset')
    args = parser.parse_args()

    asyncio.run(STARPhase4(data_name=args.dataname).run())