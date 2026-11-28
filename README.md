<div align="center">

# Ascend-910B-PPO-RLHF
### 华为昇腾 910B 集群大模型 RLVR 强化学习全流程工程与科研套件
**Production-Grade RLVR (Reinforcement Learning with Verifiable Rewards) Post-Training Suite on Huawei Ascend 910B Clusters**

<p align="center">
  <a href="https://www.hiascend.com/"><img src="https://img.shields.io/badge/Hardware-Huawei%20Ascend%20910B-red.svg" alt="Hardware"></a>
  <a href="https://github.com/volcengine/verl"><img src="https://img.shields.io/badge/Framework-veRL%200.6.1-blue.svg" alt="veRL"></a>
  <a href="https://github.com/vllm-project/vllm-ascend"><img src="https://img.shields.io/badge/Inference-vLLM--Ascend%200.9.1-brightgreen.svg" alt="vLLM"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5.1%20NPU-EE4C2C.svg" alt="PyTorch"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-yellow.svg" alt="License"></a>
</p>

[Quick Start](#quick-start) | [Results](#results) | [Checkpoints](#checkpoints) | [Full Report](./实践报告.md)

</div>

---

## Highlights

- ⚡ **昇腾 910B 原生调优**：CANN 8.1.RC1 + HCCL + PyTorch 2.5.1 NPU；自研 `project/patch_vllm_ascend.py` 修复 8 卡 vLLM-Ascend 分布式 Rollout 通信组死锁。
- 🧠 **PPO + GRPO 双架构**：Actor-Critic 四网络 PPO 与 DeepSeek-R1 范式无 Critic GRPO；GRPO 单卡省 14.1GB 显存，吞吐 +138.9%。
- 🏆 **791 题全量实测**：Exp 4 冠军 79.01% (625/791)，宏观 80.55%，代码长度 -57.5%（162.4 tok），致命崩溃仅 3 次。
- 🛡️ **安全沙箱奖励**：64 线程 CPU 沙箱，AST 语法扫描 + 2.0s 硬超时 + 全用例断言，杜绝 Reward Hacking。
- 🔬 **四级数据清洗**：15,000 道 KodCode 候选经 F1 格式化 → F2 标答自洽 → F3 查重防泄漏 → F4 难度筛选，提炼 4,518 题黄金池。
- 📦 **CAP-RLVR 下一代奖励**：VeRPO + TIPS + DHRCL 融合奖励，开箱即用（`project/rewards/code_rlvr_nextgen.py`）。

## Quick Start

### 1. 环境准备

```bash
git clone https://github.com/hujiabao200612-glitch/Ascend-910B-PPO-RLHF.git
cd Ascend-910B-PPO-RLHF

source project/envs/verl_env/bin/activate
python3 project/patch_vllm_ascend.py
```

### 2. 评测冠军模型

```bash
python3 project/eval_humaneval.py \
    --model checkpoints/d4_ablation_7b_len_efficiency_hf \
    --output eval_results/eval_humaneval_exp4.json
```

### 3. 启动训练

```bash
bash project/run_ppo_7b_full.sh        # 7B × 8 卡 PPO 全量主训练，71 步
```

## Results

All evals run on 8× Ascend 910B with greedy decoding (`temperature=0.0, top_p=1.0`).

| Model | KodCode (200) | HumanEval (164) | MBPP (427) | Total (791) | Macro | Avg length | Fatal crashes |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-7B-Instruct (base) | 74.50% | 79.27% | 69.56% | 72.82% (576) | 74.44% | 382.1 tok | 24 |
| **Exp 4 (sparse, dual-objective) 🥇** | **81.00%** | **84.76%** | **75.88%** | **79.01% (625)** | **80.55%** | **162.4 tok (-57.5%)** | **3** |
| **VeRPO (dense calibration) 🥈** | **80.00%** | **84.76%** | 74.94% | **78.26% (619)** | **79.90%** | 212.3 tok (-44.4%) | **2** |
| PPO Step 71 (3-Tier) | **82.00%** | 82.93% | **75.88%** | 78.89% (624) | 80.27% | 379.7 tok | 12 |
| GRPO Step 50 (no Critic) | 79.00% | 83.54% | **75.88%** | 78.26% (619) | 79.47% | 192.4 tok (-49.6%) | 18 |

## Repository Structure

```text
Ascend-910B-PPO-RLHF/
├── README.md                          # This file
├── 实践报告.md / 实践报告.pdf           # Full technical report (theory, ablations, SOP, pitfalls)
├── 强化学习后训练.pptx                  # Defense / presentation slides
├── project/
│   ├── patch_vllm_ascend.py           # 8-card vLLM-Ascend communication patch
│   ├── run_ppo_7b_full.sh             # PPO 71-step main training
│   ├── run_ppo_7b_ablation_*.sh / run_ppo_7b_verpo.sh / run_ppo_7b_nextgen.sh
│   ├── eval_test_set.py / eval_humaneval.py / eval_mbpp.py
│   ├── rewards/                       # code_rlvr*.py: 3-Tier, Exp 4, VeRPO, DenseR, nextgen
│   └── pipeline/                      # F1–F4 data cleaning + 64-thread sandbox scorer
└── src_denser.py / src_grpo_denser.py / src_grpo_denser_trainer.py
```

## Checkpoints

All weights in native HuggingFace format (`checkpoints/`):

| Checkpoint | Notes |
|:---|:---|
| `d4_ablation_7b_len_efficiency_hf` | Exp 4 champion: 79.01% total, Macro 80.55%, 162 tok |
| `d4_full_7b_verpo_hf` | VeRPO runner-up: KodCode 80.00%, HumanEval 84.76% |
| `d4_full_7b_rlvr_hf` | PPO mainline: KodCode 82.00%, Macro 80.27% |
| `d4_ablation_7b_denser_hf` | DenseR: HumanEval 84.15%, 137 tok |
| `d4_ablation_7b_grpo_hf` | GRPO: HumanEval 83.54%, saves 14.1GB |
| `d4_ablation_7b_neg_penalty_hf` | NegPenalty: 2 fatal crashes, HumanEval 84.76% |
| `d4_full_7b_denser_hf` | DenseR 1-epoch: KodCode exploration 16.0% |

Reproduce all three benchmarks:

```bash
source project/envs/verl_env/bin/activate
python3 project/patch_vllm_ascend.py
python3 project/eval_test_set.py  --model checkpoints/d4_ablation_7b_len_efficiency_hf --output eval_results/eval_kodcode_exp4.json
python3 project/eval_humaneval.py --model checkpoints/d4_ablation_7b_len_efficiency_hf --output eval_results/eval_humaneval_exp4.json
python3 project/eval_mbpp.py      --model checkpoints/d4_ablation_7b_len_efficiency_hf --output eval_results/eval_mbpp_exp4.json
```

## Docs & Deep Dives

Full technical detail lives in the practice report, not here:

- [实践报告.md](./实践报告.md) — PPO/GRPO math, reward landscapes (Exp 0–5), training dynamics, platform SOP, 18 pitfalls
- [实践报告.pdf](./实践报告.pdf) — compiled report for submission
- [强化学习后训练.pptx](./强化学习后训练.pptx) — slides

## Citation

```bibtex
@misc{ascend910b_ppo_rlhf_2026,
  author = {Ascend-910B-PPO-RLHF Project Contributors},
  title = {Ascend-910B-PPO-RLHF: A Full-Lifecycle RLVR Post-Training Suite for LLMs on Huawei Ascend 910B Clusters},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/hujiabao200612-glitch/Ascend-910B-PPO-RLHF}}
}
```

## License & Acknowledgements

- Code: [Apache License 2.0](./LICENSE). Base model weights follow their original licenses (e.g. Qwen).
- Thanks to [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm) / [vllm-ascend](https://github.com/vllm-project/vllm-ascend), and the Ascend CANN/HCCL team.
