# 基于 Qwen3.5-0.8B 的国际象棋 SFT：一次系统的负结果研究

## 1. 任务与约束

课程要求以 Qwen3.5-0.8B 为基座，训练一个会下棋的语言模型，提交 `player.py` + HF 权重；单卡 4090、每步 15 秒；禁止引擎、开局库、网络；不得改 Qwen 中间结构（causal mask / RoPE / 层数），不得加 policy head，可以加 token、改 embedding。

## 2. 方法

### 2.1 表示

- 输入：64 个格子 token（piece + square + A/B 组手工特征：attacker/defender 6-bit、pin、hanging、pawn state、king distance、mobility、open file）+ 8 个全局 token（stm/castling/ep/rule50/rep/ply/phase/check）+ `<MOVE>` 和 `<VALUE>`。
- 输出：73-plane × 64 = 4,672 个 move token，走 Qwen 原生 LM head 取 logits，legal mask 后 argmax；不新增 policy head。
- value：`<VALUE>` 位置的 hidden 过线性头，回归 tanh(cp/400)（stm POV）。
- 关键修正：训练 shard 里 `rule50=0`、`rep=0`、`ply` 恒等于 `stm`（0/1），推理时必须对齐，否则 `<ply_20>` 等 token 是训练没见过的。

### 2.2 数据

- 来源：Lichess `chess-position-evaluations`（SF 评估），按 FEN 去重、保留 depth 最大的一条，约 1.02 亿局面。
- top-K 训练集：从同一 FEN 的多次分析里取不同第一手，每个走法留最优 depth，按 cp 取前 4；最终 638 万行。
- 标签：SF 第一手 CE + top-4 的 cp softmax KL（T=100）+ value MSE。

### 2.3 训练

- Qwen3.5-0.8B + 扩 tokenizer（253,233）→ 8×H200/2×PRO6000 上 bf16，batch 256–512，lr 1e-5，1–2 epochs。
- 最终提交模型：`e1v3_topk_10m_v2`，638 万行 1 epoch。

## 3. 评测

- 离线：28,073 条 held-out top-K val 的 legal-masked top1/top5/KL；3,315 条黑方开局子集。
- 对局：24 开局 × 双色，raw policy vs Stockfish 1 node；截断局用独立 SF 判定。
- 头对头：96 局双 checkpoint、score + 95% CI。

## 4. 结果

| 模型 | 全 val top1 | 黑开局 top1 | H2H vs base |
|---|---:|---:|---:|
| base `e1v3_topk_10m_v2` | **38.28** | **40.8** | — |
| 全量 teacher 蒸馏 | 38.09 | — | — |
| 黑方开局定向 3ep | 37.87 | 41.4 | 0.4896 |
| lr 5e-5 | 37.73 | 41.5 | 0.5104 |
| 多 epoch + cosine | 37.98 | 39.9 | — |
| DAgger r1 | 37.55 | 40.5 | — |
| REINFORCE | 36.58 | 37.0 | — |
| split-token（500k 对照） | 18.09（标准 18.00） | 23.2（标准 21.9） | — |
| 输入特征 core / piece-only | 35.75 / 22.22 | — | — |

- 对局层面：base 24 局 1W1D22L（score 0.0625）；所有变体 0–1 胜，无统计差异。
- 204M teacher（双向 64 格 encoder、1.05 亿局面）离线 top1 43.8，raw policy 对 student 24 局 21W2D1L（约 +417 Elo），黑开局 bench 38.5/88.9 vs student 21.4/61.5。

## 5. 分析

- 数据量曲线：100k 12.75 → 500k 18.0 → 1M 26.4 → 2M 37.7 → 5M 38.8 → 6.4M 38.28，**2M 后饱和**；继续加数据预期 <1pp。
- 训练 loss 到 1 epoch 后不再下降（policy 1.94–1.98），多 epoch/cosine 不改善，说明不是欠训。
- 输入特征是必需输入：去掉 pin/hang/pawn/king/open 掉 2.5pp，全去掉崩到 22.2。
- split-token 在同数据同起点下与标准 74-token 持平（18.09 vs 18.00），没有表示优势。
- 结论：在“causal Qwen + 单 move token 读出”的约束下，模型在约 38.3% top1 / 黑开局 40.8% 处到顶；与 teacher 的 ~4–6pp 差距来自双向 encoder 架构，而不是数据、目标、权重或训练时长。

## 6. 限制

- value 头在 1-ply 选着上不如 policy top1（中位 regret 134 vs 18cp），alpha-beta/搜索没有收益。
- 评测对局数有限（24/96 局），只能分辨 ~100 Elo 级别的差异。
- 训练集按分片随机切分，未严格按对局切分，可能有少量同局泄漏。

## 7. 复现

1. 数据：`code/precompute.py` 从 80 字节 shard 生成 npz；`code/build_topk.py` / `build_topk_dataset.py` 生成 top-K。
2. 训练：`code/train_topk.py --train data/train_10m_topk.npz --out ckpt/... --epochs 1 --batch 512 --lr 1e-5`。
3. 评测：`code/eval_topk.py`、`code/arena_alphabeta.py`、`code/match_ckpts.py`、`code/eval_opening_bench.py`。
4. 数据与中间 checkpoint 在 pro6k/h200 的 `/mnt/data/chess/qwen-movetoken`；机器地址与访问方式见项目 README。
