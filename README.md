# PRML Final PJ — Chess with Qwen3.5-0.8B

复旦大学 PRML 2026 Final Project 选题 1：让 Qwen3.5-0.8B 学会下国际象棋（SFT）。
本仓库包含 `player.py`、复现代码、配置与实验报告；完整权重（`model.safetensors`）在 Release 附件和镜像里。

## 下载模型

权重在 [Releases](../../releases/latest)：

- `qwen3.5-0.8b-chess.tar.gz`：完整模型目录（HF 格式 `model.safetensors` + tokenizer +
  `extra.pt`）以及 `player.py`、复现代码、`report.md`。
- 解压后即可使用：`tar xzf qwen3.5-0.8b-chess.tar.gz`。

也可以从镜像下载（同样的文件，备用）：

- https://kairos.zecyel.xyz/wireworld/dl/prml-chess/

## 目录

```
model/      HuggingFace 格式完整权重（SFT 已合并进 safetensors，非 LoRA）
            + extra.pt（新增 token 的 embedding 与 value 头，18 个参数）
            + 扩表到 253,233 的 tokenizer
player.py   对局 harness，实现 Player(model_dir) / act(board)
qtokens.py, qmodel.py, qmodel_topk.py, encoding.py   模型与 tokenization 代码
test_player.py   本机冒烟测试
code/       数据处理、训练、评测脚本（复现用）
report.md   实验报告
```

## 依赖

- python-chess 1.11.2
- torch 2.15.0+cu132
- transformers 5.23.0
- 单卡 RTX 4090 24GB；实测 H200 上每步 ~50ms（首次 warmup ~1.4s），远低于 15s 限制。

## 使用

```python
import chess
from player import Player
p = Player("model")
board = chess.Board()
move = p.act(board)          # legal chess.Move
```

`player.py` 只依赖 python-chess / torch / transformers 和本目录的模型与代码；不调用引擎、开局库、网络。

## 结果（详见 `report.md`）

- 最终模型：`e1v3_topk_10m_v2`，Qwen3.5-0.8B + 73-plane move tokens（638 万行，1 epoch）。
- 离线 val top1 **38.28%** / top5 79.42%，黑方开局 top1 40.8%。
- 24 局对 Stockfish 1 node：1 胜 1 和 22 负；raw policy，无搜索。
- 204M teacher 对照：验证集 top1 43.8%，对 student 约 +417 Elo。
- 结论：在课程约束（causal Qwen、单 move token、无 policy head）下，32–38% top1 已到顶；
  与 teacher 的差距来自双向 encoder 架构，不是数据/训练时长。
