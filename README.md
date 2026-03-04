# 从零构建一个最小可运行的大语言模型（教学版）

这个仓库提供了一个**可直接运行**的最小 GPT 风格字符级语言模型实现，帮助你快速上手“如何建立一个大语言模型”的核心流程：

1. 准备语料
2. 构建 tokenizer（这里使用字符级）
3. 训练 Transformer 语言模型
4. 进行自回归文本生成

> 说明：这是教学/原型实现，目标是理解流程，不是追求工业级效果。

## 目录结构

- `src/train_llm.py`：训练与推理一体化脚本
- `data/sample.txt`：示例训练文本
- `requirements.txt`：依赖

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 训练

```bash
python src/train_llm.py \
  --data_path data/sample.txt \
  --epochs 200 \
  --batch_size 32 \
  --block_size 64 \
  --embed_dim 128 \
  --num_heads 4 \
  --num_layers 4 \
  --lr 3e-4 \
  --save_path model.pt
```

## 生成文本

```bash
python src/train_llm.py \
  --data_path data/sample.txt \
  --mode generate \
  --load_path model.pt \
  --prompt "人工智能" \
  --max_new_tokens 120
```

## 下一步如何扩展到“真正的大模型”

- 使用子词 tokenizer（BPE/SentencePiece）替代字符级编码。
- 采用更大、更干净的数据集并做去重和质量过滤。
- 引入混合精度、梯度累积、分布式训练（DDP/FSDP/DeepSpeed）。
- 增加评测基准、对齐训练（SFT/RLHF）和安全策略。

