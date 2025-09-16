#!/usr/bin/env python
# coding: utf-8

import argparse
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    BertTokenizerFast,
    AdamW,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler  # 混合精度


# ---------------- Dataset ----------------
class MyDataset(Dataset):
    """把分好词的 json 文件加载成 Dataset（每行是 token id 的 json 列表）"""
    def __init__(self, tokenized_files, min_length=512):
        self.examples = []
        for file in tokenized_files:
            with open(file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    token_ids = json.loads(line)
                    # 只保留长度 >= min_length（你可以通过参数控制）
                    if len(token_ids) >= min_length:
                        self.examples.append(torch.tensor(token_ids, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Chinese GPT-2 model on custom text data")

    parser.add_argument('--device', default='0', type=str, help='CUDA visible devices (e.g. "0" or "0,1")')
    parser.add_argument('--raw_data_path', default='data/train.json', help='原始训练数据（json array 或 每行一条文本）')
    parser.add_argument('--tokenized_data_path', default='data/tokenized/', help='保存分词后数据的文件夹')
    parser.add_argument('--epochs', default=5, type=int, help='训练轮数')
    parser.add_argument('--batch_size', default=4, type=int, help='训练批大小')
    parser.add_argument('--lr', default=1e-4, type=float, help='学习率')
    parser.add_argument('--warmup_steps', default=200, type=int, help='学习率 warmup 的步数')
    parser.add_argument('--log_step', default=10, type=int, help='多少步打印一次 loss 并写入日志')
    parser.add_argument('--gradient_accumulation', default=4, type=int, help='梯度累积步数')
    parser.add_argument('--min_length', default=256, type=int, help='样本最小长度（token 数），低于则不收录或按策略处理）')
    parser.add_argument('--output_dir', default='model/', help='模型保存目录')
    parser.add_argument('--pretrained_model', default='uer/gpt2-chinese-cluecorpussmall', help='要加载的 GPT-2 中文预训练模型名称或路径')
    parser.add_argument('--max_length', default=1000, type=int, help='最大序列长度（截断）')
    parser.add_argument('--num_workers', default=0, type=int, help='DataLoader num_workers')
    args = parser.parse_args()

    # ---------------- 设置显卡 ----------------
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------------- tokenizer ---------------
    tokenizer = BertTokenizerFast.from_pretrained(args.pretrained_model)
    tokenizer.convert_tokens_to_ids("“"), tokenizer.convert_tokens_to_ids("”")
    # GPT-2 默认没有 pad_token，需要手动设置（常用 eos 作为 pad）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_token_id = tokenizer.pad_token_id
    print("pad_token_id:", pad_token_id)

    # ---------------- Dataset & DataLoader ----------------
    tokenized_file = os.path.join(args.tokenized_data_path, 'train_tokenized.json')
    if not os.path.exists(tokenized_file):
        raise FileNotFoundError(f"找不到分词后文件: {tokenized_file}。先用 --raw 生成或确认路径。")

    # 我们要在 collate 时 pad，label 中的 pad 位置设为 -100
    def collate_fn(batch):
        # batch: list of 1D tensors
        batch = [b for b in batch if b.numel() > 0]
        if len(batch) == 0:
            return {"input_ids": torch.empty(0, dtype=torch.long)}
        # 如果有序列超过 max_length，截断右侧（保留左侧上下文）
        processed = []
        for b in batch:
            if b.size(0) > args.max_length:
                processed.append(b[:args.max_length])
            else:
                processed.append(b)
        padded = pad_sequence(processed, batch_first=True, padding_value=pad_token_id)
        # labels: pad 部分要设为 -100，这样 loss 会忽略
        labels = padded.clone()
        labels[labels == pad_token_id] = -100
        return {"input_ids": padded, "labels": labels}

    dataset = MyDataset([tokenized_file], min_length=args.min_length)
    dataloader = DataLoader(dataset,
                            batch_size=args.batch_size,
                            shuffle=True,
                            collate_fn=collate_fn,
                            num_workers=args.num_workers,
                            pin_memory=True if torch.cuda.is_available() else False)

    # ---------------- 模型 ----------------
    model = GPT2LMHeadModel.from_pretrained(args.pretrained_model)
    # resize token embeddings in case tokenizer has different vocab size
    model.resize_token_embeddings(len(tokenizer))
    # set pad token id in model config for generation / loss handling
    model.config.pad_token_id = pad_token_id
    model.to(device)

    # ---------------- optimizer & scheduler & amp scaler ----------------
    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, len(dataloader) * args.epochs // max(1, args.gradient_accumulation))
    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=args.warmup_steps,
                                                num_training_steps=total_steps)
    scaler = GradScaler()

    # ---------------- Training loop ----------------
    model.train()
    global_step = 0

    try:
        for epoch in range(args.epochs):
            loop = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
            for batch in loop:
                # batch is dict with input_ids and labels
                if isinstance(batch, dict):
                    input_ids = batch["input_ids"]
                    labels = batch.get("labels", None)
                else:
                    # safety
                    input_ids = batch
                    labels = None

                if input_ids.numel() == 0:
                    continue

                input_ids = input_ids.to(device)
                if labels is not None:
                    labels = labels.to(device)

                with autocast():
                    outputs = model(input_ids, labels=labels)
                    loss = outputs.loss

                    # average loss when using gradient accumulation
                    loss_to_backprop = loss / args.gradient_accumulation

                # scale + backward
                scaler.scale(loss_to_backprop).backward()

                if (global_step + 1) % args.gradient_accumulation == 0:
                    # unscale, step, update scaler
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

                if (global_step + 1) % args.log_step == 0:
                    loop.set_postfix({'loss': loss.item()})
                    print(f"Step {global_step + 1} - loss: {loss.item():.6f}")

                # free cache incrementally
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                global_step += 1

            # epoch end: save
            save_dir = os.path.join(args.output_dir, f"epoch_{epoch + 1}")
            os.makedirs(save_dir, exist_ok=True)
            model_to_save = model.module if hasattr(model, "module") else model
            model_to_save.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"Model saved to {save_dir} (epoch {epoch + 1})")

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving last model...")
        save_dir = os.path.join(args.output_dir, f"interrupted_step_{global_step}")
        os.makedirs(save_dir, exist_ok=True)
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print(f"Last model saved to {save_dir}")

    print("Training finished!")

    # 打印模型结构
    print("Model structure:")
    print(model)

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params} ({total_params / 1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params} ({trainable_params / 1e6:.2f}M)")


if __name__ == '__main__':
    main()
