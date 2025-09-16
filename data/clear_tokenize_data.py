import json
import re
import glob
import os
import json
from transformers import BertTokenizerFast
from tqdm import tqdm
import argparse

# 定义用于去除控制字符的正则表达式
control_chars = re.compile(r'[\x00-\x1F\x7F]')
# 允许的常见字符：中英文、数字、常用标点
allowed_chars = re.compile(r'[^0-9A-Za-z\u4e00-\u9fff\u3000-\u303F\uff00-\uffef\s.,!?;:()（）【】《》“”‘’\-—_…]')

# 定义函数用于清理控制字符
def remove_control_characters(s):
    s = control_chars.sub('', s)             # 去掉控制字符
    s = allowed_chars.sub('', s)             # 去掉不在允许字符范围内的
    return s

# 定义递归函数清理数据中的控制字符
def clean_data(obj):
    if isinstance(obj, str):
        return remove_control_characters(obj)
    elif isinstance(obj, list):
        return [clean_data(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: clean_data(value) for key, value in obj.items()}
    else:
        return obj

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_data_path', default='train.json', type=str, help='原始训练数据')
    parser.add_argument('--tokenized_data_path', default='./tokenized/', type=str, help='保存 tokenized 数据的目录')
    parser.add_argument('--pretrained_model', default='uer/gpt2-chinese-cluecorpussmall', type=str, help='预训练模型')
    parser.add_argument('--max_length', default=1000, type=int, help='最大 token 长度')
    parser.add_argument('--min_length', default=256, type=int, help='最小 token 长度')
    args = parser.parse_args()

    # ---- ① 读取多个 txt 文件 ----
    # 例如目录下所有 .txt 文件
    txt_files = glob.glob('*.txt')

    # ---- ② 合并所有文本到一个 list ----
    all_texts = []
    for file in txt_files:
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                line_cleaned = remove_control_characters(line.strip())
                if line_cleaned:  # 不保存空行
                    all_texts.append(line_cleaned)

    print(f"总共合并了 {len(all_texts)} 行文本")

    # ---- ③ 清理文本（这里 all_texts 已经是 list[str]）----
    cleaned_data = clean_data(all_texts)
    # 打印部分内容进行调试
    print(cleaned_data[0:1000])  # 打印清理后的前1000个字符以检查是否有问题

    # ---- ④ 保存为 JSON 文件 ----
    with open('train.json', 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=4)

    print("已将所有txt合并并保存为 train.json")

    # ---- ⑤ 生成token ----
    os.makedirs(args.tokenized_data_path, exist_ok=True)
    tokenizer = BertTokenizerFast.from_pretrained(args.pretrained_model)
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else '[PAD]'

    tokenized_file_path = os.path.join(args.tokenized_data_path, 'train_tokenized.json')

    with open(args.raw_data_path, 'r', encoding='utf-8') as f:
        try:
            lines = json.load(f)
        except:
            lines = f.readlines()

    buffer = []
    count_kept = 0
    with open(tokenized_file_path, 'w', encoding='utf-8') as fout:
        for line in tqdm(lines, desc="Tokenizing"):
            line = line.strip()
            if not line:
                continue

            # --------- 新增：统一中英文引号 ---------
            line = line.replace('“', '"').replace('”', '"')

            tokens = tokenizer.encode(
                line,
                add_special_tokens=False,
                max_length=args.max_length,
                truncation=True
            )
            # 拼接到 buffer
            buffer.extend(tokens)
            # 当 buffer 长度 >= min_length 时，保存
            while len(buffer) >= args.min_length:
                chunk = buffer[:args.max_length]  # 截断到 max_length
                fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count_kept += 1
                buffer = buffer[args.max_length:]  # 剩余的继续累积

        # 最后剩余的 tokens 也保存（如果非空）
        if buffer:
            fout.write(json.dumps(buffer, ensure_ascii=False) + "\n")
            count_kept += 1

    print(f"Tokenized data saved to {tokenized_file_path}, total samples: {count_kept}")

if __name__ == '__main__':
    main()
