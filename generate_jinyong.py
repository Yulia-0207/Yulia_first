import torch
import os
import argparse
from transformers import GPT2LMHeadModel, GPT2TokenizerFast,BertTokenizerFast

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='0', type=str)
    parser.add_argument('--length', default=1000, type=int)
    parser.add_argument('--nsamples', default=1, type=int)
    parser.add_argument('--temperature', default=1, type=float)
    parser.add_argument('--topk', default=20, type=int)
    parser.add_argument('--topp', default=0.95, type=float)
    parser.add_argument('--repetition_penalty', default=1.2, type=float)
    parser.add_argument('--model_path', default='./model/epoch_5', type=str)
    parser.add_argument('--prefix', default='令狐冲打开门，', type=str)
    parser.add_argument('--save_samples', action='store_true')
    parser.add_argument('--save_samples_path', default='./mnt', type=str)
    parser.add_argument('--chunk_size', default=200, type=int)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(args.model_path).to(device)
    model.eval()

    samples_file = None
    if args.save_samples:
        os.makedirs(args.save_samples_path, exist_ok=True)
        samples_file = open(os.path.join(args.save_samples_path, 'samples.txt'), 'w', encoding='utf-8')

    for i in range(args.nsamples):
        context = args.prefix
        for _ in range(args.length // args.chunk_size):
            input_ids = tokenizer.encode(context, return_tensors='pt').to(device)
            output_ids = model.generate(
                input_ids=input_ids,
                max_length=input_ids.shape[1] + args.chunk_size,
                temperature=args.temperature,
                top_k=args.topk,
                top_p=args.topp,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=3  # ← 关键参数防重复
            )
            # 只取新增的那一部分
            new_tokens = output_ids[0][input_ids.shape[1]:]
            new_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            new_text = new_text.replace(" ", "")
            context += new_text[-args.chunk_size:]  # 只拼接末尾部分防止context过长

        print("="*40 + f" SAMPLE {i+1} " + "="*40)
        print(context)
        if samples_file:
            samples_file.write("="*40 + f" SAMPLE {i+1} " + "="*40 + "\n")
            samples_file.write(context + "\n\n")

    if samples_file:
        samples_file.close()
    print("="*80)
    print("生成完成！")

if __name__ == '__main__':
    main()
