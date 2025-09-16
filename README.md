# GPT-2 中文金庸小说续写项目

本项目使用 GPT-2 模型从头训练中文生成模型，模型参数量约为102.07M，使其能够续写金庸小说风格的文本，生成 10 句以上的连贯小说段落。

---

## 0. 项目结构
```bash
.
├── train_jinyong.py                   # 模型训练脚本
├── generate_jinyong.py                # 文本生成脚本
├── data/                              # 原始文本及 tokenized 数据
│   ├── clean_and_tokenize.py          # 数据清理和 tokenization 脚本
│   ├── *.txt                          # 原始金庸小说文本
│   └── tokenized/                     # 保存 tokenized JSON 数据
├── model/                             # 训练保存的模型
├── mnt/                               # 生成文本保存目录
├── requirements.txt                   # 环境依赖
└── README.md                          # 项目说明
```
---

## 1. 环境准备

安装依赖：

`pip install -r requirements.txt`

---

## 2. 数据预处理

```bash
python data/clean_and_tokenize.py \     --raw_data_path data/train.json \     --tokenized_data_path data/tokenized/ \     --pretrained_model uer/gpt2-chinese-cluecorpussmall \     --max_length 1000 \     --min_length 256`
```
主要步骤：

1. 读取目录下所有 `.txt` 文件。

2. 去除不可打印控制字符，保留中文、英文、数字及常用标点。

3. 统一中英文引号。

4. 保存为 `train.json`。

5. 使用指定 tokenizer 将文本编码为 token id，并生成固定长度训练样本，保存为 `train_tokenized.json`。

---

## 3. 模型训练

使用 `train_jinyong.py` 对清理和 tokenized 后的数据进行训练。

参数说明：

| 参数                        | 默认值  | 说明             |
| ------------------------- | ---- | -------------- |
| `--device`                | 0    | GPU 设备编号       |
| `--epochs`                | 5    | 训练轮数           |
| `--batch_size`            | 4    | 每批训练样本数        |
| `--lr`                    | 1e-4 | 学习率            |
| `--gradient_accumulation` | 4    | 梯度累积步数         |
| `--log_step`              | 10   | 每多少步打印一次 loss  |
| `--max_length`            | 1000 | token 最大长度（截断） |
| `--min_length`            | 256  | 样本最小长度         |
| `--prefix`                | ""   | 文本生成起始内容       |
| `--topk`                  | 20   | Top-K 采样       |
| `--topp`                  | 0.95 | Top-P 采样       |
| `--temperature`           | 1.0  | 温度系数           |
| `--repetition_penalty`    | 1.2  | 重复惩罚系数         |

```bash
python train_jinyong.py \     --device 0 \     --epochs 5 \     --batch_size 4 \     --lr 1e-4 \     --gradient_accumulation 4 \     --log_step 10 \     --raw_data_path data/train.json \     --tokenized_data_path data/tokenized/ \     --pretrained_model uer/gpt2-chinese-cluecorpussmall \     --output_dir model/ \     --max_length 1000 \     --min_length 256`
```

训练特点：

- 基于 GPT-2 中文预训练模型。

- 支持梯度累积和混合精度训练。

- 每个 epoch 结束后模型会保存在 `model/epoch_X`。

- 最终训练好的模型在最后一个 epoch 的文件夹中。（由于模型文件pytorch_model.bin太大，所以没有上传）

训练完成后打印模型参数量和结构：

```bash
Model structure:
GPT2LMHeadModel(
  (transformer): GPT2Model(
    (wte): Embedding(21128, 768)
    (wpe): Embedding(1024, 768)
    (drop): Dropout(p=0.1, inplace=False)
    (h): ModuleList(
      (0-11): 12 x GPT2Block(
        (ln_1): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
        (attn): GPT2Attention(
          (c_attn): Conv1D()
          (c_proj): Conv1D()
          (attn_dropout): Dropout(p=0.1, inplace=False)
          (resid_dropout): Dropout(p=0.1, inplace=False)
        )
        (ln_2): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
        (mlp): GPT2MLP(
          (c_fc): Conv1D()
          (c_proj): Conv1D()
          (act): NewGELUActivation()
          (dropout): Dropout(p=0.1, inplace=False)
        )
      )
    )
    (ln_f): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
  )
  (lm_head): Linear(in_features=768, out_features=21128, bias=False)
)
Total parameters: 102068736 (102.07M)
Trainable parameters: 102068736 (102.07M)
```

---

## 4. 文本生成

使用 `generate_jinyong.py` 用训练好的模型生成金庸风格文本。

参数说明：

- `--prefix`：生成文本的起始内容。

- `--length`：生成文本总长度。

- `--topk` / `--topp` / `--temperature`：控制生成的随机性。

- `--repetition_penalty`：防止重复生成。

- `--chunk_size`：分块生成，保证长文本连续性。

- 生成的文本会保存到 `mnt/samples.txt`。

```bash
python generate_jinyong.py \     --device 0 \     --length 1000 \     --prefix "令狐冲打开门，" \     --model_path model/epoch_5 \     --temperature 1.0 \     --topk 20 \     --topp 0.95 \     --repetition_penalty 1.2 \     --save_samples \     --save_samples_path mnt/`
```
---

## 5. 生成示例

生成文本示例：

======================================== SAMPLE 1 ========================================

令狐冲打开门，嘿的一声轻响，那老婆子已在房中。岳灵珊抢进房来，抱着钟灵出了房门。两人向西北角走去。岳不群叫道："冲哥，你你是谁？"钟夫人大怒，跳起身来，说道：我就要杀你！"令狐师兄见岳灵半夜里躲到房外，忙问："那姓林的小尼姑呢？她怎么会死？"这时岳不平和林平之在二人面前也只有眼红，一个冷笑，另一个哈哈大笑。令狐少侠大喜，心想师太虽性情暴躁，但自己却决计管不住自己，便悄悄上了他房，将他扶入卧室。岳夫人伸手扶过岳灵飞道：喂，是林师弟吗？令狐平骂道：不知怎地连累了林师妹，将自己女儿都拿去害人啦。"岳不凡低沉嗓音道：哼，我女儿"令青城派三名好汉听得林平如辱及父母，齐声呼叱，一跃而下，抢过岳灵嫣的尸身。原来他早有预谋，他在林中伏了十余年，竟没见过女童。岳岳二人急速奔到后堂，只见她躺在床上，脸色惨白，显然伤口中有无异物。令青戟长剑指住她胸口。令人看得担心，不敢回头瞧瞧，只听得啪啪两声，那使刀的老婆婆竟已的重手，便往他背上砍落。其余的两条血线，都给他双足踢断了。令爱等同门救援。他们先行找到了林平，才追赶去救人，可是他二人在凌霄城中又受了什么惊动？此事与他二位素闻相关。林平二人暗运内力抗拒。那日他二个月前曾见到，此番又再遇上，令狐震也已经认出了，他心中气恼极重，难以脱身逃命，只怕还来得及报复。他在房内静养数日，心念一动："不瞒任教主言："咱们今晚若再跟你争夺这位前辈高人，只消让他在这座山峰顶上多活了"当即拔剑出鞘，右臂横架。岳云鹏和岳夫冈、令狐掌门均想："我如得不服他，立刻就擒他，但他二姝却不能放火，这可折了我的脸面！"岳灵二剑只须稍松一分劲儿，敌人立即追上，势必便能反败为胜！当下强自忍痛，左肩和岳不男分别抬起，挡在两边墙壁。岳武穆二度挺直胸膛，左肘微斜，已将对方重重撞中。令深渊穴之间靠着一块岩石砸破，将岩石推回。岳恩贤的长剑从崖顶跃上谷底。岳平二怪急纵出厅，站定神智，右手抱住了她。岳子和郑萼两个人，双腿一齐跪倒。众人大叫，各自闪身离开。只盼这一战既输，终有休息之理。岳家祠堂中并无出现谢逊，否则他立即将他杀掉的声音也不足信。这一场悲剧，可也真难猜。"群雄轰然叫好，各人心怦怦乱跳。岳芙蓉也不顾及武烈的性命，纵声长啸。岳晓芙站起身，朗声道：师妹、祖千秋和岳灵侄，岳灵雅，快上天吧！"她说着走近崖边。岳敏君和莫声谷等跟了下去。莫非还是恒山全冠清，大家都"啊哟!"仪琳等人急步退去。一干

================================================================================

---

## 6. 注意事项

- 确保 `data/*.txt` 是 UTF-8 编码。

- tokenized 数据文件路径必须正确，否则训练脚本会报错。

