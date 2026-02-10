"""
GPT 模型实现与使用
演示 GPT 系列模型的典型用法:
  1. GPT-2 文本生成 (本地推理)
  2. 不同解码策略比较 (Greedy / Beam / Sampling / Top-k / Top-p)
  3. GPT-2 微调 (在自定义数据上)
  4. 使用 OpenAI API 调用 GPT-3/GPT-4 (可选)

注: GPT-3 参数量 175B，无法本地运行，这里使用 GPT-2 演示架构原理，
    并提供 OpenAI API 调用示例供参考。
"""

import torch
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    GPT2Config,
    TextGenerationPipeline,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

# ============================================================
# 1. GPT-2 基础: 模型结构与文本生成
# ============================================================
print("=" * 60)
print("1. GPT-2 基础 — 模型结构")
print("=" * 60)

model_name = "gpt2"  # 124M 参数
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
model.eval()

# 添加 pad token (GPT-2 默认没有)
tokenizer.pad_token = tokenizer.eos_token

config = model.config
print(f"模型: {model_name}")
print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
print(f"隐藏层维度: {config.n_embd}")
print(f"注意力头数: {config.n_head}")
print(f"Transformer 层数: {config.n_layer}")
print(f"词汇表大小: {config.vocab_size}")
print(f"最大序列长度: {config.n_positions}")

# 对比 GPT 系列模型规模
print("\n--- GPT 系列模型对比 ---")
print(f"{'模型':<15} {'参数量':<15} {'层数':<8} {'隐藏维度':<10} {'注意力头数'}")
print(f"{'GPT-2 Small':<15} {'124M':<15} {'12':<8} {'768':<10} {'12'}")
print(f"{'GPT-2 Medium':<15} {'355M':<15} {'24':<8} {'1024':<10} {'16'}")
print(f"{'GPT-2 Large':<15} {'774M':<15} {'36':<8} {'1280':<10} {'20'}")
print(f"{'GPT-2 XL':<15} {'1.5B':<15} {'48':<8} {'1600':<10} {'25'}")
print(f"{'GPT-3':<15} {'175B':<15} {'96':<8} {'12288':<10} {'96'}")

# ============================================================
# 2. 不同解码策略比较
# ============================================================
print("\n" + "=" * 60)
print("2. 不同解码策略比较")
print("=" * 60)

prompt = "Artificial intelligence will"
input_ids = tokenizer.encode(prompt, return_tensors="pt")
print(f"Prompt: '{prompt}'\n")

# (a) Greedy Search — 每步取概率最高的 token
print("--- (a) Greedy Search ---")
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))

# (b) Beam Search — 同时保留多个候选
print("\n--- (b) Beam Search (num_beams=5) ---")
with torch.no_grad():
    output = model.generate(
        input_ids, max_new_tokens=50, num_beams=5, early_stopping=True, no_repeat_ngram_size=2
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))

# (c) Sampling — 按概率分布随机采样
print("\n--- (c) Random Sampling (temperature=0.7) ---")
with torch.no_grad():
    output = model.generate(
        input_ids, max_new_tokens=50, do_sample=True, temperature=0.7
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))

# (d) Top-k Sampling
print("\n--- (d) Top-k Sampling (k=50) ---")
with torch.no_grad():
    output = model.generate(
        input_ids, max_new_tokens=50, do_sample=True, top_k=50, temperature=0.7
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))

# (e) Top-p (Nucleus) Sampling
print("\n--- (e) Top-p Sampling (p=0.9) ---")
with torch.no_grad():
    output = model.generate(
        input_ids, max_new_tokens=50, do_sample=True, top_p=0.9, temperature=0.7
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))

# ============================================================
# 3. GPT-2 微调 (Causal Language Modeling)
# ============================================================
print("\n" + "=" * 60)
print("3. GPT-2 微调 — Causal Language Modeling")
print("=" * 60)

# 加载 wikitext 小数据集
print("加载 wikitext-2 数据集...")
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

# 取小子集
train_data = dataset["train"].select(range(500))
val_data = dataset["validation"].select(range(100))

# Tokenize
block_size = 128

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=block_size)

def group_texts(examples):
    """将文本拼接再按 block_size 切分"""
    concatenated = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated["input_ids"])
    total_length = (total_length // block_size) * block_size
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result

print("预处理数据...")
tokenized_train = train_data.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_val = val_data.map(tokenize_function, batched=True, remove_columns=["text"])

lm_train = tokenized_train.map(group_texts, batched=True)
lm_val = tokenized_val.map(group_texts, batched=True)

# Data Collator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 训练
training_args = TrainingArguments(
    output_dir="./results_gpt2_finetuned",
    eval_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=20,
    save_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_train,
    eval_dataset=lm_val,
    data_collator=data_collator,
)

print("开始微调 GPT-2...")
trainer.train()

# 微调后生成
print("\n微调后文本生成:")
model.eval()
prompt = "The history of artificial intelligence"
input_ids = tokenizer.encode(prompt, return_tensors="pt")
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=80, do_sample=True, top_p=0.9, temperature=0.7)
print(tokenizer.decode(output[0], skip_special_tokens=True))

# ============================================================
# 4. OpenAI API 调用 GPT-3/GPT-4 (可选, 需要 API Key)
# ============================================================
print("\n" + "=" * 60)
print("4. OpenAI API 调用示例 (需要 API Key)")
print("=" * 60)

print("""
# 安装: pip install openai
# 使用前设置环境变量: export OPENAI_API_KEY="your-key"

from openai import OpenAI

client = OpenAI()

# --- GPT-3.5 / GPT-4 Chat Completion ---
response = client.chat.completions.create(
    model="gpt-4",  # 或 "gpt-3.5-turbo"
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain the Transformer architecture in simple terms."},
    ],
    temperature=0.7,
    max_tokens=500,
)

print(response.choices[0].message.content)

# --- GPT Embeddings ---
embedding_response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Machine learning is fascinating.",
)

embedding_vector = embedding_response.data[0].embedding
print(f"Embedding 维度: {len(embedding_vector)}")
""")

# 尝试执行 (如果有 API Key)
try:
    import os
    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Say hello in 3 languages."}],
            max_tokens=100,
        )
        print("API 调用成功:")
        print(response.choices[0].message.content)
    else:
        print("未检测到 OPENAI_API_KEY，跳过 API 调用演示。")
except ImportError:
    print("未安装 openai 包，跳过 API 调用演示。可运行: pip install openai")

print("\nGPT 模型演示完成！")
