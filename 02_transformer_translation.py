"""
Transformer 用于机器翻译任务
使用 Hugging Face Transformers 库，加载预训练的翻译模型 (英→中)
同时演示如何微调翻译模型
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
from datasets import load_dataset
import numpy as np

# ============================================================
# 第一部分: 使用预训练模型直接翻译 (Pipeline 方式)
# ============================================================
print("=" * 60)
print("第一部分: 使用 Pipeline 进行快速翻译")
print("=" * 60)

from transformers import pipeline

# 英→法翻译（Helsinki-NLP 提供的轻量模型）
translator = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")

sentences = [
    "Hello, how are you?",
    "Machine learning is transforming the world.",
    "I love studying natural language processing.",
]

for sent in sentences:
    result = translator(sent, max_length=128)
    print(f"  EN: {sent}")
    print(f"  FR: {result[0]['translation_text']}")
    print()

# ============================================================
# 第二部分: 使用 Model + Tokenizer 方式翻译 (更灵活)
# ============================================================
print("=" * 60)
print("第二部分: 使用 Model + Tokenizer 进行翻译")
print("=" * 60)

model_name = "Helsinki-NLP/opus-mt-en-zh"  # 英→中
print(f"加载模型: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# 翻译函数
def translate(text, max_length=128):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,             # Beam search 提升翻译质量
            early_stopping=True,
            length_penalty=0.6,      # 控制生成长度
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

sentences_en = [
    "Artificial intelligence is changing our daily lives.",
    "The Transformer architecture was proposed in 2017.",
    "Deep learning requires large amounts of training data.",
]

for sent in sentences_en:
    result = translate(sent)
    print(f"  EN: {sent}")
    print(f"  ZH: {result[0]}")
    print()

# ============================================================
# 第三部分: 微调翻译模型 (在小数据集上演示)
# ============================================================
print("=" * 60)
print("第三部分: 微调翻译模型")
print("=" * 60)

# 使用 WMT 数据集的一个小子集
print("加载翻译数据集 (opus_books en-fr)...")
raw_dataset = load_dataset("opus_books", "en-fr", split="train[:2000]")
raw_dataset = raw_dataset.train_test_split(test_size=0.2, seed=42)

print(f"训练集: {len(raw_dataset['train'])} 条")
print(f"测试集: {len(raw_dataset['test'])} 条")
print(f"示例: {raw_dataset['train'][0]['translation']}")

# 使用 en-fr 模型进行微调演示
ft_model_name = "Helsinki-NLP/opus-mt-en-fr"
ft_tokenizer = AutoTokenizer.from_pretrained(ft_model_name)
ft_model = AutoModelForSeq2SeqLM.from_pretrained(ft_model_name)

# 数据预处理
source_lang = "en"
target_lang = "fr"
max_input_length = 128
max_target_length = 128

def preprocess_function(examples):
    inputs = [ex[source_lang] for ex in examples["translation"]]
    targets = [ex[target_lang] for ex in examples["translation"]]

    model_inputs = ft_tokenizer(inputs, max_length=max_input_length, truncation=True)

    # 对 target 使用 text_target 参数
    labels = ft_tokenizer(text_target=targets, max_length=max_target_length, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("预处理数据...")
tokenized_dataset = raw_dataset.map(preprocess_function, batched=True, remove_columns=raw_dataset["train"].column_names)

# Data Collator: 自动处理 padding
data_collator = DataCollatorForSeq2Seq(ft_tokenizer, model=ft_model)

# 训练参数
training_args = Seq2SeqTrainingArguments(
    output_dir="./results_translation",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    save_strategy="epoch",
    predict_with_generate=True,  # 评估时使用 generate
    logging_steps=50,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=ft_model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=ft_tokenizer,
    data_collator=data_collator,
)

print("\n开始微调翻译模型...")
trainer.train()

# 微调后测试
print("\n微调后翻译测试:")
test_sentences = [
    "The book is on the table.",
    "She enjoys reading novels in the evening.",
]

ft_model.eval()
for sent in test_sentences:
    inputs = ft_tokenizer(sent, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = ft_model.generate(**inputs, max_length=128, num_beams=4)
    result = ft_tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  EN: {sent}")
    print(f"  FR: {result}")
    print()

print("翻译任务完成！")
