"""
使用 LoRA (Low-Rank Adaptation) 微调 BERT 模型
演示如何使用 PEFT (Parameter-Efficient Fine-Tuning) 库中的 LoRA
在文本分类任务上高效微调 BERT

LoRA 核心思想:
  - 冻结预训练模型的所有参数
  - 在注意力层的 query/value 矩阵旁插入低秩分解矩阵 ΔW = A × B
  - 只训练 A 和 B，大幅减少可训练参数量 (通常 <1% 的原始参数)
"""

import torch
import numpy as np
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    PeftModel,
)
from datasets import load_dataset

# ============================================================
# 1. 加载数据集
# ============================================================
print("=" * 60)
print("1. 加载数据集 (SST-2 情感分类)")
print("=" * 60)

dataset = load_dataset("glue", "sst2")
print(f"训练集: {len(dataset['train'])} 条")
print(f"验证集: {len(dataset['validation'])} 条")
print(f"示例: {dataset['train'][0]}")

# ============================================================
# 2. 加载 BERT 模型和 Tokenizer
# ============================================================
print("\n" + "=" * 60)
print("2. 加载 BERT 模型")
print("=" * 60)

model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

total_params = sum(p.numel() for p in model.parameters())
print(f"模型: {model_name}")
print(f"原始总参数量: {total_params / 1e6:.1f}M")

# 查看模型结构中有哪些模块
print("\n模型结构 (关键层):")
for name, module in model.named_modules():
    if "query" in name or "value" in name or "classifier" in name:
        if hasattr(module, "weight"):
            print(f"  {name}: {module.weight.shape}")

# ============================================================
# 3. 配置 LoRA
# ============================================================
print("\n" + "=" * 60)
print("3. 配置 LoRA")
print("=" * 60)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,      # 序列分类任务
    r=8,                              # LoRA 秩 (rank)，低秩矩阵的维度
    lora_alpha=16,                    # 缩放因子 alpha，实际缩放 = alpha/r
    lora_dropout=0.1,                 # LoRA 层的 dropout
    target_modules=["query", "value"],  # 在哪些模块插入 LoRA (Q 和 V 矩阵)
    bias="none",                      # 不训练 bias
)

print(f"LoRA 配置:")
print(f"  秩 (r): {lora_config.r}")
print(f"  Alpha: {lora_config.lora_alpha}")
print(f"  缩放比例: {lora_config.lora_alpha / lora_config.r}")
print(f"  Dropout: {lora_config.lora_dropout}")
print(f"  目标模块: {lora_config.target_modules}")

# 用 LoRA 包装模型
peft_model = get_peft_model(model, lora_config)

# 打印可训练参数信息
print("\nLoRA 参数信息:")
peft_model.print_trainable_parameters()

# 详细查看 LoRA 层
print("\nLoRA 层详情:")
trainable_params = 0
for name, param in peft_model.named_parameters():
    if param.requires_grad:
        trainable_params += param.numel()
        print(f"  {name}: {param.shape} ({param.numel()} params)")

print(f"\n可训练参数总计: {trainable_params:,}")
print(f"原始参数总计: {total_params:,}")
print(f"可训练比例: {trainable_params / total_params * 100:.2f}%")

# ============================================================
# 4. 数据预处理
# ============================================================
print("\n" + "=" * 60)
print("4. 数据预处理")
print("=" * 60)

def tokenize_function(examples):
    return tokenizer(examples["sentence"], padding="max_length", truncation=True, max_length=128)

# 取子集加速演示
train_dataset = dataset["train"].shuffle(seed=42).select(range(3000))
val_dataset = dataset["validation"]

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["sentence", "idx"])
tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=["sentence", "idx"])

tokenized_train.set_format("torch")
tokenized_val.set_format("torch")

print(f"训练集 (子集): {len(tokenized_train)} 条")
print(f"验证集: {len(tokenized_val)} 条")

# ============================================================
# 5. 训练
# ============================================================
print("\n" + "=" * 60)
print("5. LoRA 微调训练")
print("=" * 60)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

training_args = TrainingArguments(
    output_dir="./results_lora_bert",
    eval_strategy="epoch",
    learning_rate=1e-3,              # LoRA 可以使用更大的学习率 (只训练低秩矩阵)
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_steps=30,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
)

trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

print("开始 LoRA 微调...")
trainer.train()

# ============================================================
# 6. 评估
# ============================================================
print("\n" + "=" * 60)
print("6. 评估结果")
print("=" * 60)

results = trainer.evaluate()
print(f"验证集准确率: {results['eval_accuracy']:.4f}")

# ============================================================
# 7. 保存和加载 LoRA 模型
# ============================================================
print("\n" + "=" * 60)
print("7. 保存与加载 LoRA 模型")
print("=" * 60)

save_path = "./lora_bert_saved"
peft_model.save_pretrained(save_path)
print(f"LoRA 权重已保存到: {save_path}")

# 查看保存的文件大小
import os
for f in os.listdir(save_path):
    size = os.path.getsize(os.path.join(save_path, f))
    print(f"  {f}: {size / 1024:.1f} KB")

# 重新加载
print("\n重新加载 LoRA 模型...")
base_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
loaded_model = PeftModel.from_pretrained(base_model, save_path)
loaded_model.eval()
print("加载成功！")

# ============================================================
# 8. LoRA 模型推理
# ============================================================
print("\n" + "=" * 60)
print("8. LoRA 模型推理")
print("=" * 60)

test_texts = [
    "This movie is absolutely brilliant and heartwarming!",
    "Terrible acting and a boring storyline.",
    "It was a decent film, nothing extraordinary.",
    "I thoroughly enjoyed every moment of this masterpiece.",
]

loaded_model.eval()
for text in test_texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = loaded_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()

    label = "正面 👍" if pred == 1 else "负面 👎"
    confidence = probs[0][pred].item()
    print(f"  文本: {text}")
    print(f"  预测: {label} (置信度: {confidence:.4f})\n")

# ============================================================
# 9. 合并 LoRA 权重到基础模型 (可选)
# ============================================================
print("=" * 60)
print("9. 合并 LoRA 权重到基础模型")
print("=" * 60)

merged_model = loaded_model.merge_and_unload()
print(f"合并后模型参数量: {sum(p.numel() for p in merged_model.parameters()) / 1e6:.1f}M")
print("合并后可以像普通模型一样使用，无需 PEFT 库依赖。")

# 验证合并后模型推理结果一致
test_input = tokenizer("Great movie!", return_tensors="pt", truncation=True)
with torch.no_grad():
    merged_output = merged_model(**test_input)
    print(f"\n合并后推理测试 — 'Great movie!'")
    print(f"  Logits: {merged_output.logits}")
    print(f"  预测: {'正面' if torch.argmax(merged_output.logits).item() == 1 else '负面'}")

print("\nLoRA 微调 BERT 演示完成！")
