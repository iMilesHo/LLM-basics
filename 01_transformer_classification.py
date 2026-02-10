"""
Transformer 用于文本分类任务
使用 Hugging Face Transformers 库，加载预训练模型进行情感分类
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

# ============================================================
# 1. 加载数据集 (IMDB 电影评论情感分类)
# ============================================================
print("=" * 60)
print("加载 IMDB 数据集...")
dataset = load_dataset("imdb")
print(f"训练集大小: {len(dataset['train'])}")
print(f"测试集大小: {len(dataset['test'])}")
print(f"标签: 0=负面, 1=正面")
print(f"示例: {dataset['train'][0]['text'][:100]}...")

# ============================================================
# 2. 加载预训练 Tokenizer 和模型
# ============================================================
model_name = "distilbert-base-uncased"  # 使用轻量版 BERT
print(f"\n加载预训练模型: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# ============================================================
# 3. 数据预处理 (Tokenize)
# ============================================================
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

print("\nTokenize 数据集...")
# 取子集加速演示
small_train = dataset["train"].shuffle(seed=42).select(range(2000))
small_test = dataset["test"].shuffle(seed=42).select(range(500))

tokenized_train = small_train.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_test = small_test.map(tokenize_function, batched=True, remove_columns=["text"])

# 设置格式为 PyTorch tensor
tokenized_train.set_format("torch")
tokenized_test.set_format("torch")

# ============================================================
# 4. 定义评估指标
# ============================================================
import numpy as np

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

# ============================================================
# 5. 训练配置与训练
# ============================================================
training_args = TrainingArguments(
    output_dir="./results_classification",
    eval_strategy="epoch",      # 每个 epoch 评估一次
    learning_rate=2e-5,              # 常用微调学习率
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",                # 不上报到 wandb 等平台
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

print("\n开始训练...")
trainer.train()

# ============================================================
# 6. 评估
# ============================================================
print("\n评估模型...")
results = trainer.evaluate()
print(f"测试集准确率: {results['eval_accuracy']:.4f}")

# ============================================================
# 7. 推理示例
# ============================================================
print("\n" + "=" * 60)
print("推理示例")
print("=" * 60)

texts = [
    "This movie is absolutely wonderful! I loved every moment of it.",
    "Terrible film. Complete waste of time and money.",
    "It was okay, nothing special but not bad either.",
]

model.eval()
for text in texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()

    label = "正面 👍" if pred == 1 else "负面 👎"
    confidence = probs[0][pred].item()
    print(f"\n文本: {text}")
    print(f"预测: {label} (置信度: {confidence:.4f})")
