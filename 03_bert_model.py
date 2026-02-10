"""
BERT 模型实现与使用
演示 BERT 的多种典型用法:
  1. Masked Language Model (完形填空)
  2. 句子嵌入 / 语义相似度
  3. 命名实体识别 (NER)
  4. 问答 (Question Answering)
"""

import torch
from transformers import (
    BertTokenizer,
    BertModel,
    BertForMaskedLM,
    BertForTokenClassification,
    BertForQuestionAnswering,
    pipeline,
)
import numpy as np

# ============================================================
# 1. BERT 基础: 获取隐藏状态 (Hidden States)
# ============================================================
print("=" * 60)
print("1. BERT 基础 — 获取 Hidden States")
print("=" * 60)

model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)
model.eval()

print(f"模型: {model_name}")
print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
print(f"隐藏层维度: {model.config.hidden_size}")
print(f"注意力头数: {model.config.num_attention_heads}")
print(f"Transformer 层数: {model.config.num_hidden_layers}")

text = "BERT is a powerful language model."
inputs = tokenizer(text, return_tensors="pt")
print(f"\n输入文本: {text}")
print(f"Token IDs: {inputs['input_ids'].tolist()}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")

with torch.no_grad():
    outputs = model(**inputs)

# last_hidden_state: [batch_size, seq_len, hidden_size]
print(f"\n输出 hidden states 形状: {outputs.last_hidden_state.shape}")
# pooler_output: [batch_size, hidden_size] — [CLS] token 经过线性层+tanh 的结果
print(f"Pooler output 形状: {outputs.pooler_output.shape}")

# ============================================================
# 2. Masked Language Model (MLM) — 完形填空
# ============================================================
print("\n" + "=" * 60)
print("2. Masked Language Model — 完形填空")
print("=" * 60)

mlm_model = BertForMaskedLM.from_pretrained(model_name)
mlm_model.eval()

# 使用 [MASK] 标记
masked_text = "The capital of France is [MASK]."
print(f"输入: {masked_text}")

inputs = tokenizer(masked_text, return_tensors="pt")
mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

with torch.no_grad():
    outputs = mlm_model(**inputs)
    logits = outputs.logits

# 获取 [MASK] 位置的 top-5 预测
mask_logits = logits[0, mask_token_index, :]
top5 = torch.topk(mask_logits, k=5, dim=-1)

print("Top-5 预测:")
for i, (token_id, score) in enumerate(zip(top5.indices[0], top5.values[0])):
    token = tokenizer.decode(token_id)
    print(f"  {i+1}. {token} (score: {score:.4f})")

# 再来一个例子
masked_text2 = "I want to [MASK] a book at the library."
print(f"\n输入: {masked_text2}")
inputs2 = tokenizer(masked_text2, return_tensors="pt")
mask_idx2 = torch.where(inputs2["input_ids"] == tokenizer.mask_token_id)[1]

with torch.no_grad():
    logits2 = mlm_model(**inputs2).logits

top5_2 = torch.topk(logits2[0, mask_idx2], k=5, dim=-1)
print("Top-5 预测:")
for i, (tid, s) in enumerate(zip(top5_2.indices[0], top5_2.values[0])):
    print(f"  {i+1}. {tokenizer.decode(tid)} (score: {s:.4f})")

# ============================================================
# 3. 句子嵌入 & 语义相似度
# ============================================================
print("\n" + "=" * 60)
print("3. 句子嵌入 & 语义相似度")
print("=" * 60)

def get_sentence_embedding(text, tokenizer, model):
    """使用 [CLS] token 的隐藏状态作为句子表示"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    # 取 [CLS] token 对应的 hidden state
    cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding

def cosine_similarity(a, b):
    return torch.nn.functional.cosine_similarity(a, b).item()

sentences = [
    "I love machine learning.",
    "I enjoy studying artificial intelligence.",
    "The weather is nice today.",
]

print("计算句子间的余弦相似度:")
embeddings = [get_sentence_embedding(s, tokenizer, model) for s in sentences]

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        print(f'  "{sentences[i]}" vs "{sentences[j]}"')
        print(f"  相似度: {sim:.4f}\n")

# ============================================================
# 4. 命名实体识别 (NER) — 使用 Pipeline
# ============================================================
print("=" * 60)
print("4. 命名实体识别 (NER)")
print("=" * 60)

ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

test_texts = [
    "Elon Musk is the CEO of Tesla and SpaceX.",
    "Google was founded in Mountain View, California.",
    "Barack Obama visited the United Nations in New York.",
]

for text in test_texts:
    print(f"\n输入: {text}")
    entities = ner_pipeline(text)
    for ent in entities:
        print(f"  实体: {ent['word']:20s}  类型: {ent['entity_group']:5s}  置信度: {ent['score']:.4f}")

# ============================================================
# 5. 问答 (Question Answering)
# ============================================================
print("\n" + "=" * 60)
print("5. 问答 (Question Answering)")
print("=" * 60)

qa_pipeline = pipeline("question-answering", model="deepset/bert-base-cased-squad2")

context = """
BERT (Bidirectional Encoder Representations from Transformers) is a language model 
developed by Google in 2018. It was trained on a large corpus including Wikipedia 
and BookCorpus. BERT uses a masked language modeling objective and next sentence 
prediction during pre-training. The base model has 110 million parameters and 
12 transformer layers.
"""

questions = [
    "Who developed BERT?",
    "When was BERT developed?",
    "How many parameters does the base model have?",
    "What training objectives does BERT use?",
]

print(f"上下文: {context.strip()}\n")

for q in questions:
    answer = qa_pipeline(question=q, context=context)
    print(f"  Q: {q}")
    print(f"  A: {answer['answer']} (置信度: {answer['score']:.4f})")
    print()

print("BERT 模型演示完成！")
