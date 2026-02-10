# LLM-basics

A review of large language model fundamentals using Python with Hugging Face Transformers and related libraries.

## Files

- `01_transformer_classification.py` - Transformer for text classification (IMDB sentiment analysis)
- `02_transformer_translation.py` - Transformer for machine translation (EN-FR / EN-ZH)
- `03_bert_model.py` - BERT model (MLM, sentence embeddings, NER, QA)
- `04_gpt_model.py` - GPT model (decoding strategies, GPT-2 fine-tuning, OpenAI API)
- `05_lora_finetune_bert.py` - LoRA fine-tuning BERT (parameter-efficient fine-tuning with PEFT)

## Installation

```bash
pip install torch transformers datasets peft accelerate
```
