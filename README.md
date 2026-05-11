# 🐉 TinyStories LLM: A 50M Parameter Transformer from Scratch

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Apple](https://img.shields.io/badge/Apple_Silicon-000000?style=for-the-badge&logo=apple&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)

A high-performance, decoder-only Transformer language model built entirely from scratch. Optimized for **Apple Silicon (M2/M3)** using Metal Performance Shaders (MPS), this project demonstrates how a small model can achieve genuine narrative coherence and instruction following when trained correctly.

## 🌟 Sample Output

> **Prompt:** *Write a story starting with: Once there was a dragon.*
>
> **Response:** "Once there was a dragon. He was very big and he had a fluffy tail. One day the dragon was walking in the forest when he saw something strange. It was a big, dark bear. The dragon was huge and he was afraid. He called out to the bear, 'Do not be afraid. I am here to spoil you'..."

---

## 🚀 Features

- **Modern Architecture**: Implements **RMSNorm**, **RoPE** (Rotary Positional Embeddings), **SwiGLU** activation, and **Flash Attention**.
- **Hardware Optimized**: Custom training loop designed for **MacBook M-series** hardware with zero-padding memory efficiency.
- **Storyteller Brain**: Specifically trained on the **TinyStories** dataset to master simple logic, character consistency, and dialogue.
- **Instruction Following**: Fine-tuned to respond to natural language commands using specialized special tokens.

---

## 🛠 Setup & Usage

### 1. Installation
```bash
git clone https://github.com/yourusername/LLM-from-scratch.git
cd LLM-from-scratch
pip install -r requirements.txt
```

### 2. Training (The "One-Click" Pipeline)
To replicate the model from scratch (approx. 3-4 hours on an M2):
```bash
chmod +x train_stories.sh
./train_stories.sh
```
This script handles the full lifecycle: Data downloading → Tokenization → Pretraining (15k steps) → Fine-tuning (5k steps).

### 3. Generation
Engage with your trained model:
```bash
python3 generate.py \
    --checkpoint checkpoints/ckpt_instruct_final.pt \
    --prompt "Write a story starting with: Once there was a beautiful fairy." \
    --max_tokens 256 \
    --device mps
```

---

## 🧠 Technical Specifications

| Parameter | Value |
| :--- | :--- |
| **Model Size** | ~50 Million Parameters |
| **Layers / Heads** | 8 Layers / 8 Heads |
| **Embedding Dim** | 512 |
| **Context Window** | 256 Tokens |
| **Vocabulary** | 2048 (Custom BPE) |
| **Architecture** | Llama-style (Decoder-only) |

---

## 📂 Project Structure
- `model.py`: Core Transformer architecture.
- `tokenizer.py`: BPE tokenizer with instruction markers.
- `pretrain.py`: Foundation training logic.
- `finetune.py`: Instruction alignment engine.
- `generate.py`: Inference interface with KV-caching.
- `make_stories.py`: Clean data pipeline for TinyStories.

---

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
