# Custom Transformer for Neural Machine Translation

## 🚀 Overview
This repository contains a complete, from-scratch implementation of a Sequence-to-Sequence Transformer model built using PyTorch. The model is specifically designed for Neural Machine Translation (NMT) tasks. 

Unlike the standard vanilla Transformer (which uses absolute sinusoidal positional encodings), this project explores advanced positional encoding techniques that are used in modern state-of-the-art Large Language Models (like LLaMA):
- **Rotary Position Embeddings (RoPE)**
- **Relative Position Bias**

## ✨ Key Features
- **Built from Scratch:** The `Encoder`, `Decoder`, `MultiHeadAttention`, and `FeedForward` blocks are all implemented purely using PyTorch primitives (`nn.Linear`, `torch.matmul`, etc.), making it an excellent resource for understanding the internal mechanics of Transformers.
- **Advanced Positional Encodings:** Support for both RoPE and Relative Bias to inject sequence order information more effectively than standard absolute encodings.
- **Custom Inference Engine:** Implements advanced auto-regressive decoding algorithms to generate high-quality translations:
  - Greedy Decoding
  - Beam Search (with configurable beam size)
  - Top-K Sampling (with configurable K)
- **End-to-End Pipeline:** Includes custom vocabulary building (`SimpleVocab`), batch data loading with dynamic padding and masking (causal & padding masks), and BLEU score evaluation.

## 📂 Repository Structure
- `encoder.py` & `decoder.py`: Core Transformer architecture and self-attention mechanisms.
- `train.py`: Script to train the model, save checkpoints, and log BLEU scores.
- `test.py`: Inference script to generate translations using a trained model.
- `utils.py`: Helper functions for vocabulary generation, masking, RoPE/Bias application, and BLEU calculation.

## 📊 Dataset
The model expects a parallel corpus in `.tsv` (Tab-Separated Values) format. Each line should contain the source language sentence and the target language sentence separated by a tab (`\t`). The default dataset used for development is a subset of the **Europarl corpus** (Finnish-English translations).

## 💻 Usage Instructions

### 1. Training the Model
To train the model from scratch, you need a training and validation dataset (`train.tsv`, `valid.tsv`). You can choose between `rope` or `rel_bias` for the positional encoding.

```bash
# Train using Rotary Position Embeddings (RoPE)
python train.py --train_file train.tsv --valid_file valid.tsv --epochs 10 --pos_encoding rope --save_dir checkpoints/rope_model

# Train using Relative Bias
python train.py --train_file train.tsv --valid_file valid.tsv --epochs 10 --pos_encoding rel_bias --save_dir checkpoints/rel_bias_model
```

*Other useful training arguments:* `--batch_size`, `--d_model`, `--nhead`, `--num_layers`, `--lr`.

### 2. Inference (Generating Translations)
Once you have trained the model and have a saved checkpoint (`.pt` file), you can generate translations on a test set (`test.tsv`). The `test.py` script supports three decoding strategies.

**Greedy Decoding:**
```bash
python test.py --ckpt checkpoints/rope_model/best.pt --test_file test.tsv --decoding greedy --out translations_greedy.txt
```

**Beam Search Decoding (Recommended for highest quality):**
```bash
python test.py --ckpt checkpoints/rope_model/best.pt --test_file test.tsv --decoding beam --beam_size 5 --out translations_beam.txt
```

**Top-K Sampling:**
```bash
python test.py --ckpt checkpoints/rope_model/best.pt --test_file test.tsv --decoding topk --topk 10 --out translations_topk.txt
```
