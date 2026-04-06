# 🤖 Transformer from Scratch — NLP Assignment

A decoder-only **Transformer Language Model** built entirely from scratch using **PyTorch**, covering every component of the original "Attention Is All You Need" architecture — from sinusoidal positional encoding to autoregressive text generation.

> **Subject:** Natural Language Processing | **Author:** Bijay Kumar Yadav | **Roll No:** 23053545

---

## 📌 Architecture Pipeline

```
Token IDs → Embedding → Positional Encoding → Transformer Blocks × N → LayerNorm → Logits → Softmax
```

Each Transformer Block contains:
```
Input
  └─► LayerNorm → Multi-Head Self-Attention → Residual Add
  └─► LayerNorm → Feed-Forward Network      → Residual Add
  └─► Output
```

---

## 📂 Notebook Structure

| Section | Description |
|---------|-------------|
| 1. Imports | PyTorch, NumPy, Matplotlib setup |
| 2. Positional Encoding | Sinusoidal PE with heatmap visualization |
| 3. Scaled Dot-Product Attention | `softmax(QKᵀ / √d_k) · V` from scratch |
| 4. Multi-Head Self-Attention | Parallel attention heads with Q/K/V projections |
| 5. Feed-Forward Network | Position-wise two-layer FFN with ReLU |
| 6. Transformer Block | MHSA + FFN with residual connections + LayerNorm |
| 7. Full Transformer LM | Complete pipeline with causal masking |
| 8. Dataset Preparation | Character-level tokenization + batch generator |
| 9. Prediction Before Training | Untrained model output (baseline) |
| 10. Training Loop | Cross-entropy loss, AdamW, cosine scheduler |
| 11. Loss Curve | Train vs. validation loss plot |
| 12. Prediction After Training | Trained model text generation |
| 13. Temperature Sampling | Effect of temperature on generation diversity |
| 14. Attention Visualization | Self-attention weight heatmaps per layer/head |
| 15. Architecture Summary | Full pipeline diagram in text |
| 16. Before vs After | Side-by-side comparison |

---

## ⚙️ Model Configuration

| Hyperparameter | Value |
|----------------|-------|
| `d_model` | 128 |
| `num_heads` | 4 |
| `d_ff` (FFN size) | 512 |
| `num_layers` | 2 |
| `max_seq_len` | 256 |
| `dropout` | 0.1 |
| `optimizer` | AdamW |
| `scheduler` | CosineAnnealingLR |
| `training steps` | 1000 |

---

## 🔢 Key Equations

**Scaled Dot-Product Attention:**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Sinusoidal Positional Encoding:**
$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

**Layer Normalization + Residual:**
$$x = \text{LayerNorm}(x + \text{SubLayer}(x))$$

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch numpy matplotlib
```

### Run the Notebook

```bash
git clone https://github.com/bizay047/transformer-from-scratch.git
cd transformer-from-scratch
jupyter notebook transformer_from_scratch_BijayKumarYadav_23053545.ipynb
```

Run all cells top to bottom — no external datasets needed, the corpus is embedded in the notebook.

---

## 📊 Results

- The **untrained model** generates completely random characters (as expected).
- After **1000 training steps**, the model learns character-level patterns from the NLP corpus.
- **Temperature control** allows tuning between focused (low temp) and creative (high temp) generation.
- **Attention weight heatmaps** show how each head learns to attend to different positions.

---

## 🧩 Components Implemented from Scratch

- ✅ Sinusoidal Positional Encoding
- ✅ Scaled Dot-Product Self-Attention
- ✅ Multi-Head Attention (with Q, K, V weight matrices)
- ✅ Causal (autoregressive) masking
- ✅ Position-wise Feed-Forward Network
- ✅ Residual connections + Layer Normalization
- ✅ Weight tying (embedding ↔ output projection)
- ✅ Xavier weight initialization
- ✅ Autoregressive text generation with temperature sampling

---

## 📚 References

- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS 2017.*
- The Annotated Transformer — [nlp.seas.harvard.edu](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
- PyTorch Documentation — [pytorch.org](https://pytorch.org/docs/)

---

## 👤 Author

**Bijay Kumar Yadav**  
B.Tech CSE (AI & Data Analysis), KIIT University, Bhubaneswar  
📧 GitHub: [@bizay047](https://github.com/bizay047)  
🌐 Portfolio: [bizay047.github.io/myPortfolio](https://bizay047.github.io/myPortfolio/)

---

*Built as part of the Natural Language Processing course assignment — KIIT University, 2024–25*
