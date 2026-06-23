# Shakesformer

A GPT-style Transformer language model built from scratch in PyTorch, trained on the Tiny Shakespeare dataset. This project demonstrates the journey from a simple bigram baseline to a full self-attention-based Transformer architecture.

## Project Overview

Shakesformer implements a character-level language model that learns to generate Shakespeare-like text. The project is educational-first but production-minded — each component is implemented from first principles to build deep understanding of how Transformers work under the hood.

### Architecture Progression

**v1: Bigram Baseline** ✅ (Current)
- Simple lookup-table model: predicts next character using only the previous character
- Serves as a performance baseline to demonstrate why attention matters
- Fast training, generates gibberish — exactly as expected

**v2: Self-Attention Head** 🔄 (In Progress)
- Single attention head implementing scaled dot-product attention
- Allows model to attend to all previous positions with learned weights
- Introduces positional embeddings

**v3: Multi-Head Attention + Transformer Block** (Planned)
- Multiple parallel attention heads for diverse learned relationships
- Feed-forward networks for per-token computation
- Residual connections and layer normalization for deep training

**v4: Full Transformer** (Planned)
- Stacked Transformer blocks
- Full hyperparameter tuning
- Target: coherent multi-line Shakespeare generation

## Setup

### Requirements
- Python 3.8+
- PyTorch 1.9+
- CUDA 11+ (optional, for GPU acceleration)

### Installation

```bash
git clone https://github.com/Dineshv0311/Shakesformer.git
cd Shakesformer
pip install torch
```

### Get the Dataset

```bash
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Or it's already included in the repo.

## Training

```bash
python train.py
```

### Hyperparameters (configurable in `train.py`)
```python
batch_size = 32       # sequences processed in parallel
block_size = 8        # maximum context length for predictions
max_iters = 3000      # training iterations
learning_rate = 1e-2  # AdamW learning rate
eval_interval = 300   # evaluate every N steps
```

**Training time:** ~30 seconds on CPU, <5 seconds on GPU

## Generation

After training completes, the model auto-generates 500 tokens of text. To generate more:

```python
# In train.py, modify:
max_new_tokens = 2000  # increase this
```

**Early results (after 100 steps):**
```
hath hath hath hath hath hath hath...
```

**After full training:**
```
GROMIO: What's that?

KATHARINA: Ay, and a shrewd unhappy one too.
Thou hast ta'en much pains to prove my love;
```

*(Rough pattern emerges, but still repetitive — this is why attention matters)*

## Key Concepts Demonstrated

### 1. **Character-Level Tokenization**
- Every character (A-Z, a-z, punctuation, newline) is a token
- 65 unique characters → vocab_size = 65
- Simple encode/decode via dictionary lookup

### 2. **Bigram Prediction**
- Model learns P(next_char | current_char)
- Equivalent to a first-order Markov chain
- Zero long-range dependency modeling — demonstrates limitation elegantly

### 3. **The Training Loop**
```python
for epoch in epochs:
    loss = model(input, target)  # forward pass
    loss.backward()               # compute gradients
    optimizer.step()              # update weights
```

### 4. **Autoregressive Generation**
- Iteratively predict next token, sample from distribution, append to sequence
- This pattern persists in all future versions (same `generate()` method)

### 5. **Train/Val Split & Loss Evaluation**
- 90% train / 10% validation split
- Periodic `estimate_loss()` to catch overfitting
- Random batch sampling via `get_batch()`

## Project Structure

```
Shakesformer/
├── train.py              # Training loop + main script
├── input.txt             # Tiny Shakespeare dataset (1.1M chars)
├── README.md             # This file
├── .gitignore           # Standard Python ignores
└── (future)
    ├── model.py          # Full Transformer architecture
    ├── data.py           # Data loading utilities
    └── config.py         # Hyperparameter config
```

## Lessons & Insights

### Why This Project?
1. **From-scratch** implementation forces you to understand every line
2. **Progression** from dumb baseline → sophisticated architecture makes each addition's impact obvious
3. **Portfolio value** — shows you can implement foundational ML papers, not just apply libraries

### What You Learn Building This
- How neural networks actually learn (gradients, backprop, optimization)
- Why self-attention is clever (data-dependent, parallelizable, long-range)
- How positional encoding enables the model to understand token order
- The role of residual connections and layer normalization in deep networks
- Real debugging: tensor shape errors, NaN losses, sampling bugs

### The Bigram "Failure" is Educational
- Shows that 1-token memory = text with no structure
- Sets up next versions: each addition (attention, layers) improves quality
- Real ML is like this: baseline → iterate → improve

## Inspiration & References

- [Andrej Karpathy's "Let's Build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) — original notebook
- [Attention Is All You Need](https://arxiv.org/abs/1706.06360) — Vaswani et al., 2017
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) — Jay Alammar

## What's Next?

- [ ] v2: Single attention head implementation
- [ ] v3: Multi-head attention + Transformer block
- [ ] v4: Full stacked Transformer (4-8 layers)
- [ ] Benchmarking: compare quality at each stage
- [ ] Subword tokenization (BPE) for better realism
- [ ] Model checkpointing & inference-only mode
- [ ] Hyperparameter sweep with W&B logging

## Author

Built as part of the AI Engineer portfolio, targeting deep learning internships and placements.

---

**Status:** Early stage, actively building out. Current goal: v3 by end of week.

**Questions?** Open an issue or ping me on [LinkedIn](https://linkedin.com/in/dineshv0311).
