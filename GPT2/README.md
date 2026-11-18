# GPT-2-style 124M Language Model

This is a custom decoder-only GPT-2-style model built from scratch using the open-source FineWeb-Edu 10BT dataset. 

The following are the weights and hyperparameters used in this project. 

| Parameter/Setting | Value |
|-------------------|-------|
| Embedding Dimension | 768 |
| Hidden Dimension | 3072 |
| MLP | GELU with tanh approximation |
| Attention Heads | 12 |
| Head Dimension | 64 |
| Transformer Layers | 12 |
| Context Length | 1024 |
| Training Corpus Size | 2B tokens |
| Tokenizer | Original GPT-2 BPE |
| Positional Embedding | Learned Absolute |
| Vocabulary Size | 50,257 |
| Normalisation | Post-LayerNorm |
| Dropout | 0.1 |
| Weight Tying | Enabled |
| Total Parameters | 124,439,808 |
