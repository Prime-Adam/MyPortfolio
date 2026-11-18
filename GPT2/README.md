# GPT-2-style 124M Language Model

This is a custom decoder-only GPT-2-style model built from scratch using the open-source FineWeb-Edu 10BT dataset. 

The following are the weights and hyperparameters used in this project. 

| Parameter/Setting | Value |
|-------------------|-------------|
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

##Dataset and preprocessing

The model was pre-trained on the FineWeb-Edu sample 10BT dataset because of its filtered educational content. However, due to computational constraints, only 2 billion tokens were used to train the model. The dataset was streamed from Hugging Face with an English confidence score of 0.95. 
This project also reused the original GPT-2 BPE tokenizer because it is simple and effective at a subword level, which balances the trade-off between vocab size and sequence length. 
Initially, I planned to train the model on about 750M tokens. However, midway through training, I found out about the scaling law of compute-optimal token size. As a result, I continued training after 750M with an additional 1.25B tokens at a lower learning rate. The train/valid ratio is approximately 95/5. Therefore, the exact token splits are as follows:

| Dataset Partition | Token Count |
|-------------------|-------------|
| Initial pretraining | 750,049,345 |
| Continued pretraining | 1,250,052,856 |
| Total training corpus | 2,000,102,201 |
| Total validation corpus | 105,526,317 |

During training, the tokenised corpus was divided into segments of 1,024 context tokens. Input sequences and their corresponding targets were constructed by shifting the target sequence one token forward to enable autoregressive next-token prediction.

##Model Architecture and Design Decisions

1. Causal Multi-Head Self-Attention:
   The model uses causal multi-head self-attention to stay faithful to the original architecture. It uses 12 heads with a head dimension of 64. Furthermore, causal masking is used so that it prevents attending to future tokens. Multi-head attention is used to capture different relationships in the context. Additionally, for softmax and masking, PyTorch's scaled dot-product attention (SDPA) is used to take advantage of optimised GPU attention kernels.

2. Post-Layer Normalisation: Unlike GPT-2's pre-layer normalisation, this model uses post-layer normalisation. This was an oversight or a misconception on my part. Initially, I thought that \(y=\operatorname{LN}(x+F(x))\)
