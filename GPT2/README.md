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
Initially, I planned to train the model on about 750M tokens. However, midway through training, I found out about the scaling law of compute-optimal token size. As a result, I continued training after 750M with an additional 1.25B tokens at a lower learning rate. Therefore, the exact token splits are as follows:

| Dataset Partition | Token Count |
|-------------------|-------------|
| Initial pretraining | 750,049,345 |
| Continued pretraining | 1,250,052,856 |
| Total training corpus | 2,000,102,201 |
| Total validation corpus | 105,526,317 |
