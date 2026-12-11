# GPT-2-style 124M Language Model

This is a custom decoder-only GPT-2-style model built from scratch using the open-source FineWeb-Edu 10BT dataset. 

The following are the weights and hyperparameters used in this project. 

| Parameter/Setting | Value |
|-------------------|-------------|
| Embedding Dimension | 768 |
| Feed-Forward Dimension | 3072 |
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

## Dataset and preprocessing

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

## Model Weights

The pretrained model weights are available on [Hugging Face](https://huggingface.co/ytyiury/GPT2_Small_Pretrained).

## Model Architecture and Design Decisions

1. Causal Multi-Head Self-Attention:
   The model uses causal multi-head self-attention to stay faithful to the original architecture. It uses 12 heads with a head dimension of 64. Furthermore, causal masking is used so that it prevents attending to future tokens. Multi-head attention is used to capture different relationships in the context. Additionally, for softmax and masking, PyTorch's scaled dot-product attention (SDPA) is used to take advantage of optimised GPU attention kernels.

2. Post-Layer Normalisation: Unlike GPT-2's pre-layer normalisation, this model uses post-layer normalisation. This was an oversight or a misconception on my part. Initially, I thought that y = LayerNorm(x + FF(x)) was actually a pre-norm. However, midway through training, I found out that the actual pre-norm is y = x + F(LayerNorm(x)). And I later learned that it's recommended to keep the residual stream clean. Furthermore, through a machine learning course, Stanford CS 336, I found out that although post-layer norm helps stabilize the activations throughout the network, it is more sensitive to changes, and learning gradient instability spikes can occur.

3. GELU Activation Function is used to stay faithful to the original GPT-2 architecture, although modern models prefer a gated one. The intermediate representation is expanded from 768 to 3,072 dimensions before being projected back to 768 dimensions.
4. Learned Absolute Positional Embeddings are used, which are added to the total token embeddings. Since this is my first project, I used this type of positional embedding as it is simple.
5. Weight Tying: The final transformer head and token embedding matrix share the same trainable weight which means less read/write and thus, this improves the optimisation. Furthermore, this reduces the model's param count by 38,597,376 which saves not only model storage but also v-ram training memory.  

## Training Methodology

Training was divided into two stages: initial pretraining and continued pretraining. And the exact training configurations are as follows:

| Parameter/Setting | Value |
|-------------------|-------|
| Optimiser | Fused AdamW |
| Initial Learning Rate | 3e-4 |
| Continued Pretraining Learning Rate | 1e-4 |
| Weight Decay | 0.01 |
| Learning Rate Scheduler (Continuation) | None (Constant Learning Rate) |
| Continuation Batch Size | 8 → 32 |
| Sequence Length | 1,024 |
| Tokens per Optimiser Step | 8,192 → 32,768 |
| Gradient Clipping | 1.0 |
| Loss Function | Cross-Entropy |
| Training Precision | BF16 Mixed Precision |
| Hardware | NVIDIA A100 40GB |
| Model Compilation | torch.compile |
| Evaluation Interval | 4,500 steps |
| Checkpoint Interval | 4,500 steps |

BF16 mixed-precision training, fused AdamW, and PyTorch model compilation were used to improve computational efficiency and reduce GPU memory requirements. For continued pretraining, the learning rate was reduced to accommodate further learning while lowering the risk of gradient instability. 
Lastly, checkpoints are used, and the weights are saved at intervals so that if the training is interrupted, not all of it will not be lost. 

## Evaluation and Results

During continued pretraining, the model was evaluated at intervals of 4,500 steps and at the end of each epoch. Cross-entropy loss was used to evaluate the model's next-token prediction, and perplexity was calculated by taking the exponential of the validation loss. The best results obtained are as follows:

| Metric | Value |
|--------|------:|
| Best validation loss | 3.3342 |
| Best perplexity | 28.05 |

## Limitations and Future Improvements

There are a few things that could be improved in future projects:

1. Normalisation: As mentioned earlier, I used post-layer normalisation due to a misconception. In future projects, pre-layer normalisation or pre-RMSNorm could be used instead to improve training stability.
2. Learning Rate Scheduler: Instead of using a constant learning rate during continued pretraining, a learning rate scheduler with warmup and decay could be used.
3. Dataset and Tokenizer: The model was only trained on FineWeb-Edu. It would be interesting to see how a more diverse dataset and a custom tokenizer would affect the model's performance.
4. Evaluation: Apart from validation loss and perplexity, the model could also be evaluated on different downstream tasks to better understand its capabilities.

## Conclusion

To conclude, I implemented and pretrained a 124M-parameter GPT-2-style language model from scratch using approximately 2 billion training tokens, with a best validation loss and perplexity of 3.3342 and 28.05, respectively. Since this was my first language model project, there were a few misconceptions and limitations in both the architecture and training methodology. However, through this project, I have gained practical experience in implementing the transformer architecture, dataset preprocessing, tokenisation and optimising the training process under computational constraints. Furthermore, the things I learned throughout this project can be applied to my future projects. 

