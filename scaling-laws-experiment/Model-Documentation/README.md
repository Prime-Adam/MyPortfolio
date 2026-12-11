# Clown3v6 Mixture-of-Experts Language Model

## Overview & Configurations

This is a custom decoder-only Mixture-of-Experts (MoE) language model built from scratch in PyTorch. Unlike my previous 124M GPT-2-style model, this project is built specifically for a scaling laws experiment where 4 models share the same architectural family but have different parameter counts. The models are scaled by adjusting their embedding dimensions, transformer depth, attention heads and expert hidden dimensions while keeping the number of experts, the number of active experts, the tokenizer and the context length constant.

One of the main reasons for using an MoE architecture is to increase the model's parameter capacity without requiring every feed-forward parameter to be activated for every token. Furthermore, this project incorporates several architectural choices that were not present in my previous model, such as grouped-query attention, rotary positional embeddings, pre-RMSNorm and gated feed-forward networks.

The exact configurations are as follows:

| Parameter/Setting | Model 1 | Model 2 | Model 3 | Model 4 |
|-------------------|--------:|--------:|--------:|--------:|
| Embedding Dimension | 576 | 768 | 1024 | 1536 |
| Transformer Layers | 12 | 12 | 16 | 20 |
| Query Heads | 8 | 12 | 16 | 24 |
| Key/Value Heads | 4 | 6 | 8 | 12 |
| Head Dimension | 64 | 64 | 64 | 64 |
| Expert Hidden Dimension | 480 | 1024 | 1536 | 1408 |
| Experts per Layer | 14 | 14 | 14 | 14 |
| Active Experts per Token per Layer | 2 | 2 | 2 | 2 |
| Vocabulary Size | 32,768 | 32,768 | 32,768 | 32,768 |
| Maximum Context Length | 2,048 | 2,048 | 2,048 | 2,048 |
| Total Parameters | 168,948,288 | 442,909,440 | 1,141,113,856 | 2,009,040,384 |
| Active Parameters (excluding tied embedding/head matrix) | 30,634,560 | 78,004,992 | 201,589,760 | 401,573,376 |
| Active Parameters (including tied embedding/head matrix) | 49,508,928 | 103,170,816 | 235,144,192 | 451,905,024 |

The following settings are shared under the same architectural design:

| Parameter/Setting | Value |
|-------------------|-------|
| Attention | Causal Grouped-Query Attention (GQA) |
| Feed-Forward Network | Top-2 MoE with SwiGLU experts |
| Router | FP32 softmax with expert selection bias |
| Expert Load Balancing | Auxiliary-loss-free bias adjustment |
| Positional Embedding | Rotary Positional Embeddings (RoPE) |
| RoPE Base | 10,000 |
| Normalisation | Pre-RMSNorm + final RMSNorm |
| RMSNorm Epsilon | 1e-6 |
| Weight Tying | Enabled |
| Linear Projection Biases | Disabled |
| Dropout | None |

The total parameter count includes all 14 experts in each transformer layer, whereas the active parameter count includes the shared attention, router and normalisation parameters together with only 2 experts per layer. 

## Model Weights

The pretrained weights of all 4 MoE models and the shared tokenizer are available on [Hugging Face](https://huggingface.co/ytyiury/Clown3).

## Dataset and preprocessing

Unlike my previous project where I used only FineWeb-Edu, this project uses a mixture of 7 different data sources. The reason for using a mixture is to provide the model with a wider range of knowledge and writing styles rather than relying entirely on educational web text. Furthermore, the inclusion of mathematical and programming data is intended to expose the model to more structured information and problem-solving patterns.

The training corpus is divided into two stages: pretraining and midtraining. During pretraining, the model is exposed to a mixture of educational web text, general web text, mathematics and code. During midtraining, the mixture is changed to include synthetic educational text, books and reasoning data in addition to the original sources. Midtraining still uses autoregressive next-token prediction rather than a supervised instruction-following objective.

The intended data allocation is as follows:

| Dataset | Pretraining | Midtraining | Total Target |
|---------|------------:|------------:|-------------:|
| FineWeb-Edu | 1,750,000,000 | 225,000,000 | 1,975,000,000 |
| DCLM | 1,575,000,000 | 225,000,000 | 1,800,000,000 |
| FineMath-4+ | 1,850,000,000 | 400,000,000 | 2,250,000,000 |
| Stack-Edu | 1,000,000,000 | 350,000,000 | 1,350,000,000 |
| Cosmopedia v2 | — | 675,000,000 | 675,000,000 |
| PG-19 | — | 225,000,000 | 225,000,000 |
| Natural Reasoning | — | 225,000,000 | 225,000,000 |
| **Total** | **6,175,000,000** | **2,325,000,000** | **8,500,000,000** |

**However, this mixture of training data from different data sources is only applied to the final Model 4. Because I have only found out about their benefits only after I finished pretraining the first 3 models. And since I had limited training compute units, I decided to incorporate that into the final 4th model.**

The same custom 32,768-token BPE tokenizer is reused across all 7 sources. A smaller vocabulary than the original GPT-2 vocabulary reduces the number of parameters in the embedding and output projection. However, the trade-off is that some words, code or mathematical expressions may require more tokens depending on the tokenizer's learned vocabulary.

The token IDs are stored in `uint16` format since all token IDs are below 32,768. This allows the entire training corpus to be stored in approximately 15.83 GiB rather than approximately 31.66 GiB using 32-bit integers. Before merging the data, the tokenizer SHA-256 checksum, vocabulary size, committed shard sizes and EOS convention are checked to make sure the different datasets are compatible.

During merging, the data sources are interleaved in units of approximately 262,144 tokens, with each unit ending at a complete document's EOS token (ID 0). Smaller units would improve the granularity of mixing but would also increase I/O overhead. Additionally, the merging process saves its progress at about every 25M tokens, so that, if the runtime shut down or got interrupted, it could resume from the previous saved ppoint. 

## Model Architecture and Design Decisions

1. **Causal Grouped-Query Attention (GQA):** Unlike the multi-head attention used in my previous GPT-2-style model, this model uses grouped-query attention where every 2 query heads share the same key and value head. For example, in Model 4, there are 24 query heads but only 12 key and value heads, each with a head dimension of 64.

The reason for using GQA is to reduce the number of parameters and the size of the key and value representations without reducing the number of query heads. For Model 4, the attention projections contain 7,077,888 parameters per layer compared with 9,437,184 for standard multi-head attention with the same embedding dimension and number of query heads. This saves 47,185,920 parameters across the 20 layers.

The trade-off is that query heads within the same group share key and value representations instead of having fully independent ones. 

Furthermore, the Q, K and V projections are fused into a single linear projection, and PyTorch's scaled dot-product attention (SDPA) is used with causal masking and GQA enabled. FlashAttention is preferred to reduce attention memory overhead, with an efficient fused attention kernel as a fallback.

2. **Pre-RMSNorm:** In my previous project, I used post-LayerNorm due to a misconception about the difference between pre-norm and post-norm. For this project, I changed the architecture to pre-normalisation so that the residual stream remains clean and gradients have a direct path through the residual connections.

   The structure of each transformer block is as follows:

   ```
   x = x + Attention(RMSNorm(x))
   x = x + MoE(RMSNorm(x))
   ```

   Furthermore, RMSNorm is used instead of LayerNorm. Unlike LayerNorm, RMSNorm does not subtract the mean of the activations and instead normalises them based on their root mean square. This makes the operation simpler while retaining control over the magnitude of activations. Then, a final RMSNorm is applied before the language modelling head.

3. **Rotary Positional Embeddings (RoPE):** Unlike the learned absolute positional embeddings from my previous model, RoPE is applied directly to the query and key representations by rotating pairs of their dimensions according to their token positions. This allows the attention scores to incorporate relative positional relationships without adding a trainable positional embedding matrix to the residual stream. The sine and cosine tables are computed in FP32 and cached in BF16 for positions up to 2,048. 

4. **Mixture-of-Experts Feed-Forward Network:** Instead of using a single dense feed-forward network in each transformer layer, this model uses 14 independent experts where only 2 are selected for each token. Every transformer block contains an MoE layer, and there are no additional always-active shared feed-forward experts.

For Model 4, each individual expert contains 6,488,064 parameters. Therefore, the 14 experts across all 20 layers account for 1,816,657,920 parameters, but only 259,522,560 expert parameters are selected for a given token across those layers.

The advantage of this design is that it gives the model more parameter capacity without requiring the computation of all 14 experts for each token. Different tokens can also be routed to different experts, which allows the experts to potentially learn different representations or specialise over the course of training. 

Although only 2 experts are active per token, all 14 experts still need to be stored in GPU memory along with their gradients and optimiser states during training. Furthermore, the attention layers remain dense, so activating 2 out of 14 experts does not reduce the overall computation by 7 times.

5. **SwiGLU Activation Function:** Instead of the GELU activation function used in my previous project, each expert uses a gated feed-forward network. The input is projected into an up representation and a gate representation. SiLU is then applied to the gate, and the result is multiplied element-wise with the up representation before being projected back to the original embedding dimension.

   ```
   hidden = up(x) * SiLU(gate(x))
   output = down(hidden)
   ```

   The reason for using this architecture is that the multiplicative gate allows the network to control which intermediate features are passed through. However, compared with a conventional two-projection MLP of the same hidden width, SwiGLU requires three weight matrices instead of two. Therefore, to convert from the non-gated to gated, we can use 8/3 for the hidden width. The gate and up projections are stored together in a single expert weight tensor.

6. **Top-2 Routing and Auxiliary-Loss-Free Load Balancing:** The router projects each token into 14 logits, one for each expert. Softmax is applied in FP32, and the top 2 experts are selected using the resulting probabilities and a separate expert-specific routing bias. The original probabilities of the selected experts, without the bias, are then renormalised so that their weights sum to 1 before being used to combine the expert outputs.

One of the problems with an MoE model is that a small number of experts could receive most of the tokens while the remaining experts receive very few. Instead of adding a separate auxiliary load-balancing loss to the language modelling objective, I used a non-trainable routing bias which is updated after each optimiser step.

   ```
   router_bias += gamma * sign(mean(expert_counts) - expert_counts)
   ```

The update rate (gamma) is 0.001. If an expert receives fewer tokens than the mean, its bias is increased, whereas an overloaded expert's bias is decreased. The reason for using this approach is to balance the routing independently of the cross-entropy loss. 


7. **Grouped Matrix Multiplication:** Instead of iterating through each expert with a Python loop, the token-expert assignments are sorted by expert ID. The token representations are then gathered into groups and processed using `torch.nn.functional.grouped_mm`. After the SwiGLU operation and down projection, the weighted expert outputs are accumulated back into their original token positions.

The reason for this is to reduce the overhead of launching separate matrix multiplications for each expert. Furthermore, static-shape `int32` routing counts and cumulative offsets are used to maintain compatibility with `torch.compile`. A kernel preflight checks whether the grouped operation requires a sentinel row, and a compatibility path is used when necessary.

The trade-off is that sorting, gathering, scattering and casting expert weights still introduce overhead compared with a conventional dense MLP. Additionally, this implementation depends on a PyTorch/CUDA build that supports grouped matrix multiplication.

8. **Weight Tying:** Similar to my previous project, the final language modelling head and the token embedding matrix share the same trainable weights. For Model 4, this saves 50,331,648 parameters compared with using two independent matrices. This reduces model storage and optimiser memory requirements, although the vocabulary projection itself still needs to be computed when predicting tokens.

9. **Weight Initialisation:** The token embedding, router and expert gate/up weights are initialised from a normal distribution with a standard deviation of 0.02. Furthermore, the expert down projection uses a smaller standard deviation of `0.02 / sqrt(2 * n_layers)` to limit the initial contribution of the MoE output to the residual stream in a deeper network. The attention projections retain PyTorch's default linear-layer initialisation. The RMSNorm weights are initialised to 1 and the routing biases to 0.

## Training Methodology

The training was divided into two sequential stages where the model first completed pretraining and then continued on the midtraining mixture. The learning rate follows one continuous schedule across both phases rather than being reset when midtraining starts.

For example, the exact training configurations used in the supplied Model 4 training notebook are as follows:

| Parameter/Setting | Value |
|-------------------|-------|
| Optimiser | Fused AdamW |
| AdamW Betas | (0.9, 0.95) |
| Peak Learning Rate | 3.5e-4 |
| Minimum Learning Rate | 3.5e-5 |
| Learning Rate Scheduler | Linear warmup + cosine decay |
| Warmup | 2% (436 steps) |
| Weight Decay | 0.1 for matrix/tensor weights; 0 for 1D parameters |
| Microbatch Size | 18 sequences |
| Gradient Accumulation | 20 microbatches |
| Effective Batch Size | 360 sequences |
| Maximum Sequence Length | 2,048 |
| Maximum Token Positions per Optimiser Step | 737,280 |
| Gradient Clipping | 1.0 |
| Loss Function | Cross-Entropy |
| Load-Balancing Bias Update Rate | 0.001 |
| Training Precision | BF16 mixed precision; FP32 master weights and optimiser |
| Epochs | 1 |
| Total Optimiser Steps | 21,824 |
| Hardware | NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) |
| Model Compilation | torch.compile (fullgraph=True, dynamic=False) |
| Activation Checkpointing | Every 4th transformer block (indices 0, 4, 8, 12, 16) |
| Cross-Entropy Chunk Size | 8,192 token positions |
| Evaluation Interval | 500 steps and end of epoch |
| Validation Sample Size | 128 sequences |
| Logging Interval | 250 steps (also first step of a phase) |
| Weights-only Checkpoint Interval | 1,000 steps |
| Full Checkpoint Interval | End of epoch |
| Random Seed | 42 |

**Note:** Due to computational limitations, model 4 was only trained for a single epoch whereas the first three models were trained for 2 epoches.

### Computational optimisations

BF16 mixed-precision training, fused AdamW, TF32 and PyTorch model compilation are used to improve computational efficiency. The main model parameters and optimiser states are retained in FP32 while the transformer activations and expert matrix multiplications use BF16. Furthermore, the router softmax is computed in FP32 to reduce the risk of numerical issues in the routing probabilities.

Since an MoE model with 2B total parameters has substantially higher memory requirements than its active parameter count would suggest, activation checkpointing is applied to every fourth block. This reduces the number of intermediate activations that need to be retained for backpropagation at the cost of recomputing part of the forward pass.

Another optimisation is the use of chunked cross-entropy. Instead of projecting every hidden representation in the microbatch into the full 32,768-token vocabulary at once, the representations are divided into chunks of 8,192 token positions. This avoids constructing one large FP32 logit tensor and reduces the size of individual temporary allocations. However, it requires multiple output projections and does not eliminate all of the memory needed for backpropagation.

Lastly, the merged training and validation files are copied from Google Drive to the local Colab SSD before training. NumPy memory maps and pinned CPU buffers are used to read the sequences and transfer them to the GPU without loading the entire corpus into RAM. This avoids repeated random reads over the Google Drive mount.

### Checkpointing and recovery

Similar to my previous project, checkpoints are used so that an interruption during training does not result in the loss of the entire run. However, there are two different types of checkpoints in this project.

| Checkpoint Type | Contents | Observed Size |
|-----------------|----------|--------------:|
| Weights-only | Model state, routing biases, training progress, configuration, history and RNG state | 8.04 GB |
| Full | All of the above together with the AdamW and scheduler states | 24.11 GB |

The weights-only checkpoint is updated every 1,000 steps to reduce storage and I/O overhead, while a full checkpoint is saved at the end of training. The trade-off is that a weights-only checkpoint cannot restore the AdamW momentum and variance estimates. In the supplied training run, the model resumed from a weights-only checkpoint, meaning that the learning rate and training position were restored but the AdamW moments were restarted from zero. Therefore, this should not be treated as an uninterrupted training trajectory when analysing the scaling experiment.


**For the Evaluation and Limitations, please see the README from Scaling Laws Experiment.**


