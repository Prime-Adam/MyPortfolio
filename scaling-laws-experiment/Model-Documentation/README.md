# Mixture-of-Experts Language Model Documentation

## Overview & Configurations

This model family is specifically built for the scaling laws experiment where 4 MoE models share the same architecture, such as grouped-query attention, rotary positional embeddings, RMSNorm, and sparsely activated feed-forward experts. However, they have different configurations and different parameter counts. The models were scaled by adjusting their embedding dimensions, transformer depth, attention heads and expert hidden dimensions while maintaining using the same architectural family.

The exact configurations are as follows:

| Parameter | Model 1 | Model 2 | Model 3 | Model 4 |
|-----------|--------:|--------:|--------:|--------:|
| Embedding dimension | 576 | 768 | 1024 | 1536 |
| Transformer layers | 12 | 12 | 16 | 20 |
| Query heads | 8 | 12 | 16 | 24 |
| KV heads | 4 | 6 | 8 | 12 |
| Head dimension | 64 | 64 | 64 | 64 |
| Expert hidden dimension | 480 | 1024 | 1536 | 1408 |
| Number of experts | 14 | 14 | 14 | 14 |
| Active experts (top-k) | 2 | 2 | 2 | 2 |
| Vocabulary size | 32768 | 32768 | 32768 | 32768 |
| Maximum context length | 2048 | 2048 | 2048 | 2048 |

