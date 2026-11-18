# Scaling Laws Experiment

## Overview and Research Question

My research question was: 

Can the validation loss and perplexity of a larger Mixture-of-Experts language model be predicted using a power-law relationship fitted to three smaller models from the same architecture?

Scaling laws are a paradigm of machine learning, and I was curious about whether scaling trends in small MoE models could be extrapolated and predict the large models' trend. In this experiment, 3 models are used to predict a 4th model's loss and perplexity. For the models' architecture,  please click here. 

## Hypothesis

I hypothesised that increasing the active parameter count of MoE language models, while maintaining approximately consistent architectural and training-token ratios, would result in a predictable reduction in validation loss.

The relationship was assumed to follow a power law:

[
L(N)=aN^{-\alpha}
]

Where:

(L(N)) represents validation cross-entropy loss.

(N) represents the number of active parameters.

(a) and (\alpha) are coefficients estimated from the experimental results.

By fitting a log-log regression using three smaller models, I expected to extrapolate their scaling trend to predict Model 6's validation loss. The predicted perplexity could then be calculated using (PPL=e^L).

The experiment aims to investigate how accurately this relationship predicts the performance of a larger model beyond the observed training scales.
