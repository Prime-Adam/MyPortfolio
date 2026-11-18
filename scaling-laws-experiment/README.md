# Scaling Laws Experiment

## Overview and Research Question

My research question was: 

Can the validation loss and perplexity of a larger Mixture-of-Experts language model be predicted using a power-law relationship fitted to three smaller models from the same architecture?

Scaling laws are a paradigm of machine learning, and I was curious about whether scaling trends in small MoE models could be extrapolated and predict the large models' trend. In this experiment, 3 models are used to predict a 4th model's loss and perplexity. For the models' architecture,  please see the Model Documentation. 

## Hypothesis

I hypothesised that increasing the active parameter count of MoE language models, while maintaining approximately consistent architecture (active/total param for MoE), and training token ratio of 1:20 would result in a predictable reduction in validation loss.

The relationship was assumed to follow a power law:

L(N)=aN^alpha

Where:

(L(N)) represents validation cross-entropy loss.

(N) represents the number of active parameters.

(a) and (alpha) are coefficients estimated from the experimental results.

By fitting a log-log regression using three smaller models, I expected that extrapolating their scaling trends, could predict Model 4's validation loss. The predicted perplexity could then be calculated using (PPL=e^L).

The experiment aims to investigate how accurately this relationship predicts the performance of a larger model beyond the observed training scales.

## Experimental Setup

The 4 MoE models were pretrained using the same architecture with similar active-to-total parameter ratios, compute-optimal training token ratio, and trained for 2 epochs. The exact numbers are as follows:

| Model | Active Parameters | Total Parameters | Unique Training Tokens | Epochs |
|-------|-------------------|------------------|------------------------|--------|
| Model 1 | 30.63M | 168.95M | 300M | 2 |
| Model 2 | 78.00M | 442.91M | 1B | 2 |
| Model 3 | 201.59M | 1.141B | 2B | 2 |
| Model 4 | 401.57M | 2.009B | 4B | 1 |

Disclaimer: Due to computational limitations, Model 4 was only trained on a single epoch.

## Methodology
For this experiment, the following step-by-step procedure is being used:
1. Collect the validation loss of 3 models after their pretraining
2. Validation loss and params are transformed from a curve into a linear one through a logarithmic transformation
3. Fit a straight line to the log-transformed data using least-squares regression to obtain the scaling coefficient and exponent
4. Substitute Model 4's parameter count into the equation to predict the validation loss
5. Evaluate the predicted loss against the actual loss.

However, since Model 4 was trained on one epoch, only the 1st epoch validation loss from the 3 models were used for the prediction. 

## Results and Analysis

The validation losses of the three smaller MoE models decreased as the active parameter count increased which suggests a relationship between increasing param count/total FLOPs decreases the validation loss. The exact validation losses of the 3 models are as follows.

| Model | 1st Epoch Valid Loss | 2nd Epoch Valid Loss | Final Perplexity |
|-------|-----------------|-----------------|------------|
| Model 1 | 3.7089 | 3.5136 | 33.57 |
| Model 2 | 3.3201 |3.1851 | 24.17 |
| Model 3 | 3.1089 | 2.9640 | 19.38 |

| Mode | 1st Epoch Valid Loss | 2nd Epoch Valid Loss | Final Perplexity |
|-------|-----------------|-----------------|------------|
| Predicted | 2.8924 | 2.7726 | 16.00 |
| Actual    | 2.8924 | 2.7726 | 16.00 |

## Limitations, and Future Improvements

Although the three smaller MoE models exhibited a consistent reduction in validation loss as their active parameter counts increased, several limitations affected the experimental design. A few noticeable ones include:

1. Limited Model samples: Using a larger number of models with different variations in sizes could help improve the regression and thus improve the prediction
2. Training consistency: Model 4 used a diverse dataset, and thus, this could have contributed to another uncontrolled variable that could influence the validation loss.

Future experiments should focus on staying consistent with the variables and investigate the effects of param counts, and diversity of datasets seperately. 

## Conclusion

To conclude, results demonstrate a consistent decrease in validation loss and perplexity across the three smaller MoE models as model size and training-token budgets increased. Using these observations, a power-law relationship was fitted to extrapolate the expected performance of Model 4. The extrapolated model substantially underestimated the actual validation loss of the larger MoE model. However, since the dataset mixture was used in Model 4, a clear conclusion should not be made. Despite the limitations, this experiment provided practical experience in MoE model scaling, experimental design, log-log regression, and the challenges of conducting controlled machine learning research under computational constraints.

Lastly, a question came to mind because of Model 4's observed validation loss: "Was the significant improvement caused by increased model parameters/total compute, or a more diverse dataset, or a combination of both?"

