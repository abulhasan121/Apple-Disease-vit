# Hyperparameter Optimization Results

Full results from the 16-configuration grid search (5 epochs each).

| # | Pretrained | Activation | Model | Optimizer | Accuracy |
|---|---|---|---|---|---|
| 1  | imagenet21k | softmax | B16 | adam | 58.70% |
| 2  | imagenet21k | softmax | B16 | SGD  | 93.48% |
| 3  | imagenet21k | softmax | B32 | adam | 60.87% |
| 4  | imagenet21k | softmax | B32 | SGD  | 81.52% |
| 5  | imagenet21k | relu    | B16 | adam | 59.78% |
| 6  | imagenet21k | relu    | B16 | SGD  | 91.30% |
| 7  | imagenet21k | relu    | B32 | adam | 60.87% |
| 8  | imagenet21k | relu    | B32 | SGD  | 88.04% |
| 9  | imagenet21k+imagenet2012 | softmax | B16 | adam | 59.78% |
| 10 | imagenet21k+imagenet2012 | softmax | B16 | SGD  | **94.57%** ✅ |
| 11 | imagenet21k+imagenet2012 | softmax | B32 | adam | 60.87% |
| 12 | imagenet21k+imagenet2012 | softmax | B32 | SGD  | 86.96% |
| 13 | imagenet21k+imagenet2012 | relu    | B16 | adam | 64.13% |
| 14 | imagenet21k+imagenet2012 | relu    | B16 | SGD  | 83.70% |
| 15 | imagenet21k+imagenet2012 | relu    | B32 | adam | 63.04% |
| 16 | imagenet21k+imagenet2012 | relu    | B32 | SGD  | 78.26% |

## Key Findings

- **SGD consistently outperforms Adam** across all configurations (~30% gap)
- **ViT-B16 outperforms ViT-B32** (patch size 16 captures finer leaf texture details)
- **softmax activation** slightly better than relu for this task
- **imagenet21k+imagenet2012** dual pretrained weights give the best transfer learning base
- **Adam optimizer collapses** to ~60% regardless of other settings — likely LR sensitivity
