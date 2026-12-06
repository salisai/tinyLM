## Training results

| Metric | Value |
|---|---|
| Parameters | 15.59M |
| Tokens trained | 1.31B (84.1 tokens/param) |
| Steps | 10,000 × 131,072 tokens |
| Hardware | NVIDIA A10 (bfloat16) |
| Training time | 1.37 h |
| Throughput (median) | 267,146 tokens/s |
| Validation loss | 3.0492 |
| Validation perplexity | 21.10 |
| Bits per byte | 1.1253 |
| Next-token top-1 accuracy | 43.33% |

![Training overview](assets/plots/overview.png)

![loss](assets/plots/loss.png)

![perplexity](assets/plots/perplexity.png)

![lr](assets/plots/lr.png)

![grad_norm](assets/plots/grad_norm.png)

![throughput](assets/plots/throughput.png)

