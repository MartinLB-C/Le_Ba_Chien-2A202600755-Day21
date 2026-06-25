# Lab 21 - Evaluation Report Draft

## 1. Setup

- Base model: `unsloth/Qwen2.5-3B-bnb-4bit`
- Dataset: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`
- Clean samples: 200 (180 train / 20 eval)
- max_seq_length: 1024 (p95 = 564, cap = 1024)
- GPU: Tesla T4, 15.6 GB VRAM
- Training time for 3 ranks: 11.15 minutes
- Training cost: $0 if using Kaggle GPU; otherwise compute from your actual GPU rate.

## 2. Rank Experiment Results

|   rank |   alpha |   trainable_params |   train_time_min |   peak_vram_gb |   eval_loss |   eval_perplexity |
|-------:|--------:|-------------------:|-----------------:|---------------:|------------:|------------------:|
|      8 |      16 |        1.8432e+06  |          3.66646 |        7.20334 |     1.53798 |           4.65518 |
|     16 |      32 |        3.6864e+06  |          3.78956 |        6.60357 |     1.50795 |           4.51746 |
|     64 |     128 |        1.47456e+07 |          3.69149 |        7.98636 |     1.47715 |           4.38046 |

Base eval loss = 1.8313, perplexity = 6.24.

## 3. Loss Curve Analysis

See `results/loss_curve_r16.png`.
Because eval-during-training is disabled on T4 to reduce OOM risk, the curve mainly shows training loss. Use final eval loss/perplexity for rank comparison.

## 4. Qualitative Comparison

See `results/qualitative_comparison.csv` for 5 side-by-side examples.

## 5. Conclusion ve Rank Trade-off

Rank 8 is the cheapest option and uses the fewest trainable parameters, but it gives the weakest perplexity in this run. Rank 64 gives the best perplexity, but it uses 4x more trainable parameters than rank 16 and higher VRAM. Rank 16 is the best ROI choice for this T4 lab because it improves clearly over rank 8 while staying much lighter than rank 64. For production or repeated experiments on a low-cost GPU, I would start with rank 16, then only move to rank 64 if evaluation shows a meaningful quality gain for the target domain.

## 6. What I Learned

- LoRA rank directly controls the number of trainable adapter parameters and affects the quality/cost trade-off.
- QLoRA 4-bit makes it practical to fine-tune a 3B model on a T4 GPU.
- Perplexity and qualitative examples are both needed because lower loss does not always mean better responses for every prompt.
