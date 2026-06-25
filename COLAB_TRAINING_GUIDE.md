# Colab Training Guide - Lab 21

## Notebook nen dung

Upload notebook nay len Colab:

```text
notebooks/Lab21_LoRA_Finetuning_T4_Optimized.ipynb
```

Khong nen upload ban goc neu muc tieu la train lai nhanh, vi ban goc co nhieu output/widget cu va luong cell train/eval tach roi de mat state hon.

## Cach chay tren Colab

1. Mo Google Colab.
2. `File > Upload notebook`.
3. Chon `notebooks/Lab21_LoRA_Finetuning_T4_Optimized.ipynb`.
4. `Runtime > Change runtime type > GPU`.
5. Chay tu tren xuong.

## Bien can biet trong cell Config

```python
MOUNT_DRIVE = False
QUICK_TEST = False
EVALUATE_BASE_MODEL = True
MAKE_ZIP = True
```

- `MOUNT_DRIVE = True`: luu adapter/results vao Google Drive, nen bat neu so bi Colab disconnect.
- `QUICK_TEST = True`: test flow nhanh, khong dung de nop bai.
- `EVALUATE_BASE_MODEL = True`: tinh base perplexity de report day du hon; neu can tiet kiem thoi gian thi doi thanh `False`.
- `MAKE_ZIP = True`: tao `lab21_artifacts.zip` de download.

## Output sau khi chay xong

Trong Colab, notebook se tao:

```text
/content/lab21_lora_t4_optimized/
+-- adapters/
|   +-- r8/
|   +-- r16/
|   +-- r64/
+-- results/
|   +-- rank_experiment_summary.csv
|   +-- qualitative_comparison.csv
|   +-- loss_curve_r16.png
|   +-- token_length_distribution.png
+-- REPORT_DRAFT.md
+-- lab21_artifacts.zip
```

Download `lab21_artifacts.zip`, sau do sua `REPORT_DRAFT.md` thanh `REPORT.md` va bo sung ten/MSSV, nhan xet qualitative.

## Cac toi uu da lam

- Import `unsloth` som truoc `transformers` de tranh mat toi uu CUDA.
- Gom train 3 rank vao mot loop co cleanup VRAM sau moi rank.
- Luu adapter va CSV partial sau moi rank de tranh mat ket qua neu Colab disconnect.
- Dataset co dedup, filter output qua ngan, va chuan hoa Alpaca format.
- Luu `loss_curve_r16.png` va CSV vao `results/`.
- Qualitative comparison tach base generation va fine-tuned generation thanh hai lan load model rieng, tranh viec base response bi adapter anh huong.
- Tao san `REPORT_DRAFT.md` va zip lightweight artifact.

## Neu bi OOM tren T4

Thu theo thu tu:

1. Doi `MAX_SEQ_CAP = 768` hoac `512`.
2. Doi `EVALUATE_BASE_MODEL = False`.
3. Giu `PER_DEVICE_TRAIN_BATCH_SIZE = 1`.
4. Neu van OOM o `r=64`, chay `r=16` va `r=8` truoc, sau do restart runtime va chay rieng `r=64`.
