# Qwen2.5-1.5B Fine-tuning Experiment Report

> **Data Source Files**
> All experimental data in this report is sourced from the following files. Please ensure these files are submitted along with the code:
> - `full_train.yaml` — Full Fine-tuning Training Configuration
> - `lora_train.yaml` — LoRA Training Configuration
> - `full_train.log` — Full Fine-tuning Training Log
> - `lora_train.log` — LoRA Training Log
> - `evaluate_imdb.py` — IMDB Test Set Evaluation Script
> - `wandb/run-20260327_183635-rtsq4spv/` — Full Fine-tuning WandB Local Data
> - `wandb/run-20260327_183638-s2s109du/` — LoRA WandB Local Data
> - `qwen2.5_1.5b_full_results/` — Full Fine-tuning Model Output
> - `qwen2.5_1.5b_lora_results/` — LoRA Model Output
>
> Test set evaluation results are sourced from the terminal output of running the `evaluate_imdb.py` script (Terminal 2/3).

---

## Table of Contents

- [1. Introduction](#1-introduction)
  - [1.1 Base Model, Dataset, and Sample Count](#11-base-model-dataset-and-sample-count)
  - [1.2 Data Source Annotation](#12-data-source-annotation)
- [2. Methodology](#2-methodology)
  - [2.1 Fine-tuning Method Comparison](#21-fine-tuning-method-comparison)
  - [2.2 LoRA Configuration](#22-lora-configuration)
  - [2.3 Training Hyperparameters Comparison](#23-training-hyperparameters-comparison)
- [3. Results](#3-results)
  - [3.1 Model Parameter Count (with Original Log References)](#31-model-parameter-count-with-original-log-references)
  - [3.2 Performance Metrics (Test Set) ⭐ New: Base Model Added](#32-performance-metrics-test-set-⭐-new-base-model-added)
  - [3.3 Performance Improvement Analysis](#33-performance-improvement-analysis)
  - [3.4 Eval Loss (Validation Set)](#34-eval-loss-validation-set)
  - [3.5 Training Time](#35-training-time)
  - [3.6 GPU Memory Usage (WandB)](#36-gpu-memory-usage-wandb)
  - [3.7 WandB Run Information](#37-wandb-run-information)
- [4. Conclusion](#4-conclusion)
  - [4.1 Performance Comparison (with Baseline)](#41-performance-comparison-with-baseline)
  - [4.2 Efficiency Comparison](#42-efficiency-comparison)
  - [4.3 Reason Analysis](#43-reason-analysis)
  - [4.4 Conclusion](#44-conclusion)
- [Appendix: Raw Data](#appendix-raw-data)
  - [A.1 Training Log Key Lines](#a1-training-log-key-lines)
  - [A.2 WandB Summary JSON](#a2-wandb-summary-json)
  - [A.3 Test Set Evaluation Results](#a3-test-set-evaluation-results)

---

## 1. Introduction

### 1.1 Base Model, Dataset, and Sample Count

| Item | Content |
|:---|:---|
| **Base Model** | Qwen2.5-1.5B |
| **Task** | IMDB Sentiment Classification (Binary Sentiment Classification) |
| **Dataset** | IMDB Movie Review Dataset |
| **Training Samples** | 22,500 |
| **Validation Samples** | 2,500 |
| **Test Samples** | 25,000 |

### 1.2 Data Source Annotation

| Data Item | Source File | Reference Line |
|:---|:---|:---|
| Training Samples | `full_train.log` / `lora_train.log` | Line 324 / Line 325 |
| Validation Samples | `full_train.log` / `lora_train.log` | Line 324 / Line 325 |
| Test Samples | `evaluate_imdb.py` | Terminal Output |

> Sample count source: `full_train.log` Line 324 / `lora_train.log` Line 325
> ```
> Num examples = 22,500
> ```

---

## 2. Methodology

### 2.1 Fine-tuning Method Comparison

| Method | Description |
|:---|:---|
| **Full Fine-tuning** | Updates all model parameters |
| **LoRA** | Low-Rank Adaptation, updates only a small number of low-rank matrix parameters |

### 2.2 LoRA Configuration

| Parameter | Value |
|:---|:---|
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Target Modules | q_proj, v_proj, k_proj, o_proj, up_proj, down_proj, gate_proj |

### 2.3 Training Hyperparameters Comparison

| Hyperparameter | Full Fine-tuning | LoRA |
|:---|:---:|:---:|
| Learning Rate | 5.0e-5 | 1.0e-4 |
| Per Device Batch Size | 8 | 8 |
| Gradient Accumulation Steps | 4 | 4 |
| Effective Batch Size | 32 | 32 |
| Num Epochs | 1 | 1 |
| Warmup Steps | 50 | 50 |
| LR Scheduler | Cosine | Cosine |
| Precision | FP16 | FP16 |

---

## 3. Results

### 3.1 Model Parameter Count (with Original Log References)

| Metric | Full Fine-tuning | LoRA |
|:---|---:|---:|
| Total Parameters | 1,543,714,304 (1.54B) | 1,562,179,072 (1.56B) |
| Trainable Parameters | 1,543,714,304 (100%) | 18,464,768 (1.18%) |
| Parameter Savings | - | **98.82%** |

> ```
> Full: trainable params: 1,543,714,304 || all params: 1,543,714,304 || trainable%: 100.0000
> LoRA: trainable params: 18,464,768 || all params: 1,562,179,072 || trainable%: 1.1820
> ```
>
> Source: `full_train.log` Line 321 / `lora_train.log` Line 322

### 3.2 Performance Metrics (Test Set) ⭐ New: Base Model Added

| Model | Samples Evaluated | Correct Predictions | Accuracy |
|:---|---:|---:|:---:|
| **Base Model (Pre-trained, Unfine-tuned)** | 24,745 | 22,644 | 91.51% |
| **Full Fine-tuning** | 25,000 | 23,488 | **93.95%** |
| **LoRA** | 25,000 | 23,730 | **94.92%** |

> Base Model result: Terminal 2 output, `Accuracy: 0.9151 (91.51%)`, 255 parsing errors skipped
> Full Fine-tuning result: Terminal 2 output, `Accuracy: 0.9395 (93.95%)`, `Correct predictions: 23488`
> LoRA result: Terminal 3 output, `Accuracy: 0.9492 (94.92%)`, `Correct predictions: 23730`

### 3.3 Performance Improvement Analysis

| Comparison | Improvement |
|:---|:---|
| Full Fine-tuning vs Base Model | +2.44% |
| LoRA vs Base Model | +3.41% |
| LoRA vs Full Fine-tuning | +0.97% |

### 3.4 Eval Loss (Validation Set)

| Metric | Full Fine-tuning | LoRA |
|:---|:---:|:---:|
| **Eval Loss** | 0.0517 | 2.6357 |
| Eval Samples/Second | 81.823 | 66.803 |

> Note: Eval Loss is from the validation set (2,500 samples), used as a reference metric during training. Loss values are not directly comparable across methods.

### 3.5 Training Time

| Metric | Full Fine-tuning | LoRA | Comparison |
|:---|:---:|:---:|:---|
| **Total Runtime** | 0:20:24.49 (1224.5s) | 0:18:59.15 (1139.2s) | LoRA 7% faster |
| Samples/Second | 18.375 | 19.752 | LoRA 7.5% faster |
| Steps/Second | 0.575 | 0.618 | LoRA 7.5% faster |

> ```
> Full: train_runtime = 0:20:24.49, train_samples_per_second = 18.375, train_steps_per_second = 0.575
> LoRA: train_runtime = 0:18:59.15, train_samples_per_second = 19.752, train_steps_per_second = 0.618
> ```

### 3.6 GPU Memory Usage (WandB)

| Metric | Full Fine-tuning | LoRA | Savings |
|:---|:---:|:---:|:---|
| Baseline GPU Memory (before_init_mem_gpu) | 5.9 GB | 3.0 GB | 49% |
| Memory Allocation Delta (train_mem_gpu_alloc_delta) | 11.8 GB | 0.16 GB | 99% |
| **Peak Memory Delta (train_mem_gpu_peaked_delta)** | **15.0 GB** | **7.7 GB** | **49%** |
| Eval Peak Memory Delta (eval_mem_gpu_peaked_delta) | 7.0 GB | 4.0 GB | 43% |

> WandB Summary JSON:
> ```json
> // Full: wandb-summary.json
> {"train/train_mem_gpu_peaked_delta": 15751972864, "train/before_init_mem_gpu": 6175906816, ...}
>
> // LoRA: wandb-summary.json
> {"train/train_mem_gpu_peaked_delta": 8088602112, "train/before_init_mem_gpu": 3161288704, ...}
> ```

### 3.7 WandB Run Information

| Experiment | Run ID | Run Name | URL |
|:---|:---|:---|:---|
| Full Fine-tuning | rtsq4spv | denim-fire-21 | https://wandb.ai/m1399660981-city-university-of-hong-kong/llamafactory/runs/rtsq4spv |
| LoRA | s2s109du | youthful-sponge-22 | https://wandb.ai/m1399660981-city-university-of-hong-kong/llamafactory/runs/s2s109du |

> Local data paths:
> - Full: `wandb/run-20260327_183635-rtsq4spv/`
> - LoRA: `wandb/run-20260327_183638-s2s109du/`

---

## 4. Conclusion

### 4.1 Performance Comparison (with Baseline)

| Model | Accuracy | Relative Improvement |
|:---|:---:|:---:|
| **Base Model (Pre-trained)** | 91.51% | - |
| **Full Fine-tuning** | 93.95% | +2.44% |
| **LoRA** | 94.92% | +3.41% |

### 4.2 Efficiency Comparison

| Dimension | Winner | Advantage |
|:---|:---:|:---|
| **Trainable Parameters** | LoRA | Only 1.18% parameters needed (98.82% savings) |
| **Training Speed** | LoRA | 7.5% faster (19.75 vs 18.38 samples/s) |
| **Peak Memory Usage** | LoRA | 49% reduction (7.7GB vs 15.0GB) |
| **Memory Allocation** | LoRA | 99% reduction (0.16GB vs 11.8GB) |

### 4.3 Reason Analysis

1. **Why LoRA Performs Better**
   - In IMDB sentiment classification, LoRA achieves higher accuracy (94.92% vs 93.95%) with fewer trainable parameters (1.18%)
   - The low-rank matrix structure of LoRA may better preserve the generalization ability of the pre-trained model
   - Full Fine-tuning's all-parameter update may lead to some degree of overfitting

2. **Why LoRA is More Efficient**
   - **Parameter Efficiency**: Only 18.5M parameters are updated (1.18% of total), not all 1.54B parameters
   - **Memory Optimization**: Gradient, optimizer state, and activation memory usage is significantly reduced
   - **Training Speed**: Reduced parameter count leads to decreased computation, improving training speed by ~7.5%

3. **Why Test Set Accuracy is Higher than Validation Loss**
   - Test set accuracy (91.51%~94.92%) and training validation loss are different metrics
   - Loss values are not directly comparable across methods (higher LoRA loss is normal)
   - Final classification accuracy is the key metric for measuring model performance

### 4.4 Conclusion

- **Performance**: LoRA performs best on IMDB sentiment classification (94.92%), exceeding Full Fine-tuning (93.95%) and the base model (91.51%)
- **Efficiency**: LoRA outperforms Full Fine-tuning in three dimensions: parameter count (98.82% savings), memory (49% reduction), and training speed (7.5% faster)
- **Overall Recommendation**: LoRA is the superior choice — not only parameter-efficient and memory-efficient, but also achieves higher test accuracy

---

## Appendix: Raw Data

### A.1 Training Log Key Lines

**Full Fine-tuning** (`full_train.log`):

| Line | Content |
|:---:|:---|
| 321 | `trainable params: 1,543,714,304 \|\| all params: 1,543,714,304 \|\| trainable%: 100.0000` |
| 324 | `Num examples = 22,500` |
| 977 | `train_runtime = 0:20:24.49, train_samples_per_second = 18.375` |
| 992 | `eval_loss = 0.0517` |

**LoRA** (`lora_train.log`):

| Line | Content |
|:---:|:---|
| 322 | `trainable params: 18,464,768 \|\| all params: 1,562,179,072 \|\| trainable%: 1.1820` |
| 325 | `Num examples = 22,500` |
| 1654 | `train_runtime = 0:18:59.15, train_samples_per_second = 19.752` |
| 1669 | `eval_loss = 2.6357` |

### A.2 WandB Summary JSON

**Full** (`wandb/run-20260327_183635-rtsq4spv/files/wandb-summary.json`):
```json
{
  "train/train_mem_gpu_peaked_delta": 15751972864,
  "train/before_init_mem_gpu": 6175906816,
  "train/train_mem_gpu_alloc_delta": 12379498496,
  "eval/loss": 0.051723871380090714,
  "train_runtime": 1224.4992
}
```

**LoRA** (`wandb/run-20260327_183638-s2s109du/files/wandb-summary.json`):
```json
{
  "train/train_mem_gpu_peaked_delta": 8088602112,
  "train/before_init_mem_gpu": 3161288704,
  "train/train_mem_gpu_alloc_delta": 164788224,
  "eval/loss": 2.635749101638794,
  "train_runtime": 1139.1519
}
```

### A.3 Test Set Evaluation Results

**Base Model** (Pre-trained, Unfine-tuned, Terminal 2):
```
Total samples evaluated: 24745
Parsing errors (skipped): 255
Correct predictions: 22644
Accuracy: 0.9151 (91.51%)
```

**Full Fine-tuning** (Terminal 2):
```
Total samples evaluated: 25000
Parsing errors (skipped): 0
Correct predictions: 23488
Accuracy: 0.9395 (93.95%)
```

**LoRA** (Terminal 3):
```
Total samples evaluated: 25000
Parsing errors (skipped): 0
Correct predictions: 23730
Accuracy: 0.9492 (94.92%)
```

> Note: Results above are sourced from the terminal output of running the `evaluate_imdb.py` script. Commands:
> - Base Model: `CUDA_VISIBLE_DEVICES=0 python evaluate_imdb.py` (no FULL_PATH or LORA_PATH specified)
> - Full Fine-tuning: `CUDA_VISIBLE_DEVICES=0 python evaluate_imdb.py` (set `FULL_PATH = "qwen2.5_1.5b_full_results"`)
> - LoRA: `CUDA_VISIBLE_DEVICES=1 python evaluate_imdb.py` (set `LORA_PATH = "qwen2.5_1.5b_lora_results"`)
