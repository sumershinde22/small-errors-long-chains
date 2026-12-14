# M3 checks: GSM-Symbolic and llama.cpp Q4_K_M (auto-generated 2026-12-13 15:45)

Made by `scripts/analyze_checks.py`. Accuracy changes are b-bit minus bf16 as proportions (-0.05 = 5 points lower).

## GSM-Symbolic (MLX; 50 templates x 8 instances per variant)

### Accuracy

| model | bits | variant | n | acc | ci_lo | ci_hi | followed_format | truncated | mean_tokens |
|---|---|---|---|---|---|---|---|---|---|
| 1.7B | 16 | main | 400 | 0.71 | 0.664 | 0.752 | 1 | 0 | 140 |
| 1.7B | 16 | p1 | 400 | 0.492 | 0.444 | 0.541 | 0.99 | 0.0025 | 194 |
| 1.7B | 16 | p2 | 400 | 0.282 | 0.241 | 0.329 | 0.995 | 0.005 | 246 |
| 1.7B | 4 | main | 400 | 0.542 | 0.494 | 0.591 | 1 | 0 | 130 |
| 1.7B | 4 | p1 | 400 | 0.37 | 0.324 | 0.418 | 0.998 | 0 | 175 |
| 1.7B | 4 | p2 | 400 | 0.165 | 0.132 | 0.205 | 0.995 | 0.01 | 223 |

Single-step reference, MMLU (1,000 questions, from the M2 run):

| model | bits | n | acc | ci_lo | ci_hi | d_acc | p |
|---|---|---|---|---|---|---|---|
| 1.7B | 4 | 1000 | 0.514 | 0.483 | 0.545 | -0.017 | 0.242 |
| 1.7B | 16 | 1000 | 0.531 | 0.5 | 0.562 |  |  |

### Paired 4-bit change per variant (95% CI: bootstrap over templates; exact McNemar)

retention = b-bit accuracy / bf16 accuracy.

| model | bits | variant | n | acc_bf16 | acc_b | change | change_lo | change_hi | retention | retention_lo | retention_hi | lost | gained | p_mcnemar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B | 4 | main | 400 | 0.71 | 0.542 | -0.168 | -0.235 | -0.1 | 0.764 | 0.661 | 0.857 | 79 | 12 | 2.99e-13 |
| 1.7B | 4 | p1 | 400 | 0.492 | 0.37 | -0.122 | -0.19 | -0.0475 | 0.751 | 0.626 | 0.892 | 79 | 30 | 2.96e-06 |
| 1.7B | 4 | p2 | 400 | 0.282 | 0.165 | -0.117 | -0.193 | -0.0474 | 0.584 | 0.397 | 0.796 | 70 | 23 | 1.1e-06 |

### Does the change grow with added clauses? (bootstrap over templates)

The points scale was planned; the retention scale was added after seeing the results (exploratory).

| model | bits | scale | contrast | diff | lo | hi | p_bootstrap |
|---|---|---|---|---|---|---|---|
| 1.7B | 4 | change (points) | p1 minus main | 0.045 | -0.02 | 0.128 | 0.212 |
| 1.7B | 4 | retention (ratio) | p1 minus main | -0.0128 | -0.127 | 0.129 | 0.847 |
| 1.7B | 4 | change (points) | p2 minus main | 0.05 | -0.025 | 0.12 | 0.202 |
| 1.7B | 4 | retention (ratio) | p2 minus main | -0.18 | -0.363 | 0.0294 | 0.09 |

### Conditional logit, strata = (template, instance)

| model | bits | term | coef | lo | hi | p |
|---|---|---|---|---|---|---|
| 1.7B | 4 | b4 | -1.11 | -1.48 | -0.736 | 5.34e-09 |
| 1.7B | 4 | p1 | -1.39 | -1.76 | -1.02 | 2.39e-13 |
| 1.7B | 4 | b4:p1 | 0.427 | -0.0673 | 0.922 | 0.0904 |
| 1.7B | 4 | p2 | -2.58 | -2.97 | -2.19 | 5.36e-38 |
| 1.7B | 4 | b4:p2 | 0.25 | -0.285 | 0.785 | 0.36 |

### Exploratory: by calculations in the reference solution (all versions pooled)

Steps = number of "=" in the dataset's reference solution. Added after seeing the per-version results. CIs: paired bootstrap over items.

| model | bits | ref_steps | n | acc_bf16 | acc_b | change | change_lo | change_hi | retention | retention_lo | retention_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B | 4 | 1-2 | 176 | 0.744 | 0.602 | -0.142 | -0.205 | -0.0795 | 0.809 | 0.73 | 0.887 |
| 1.7B | 4 | 3 | 208 | 0.774 | 0.625 | -0.149 | -0.207 | -0.0865 | 0.807 | 0.736 | 0.884 |
| 1.7B | 4 | 4 | 240 | 0.492 | 0.4 | -0.0917 | -0.163 | -0.0208 | 0.814 | 0.692 | 0.954 |
| 1.7B | 4 | 5 | 200 | 0.315 | 0.225 | -0.09 | -0.155 | -0.03 | 0.714 | 0.556 | 0.904 |
| 1.7B | 4 | 6-7 | 240 | 0.379 | 0.192 | -0.188 | -0.25 | -0.125 | 0.505 | 0.384 | 0.643 |
| 1.7B | 4 | 8+ | 136 | 0.221 | 0.0588 | -0.162 | -0.235 | -0.0882 | 0.267 | 0.107 | 0.476 |

Conditional logit, strata = item (same form as the main design's depth test):

| model | bits | term | coef | lo | hi | p |
|---|---|---|---|---|---|---|
| 1.7B | 4 | b4 | -1.23 | -2.18 | -0.287 | 0.0106 |
| 1.7B | 4 | b4:log2_steps | -0.00997 | -0.429 | 0.409 | 0.963 |


## llama.cpp: BF16 vs Q4_K_M, next to MLX bf16 vs 4-bit on the same items

In llama.cpp rows, bits=4 means Q4_K_M. The engines are compared side by side, never paired.

### 4-bit accuracy change per cell, both engines (p_holm: exact McNemar, Holm-corrected)

| model | family | format | depth | acc_bf16 [MLX] | acc_b [MLX] | change [MLX] | p_holm [MLX] | acc_bf16 [llama.cpp] | acc_b [llama.cpp] | change [llama.cpp] | p_holm [llama.cpp] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B | arith | cot | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| 1.7B | arith | cot | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| 1.7B | arith | cot | 4 | 1 | 0.95 | -0.05 | 0.00977 | 1 | 1 | 0 | 1 |
| 1.7B | arith | cot | 8 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| 1.7B | arith | cot | 12 | 0.99 | 0.94 | -0.05 | 0.0254 | 0.99 | 0.97 | -0.02 | 0.75 |
| 1.7B | arith | cot | 16 | 0.995 | 0.81 | -0.185 | 8.73e-11 | 0.995 | 0.98 | -0.015 | 1 |
| 1.7B | arith | direct | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| 1.7B | arith | direct | 2 | 0.485 | 0.535 | 0.05 | 1 | 0.485 | 0.355 | -0.13 | 0.00184 |
| 1.7B | arith | direct | 4 | 0.025 | 0.02 | -0.005 | 1 | 0.03 | 0.02 | -0.01 | 1 |
| 1.7B | arith | direct | 8 | 0.01 | 0.015 | 0.005 | 1 | 0.01 | 0 | -0.01 | 1 |
| 1.7B | arith | direct | 12 | 0 | 0.005 | 0.005 | 1 | 0 | 0 | 0 | 1 |
| 1.7B | arith | direct | 16 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| 1.7B | boxes | cot | 1 | 0.98 | 0.99 | 0.01 | 1 | 0.98 | 0.99 | 0.01 | 1 |
| 1.7B | boxes | cot | 2 | 0.955 | 0.975 | 0.02 | 1 | 0.955 | 0.95 | -0.005 | 1 |
| 1.7B | boxes | cot | 4 | 0.895 | 0.895 | 0 | 1 | 0.9 | 0.88 | -0.02 | 1 |
| 1.7B | boxes | cot | 8 | 0.825 | 0.79 | -0.035 | 1 | 0.835 | 0.74 | -0.095 | 0.033 |
| 1.7B | boxes | cot | 12 | 0.745 | 0.535 | -0.21 | 5.03e-07 | 0.745 | 0.655 | -0.09 | 0.0793 |
| 1.7B | boxes | cot | 16 | 0.62 | 0.345 | -0.275 | 2.99e-07 | 0.61 | 0.485 | -0.125 | 0.0158 |
| 1.7B | boxes | direct | 1 | 0.555 | 0.6 | 0.045 | 0.939 | 0.575 | 0.42 | -0.155 | 7.4e-07 |
| 1.7B | boxes | direct | 2 | 0.385 | 0.365 | -0.02 | 1 | 0.395 | 0.36 | -0.035 | 1 |
| 1.7B | boxes | direct | 4 | 0.21 | 0.165 | -0.045 | 0.816 | 0.225 | 0.15 | -0.075 | 0.0534 |
| 1.7B | boxes | direct | 8 | 0.185 | 0.175 | -0.01 | 1 | 0.18 | 0.15 | -0.03 | 1 |
| 1.7B | boxes | direct | 12 | 0.21 | 0.2 | -0.01 | 1 | 0.21 | 0.18 | -0.03 | 1 |
| 1.7B | boxes | direct | 16 | 0.225 | 0.245 | 0.02 | 1 | 0.23 | 0.245 | 0.015 | 1 |

### Depth interaction per engine (conditional logit; x_log2N < 0: the penalty grows with depth)

| engine | model | family | format | bits | term | coef | lo | hi | p | discordant |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX | 1.7B | arith | cot | 4 | main | -4.11 | -14.1 | 5.85 | 0.419 |  |
| MLX | 1.7B | arith | cot | 4 | x_log2N | 0.0135 | -2.71 | 2.74 | 0.992 |  |
| MLX | 1.7B | arith | direct | 4 | main | 0.298 | -0.789 | 1.39 | 0.591 |  |
| MLX | 1.7B | arith | direct | 4 | x_log2N | 0.0261 | -0.728 | 0.78 | 0.946 |  |
| MLX | 1.7B | boxes | cot | 4 | main | 1.55 | 0.405 | 2.7 | 0.00801 |  |
| MLX | 1.7B | boxes | cot | 4 | x_log2N | -0.725 | -1.06 | -0.388 | 2.46e-05 |  |
| MLX | 1.7B | boxes | direct | 4 | main | 0.0677 | -0.455 | 0.591 | 0.8 |  |
| MLX | 1.7B | boxes | direct | 4 | x_log2N | -0.0489 | -0.242 | 0.144 | 0.619 |  |
| llama.cpp | 1.7B | arith | cot | 4 | excluded |  |  |  |  | 7 |
| llama.cpp | 1.7B | arith | direct | 4 | main | -0.921 | -2.64 | 0.8 | 0.294 |  |
| llama.cpp | 1.7B | arith | direct | 4 | x_log2N | -0.193 | -1.59 | 1.21 | 0.787 |  |
| llama.cpp | 1.7B | boxes | cot | 4 | main | 0.199 | -0.684 | 1.08 | 0.659 |  |
| llama.cpp | 1.7B | boxes | cot | 4 | x_log2N | -0.273 | -0.547 | -4.13e-06 | 0.05 |  |
| llama.cpp | 1.7B | boxes | direct | 4 | main | -1.6 | -2.23 | -0.968 | 6.76e-07 |  |
| llama.cpp | 1.7B | boxes | direct | 4 | x_log2N | 0.399 | 0.173 | 0.625 | 0.000536 |  |

### Per-step error rate (step-by-step answers)

| engine | model | family | bits | n_items | events | steps_at_risk | eps | eps_lo | eps_hi | eps_bf16_same_items | d_eps | d_lo | d_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLX | 1.7B | arith | 16 | 1200 | 3 | 8571 | 0.00035 | 0 | 0.00082 |  |  |  |  |
| MLX | 1.7B | arith | 4 | 1200 | 61 | 8056 | 0.00757 | 0.00574 | 0.00943 | 0.00035 | 0.00722 | 0.00545 | 0.00908 |
| MLX | 1.7B | boxes | 16 | 1200 | 347 | 6375 | 0.0544 | 0.0491 | 0.0605 |  |  |  |  |
| MLX | 1.7B | boxes | 4 | 1200 | 494 | 5222 | 0.0946 | 0.0873 | 0.102 | 0.0544 | 0.0402 | 0.0328 | 0.0475 |
| llama.cpp | 1.7B | arith | 16 | 1200 | 3 | 8571 | 0.00035 | 0 | 0.00082 |  |  |  |  |
| llama.cpp | 1.7B | arith | 4 | 1200 | 11 | 8521 | 0.00129 | 0.000584 | 0.00213 | 0.00035 | 0.000941 | 0.000351 | 0.00165 |
| llama.cpp | 1.7B | boxes | 16 | 1200 | 343 | 6400 | 0.0536 | 0.0484 | 0.0595 |  |  |  |  |
| llama.cpp | 1.7B | boxes | 4 | 1200 | 454 | 5439 | 0.0835 | 0.0759 | 0.0915 | 0.0536 | 0.0299 | 0.0223 | 0.0375 |

### Error types (step-by-step chains)

| engine | model | bits | family | instruction | carry | execution | format | final | chains |
|---|---|---|---|---|---|---|---|---|---|
| MLX | 1.7B | 4 | arith | 49 | 0 | 2 | 10 | 0 | 1200 |
| MLX | 1.7B | 4 | boxes | 175 | 79 | 240 | 0 | 15 | 1200 |
| MLX | 1.7B | 16 | arith | 3 | 0 | 0 | 0 | 0 | 1200 |
| MLX | 1.7B | 16 | boxes | 55 | 142 | 150 | 0 | 24 | 1200 |
| llama.cpp | 1.7B | 4 | arith | 11 | 0 | 0 | 0 | 0 | 1200 |
| llama.cpp | 1.7B | 4 | boxes | 38 | 96 | 320 | 0 | 28 | 1200 |
| llama.cpp | 1.7B | 16 | arith | 3 | 0 | 0 | 0 | 0 | 1200 |
| llama.cpp | 1.7B | 16 | boxes | 54 | 139 | 150 | 0 | 25 | 1200 |

### Same item, same nominal precision: how often the two engines agree

| comparison | family | format | n | same_verdict | same_answer |
|---|---|---|---|---|---|
| bf16 (MLX) vs bf16 (llama.cpp) | arith | cot | 1200 | 1 | 1 |
| bf16 (MLX) vs bf16 (llama.cpp) | arith | direct | 1200 | 0.998 | 0.892 |
| bf16 (MLX) vs bf16 (llama.cpp) | boxes | cot | 1200 | 0.984 | 0.977 |
| bf16 (MLX) vs bf16 (llama.cpp) | boxes | direct | 1200 | 0.989 | 0.973 |
| 4-bit RTN g64 (MLX) vs Q4_K_M (llama.cpp) | arith | cot | 1200 | 0.952 | 0.951 |
| 4-bit RTN g64 (MLX) vs Q4_K_M (llama.cpp) | arith | direct | 1200 | 0.928 | 0.325 |
| 4-bit RTN g64 (MLX) vs Q4_K_M (llama.cpp) | boxes | cot | 1200 | 0.778 | 0.708 |
| 4-bit RTN g64 (MLX) vs Q4_K_M (llama.cpp) | boxes | direct | 1200 | 0.796 | 0.481 |

