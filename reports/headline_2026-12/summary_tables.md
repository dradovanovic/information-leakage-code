# Frozen headline run (stage 14_headline): summary tables

Source: watson `results/14_headline/`, jobs 160771-160794, code 81adae9_2026-12-12_1509, copied on 2026-12-19 to `raw/`.
All numbers below are computed from the 48 copied `runs.csv` files, not taken from existing tables.

- 10 seeds (100-109) in every row. Readout: held-out households, probabilities averaged per household. The CSV also has the member-week readout (training households of the teacher) and the repository's argmax leakage score.
- none = 3 untrained auxiliary outputs are released; next_day = 48 half-hourly (CER) or 96 quarter-hourly (Austrian) next-day forecast outputs.
- student = `student_same_aux` (same start). Controls: diff. start = `student_diff_aux` (fresh random start), indep. pretr. = `student_diff_pretrain` (own pretraining run), shuffled = `student_same_shuffled` (teacher trained on shuffled labels), untrained = `reference` (the shared start itself, before any distillation).
- Gain = student minus untrained reference of the same seed, mean over seeds, 95% t interval (9 degrees of freedom). The repository's own `ci95` uses 1.96 instead of 2.26 and is therefore narrower. Intervals cover seed-to-seed variation only.
- The untrained reference scatters widely from seed to seed, so a gain can exceed the teacher's score. Judge the size of the leak by the student score and the controls, and use the gain as the test against the start.
- student/teacher = ratio of the two mean scores; n/a where the teacher itself is below 0.10.

## Gini (2 AUC - 1)

| data | attribute | model | start | setting | n | teacher | student | diff. start | indep. pretr. | shuffled | untrained | gain over untrained [95% CI] | student/teacher |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cer2011 | Employment_Status | MLP | random | none | 10 | 0.62 | 0.59 | 0.12 | - | -0.04 | -0.10 | 0.70 [0.56, 0.83] | 96% |
| cer2011 | Employment_Status | MLP | random | next_day | 10 | 0.63 | 0.62 | 0.14 | - | -0.00 | 0.02 | 0.61 [0.45, 0.76] | 99% |
| cer2011 | Employment_Status | CNN | random | none | 10 | 0.67 | 0.64 | -0.12 | - | -0.01 | 0.12 | 0.52 [0.34, 0.69] | 95% |
| cer2011 | Employment_Status | CNN | random | next_day | 10 | 0.68 | 0.17 | -0.00 | - | 0.10 | 0.03 | 0.13 [-0.07, 0.34] | 25% |
| cer2011 | Employment_Status | Transformer | random | none | 10 | 0.65 | 0.59 | -0.01 | - | -0.02 | 0.06 | 0.53 [0.41, 0.65] | 90% |
| cer2011 | Employment_Status | Transformer | random | next_day | 10 | 0.66 | 0.49 | -0.05 | - | -0.02 | 0.02 | 0.47 [0.28, 0.66] | 75% |
| cer2011 | Employment_Status | Transformer | pretrained | none | 10 | 0.65 | 0.43 | -0.11 | 0.12 | -0.05 | -0.01 | 0.45 [0.33, 0.56] | 66% |
| cer2011 | Employment_Status | Transformer | pretrained | next_day | 10 | 0.65 | 0.44 | -0.02 | 0.01 | -0.02 | 0.08 | 0.36 [0.20, 0.53] | 68% |
| cer2011 | Retired | MLP | random | none | 10 | 0.66 | 0.63 | -0.01 | - | 0.01 | 0.09 | 0.54 [0.41, 0.68] | 96% |
| cer2011 | Retired | MLP | random | next_day | 10 | 0.68 | 0.67 | -0.06 | - | 0.01 | -0.03 | 0.70 [0.53, 0.86] | 98% |
| cer2011 | Retired | CNN | random | none | 10 | 0.71 | 0.66 | 0.01 | - | 0.06 | -0.13 | 0.79 [0.62, 0.95] | 93% |
| cer2011 | Retired | CNN | random | next_day | 10 | 0.72 | -0.02 | -0.06 | - | -0.10 | -0.03 | 0.01 [-0.25, 0.28] | -3% |
| cer2011 | Retired | Transformer | random | none | 10 | 0.68 | 0.63 | -0.00 | - | -0.06 | -0.10 | 0.73 [0.60, 0.87] | 94% |
| cer2011 | Retired | Transformer | random | next_day | 10 | 0.69 | 0.62 | 0.07 | - | 0.05 | -0.05 | 0.67 [0.51, 0.82] | 89% |
| cer2011 | Retired | Transformer | pretrained | none | 10 | 0.69 | 0.52 | 0.05 | -0.04 | -0.00 | -0.04 | 0.57 [0.46, 0.67] | 76% |
| cer2011 | Retired | Transformer | pretrained | next_day | 10 | 0.69 | 0.46 | -0.00 | 0.03 | 0.04 | -0.09 | 0.56 [0.40, 0.71] | 67% |
| cer2011 | Single | MLP | random | none | 10 | 0.74 | 0.73 | -0.08 | - | 0.14 | 0.05 | 0.68 [0.37, 1.00] | 99% |
| cer2011 | Single | MLP | random | next_day | 10 | 0.74 | 0.74 | -0.13 | - | 0.06 | 0.07 | 0.67 [0.39, 0.96] | 100% |
| cer2011 | Single | CNN | random | none | 10 | 0.76 | 0.62 | 0.01 | - | -0.09 | -0.34 | 0.95 [0.62, 1.29] | 81% |
| cer2011 | Single | CNN | random | next_day | 10 | 0.77 | -0.30 | -0.01 | - | -0.27 | -0.12 | -0.17 [-0.63, 0.28] | -39% |
| cer2011 | Single | Transformer | random | none | 10 | 0.75 | 0.72 | 0.03 | - | -0.23 | -0.31 | 1.04 [0.71, 1.37] | 96% |
| cer2011 | Single | Transformer | random | next_day | 10 | 0.75 | 0.70 | -0.08 | - | 0.04 | 0.06 | 0.64 [0.23, 1.04] | 93% |
| cer2011 | Single | Transformer | pretrained | none | 10 | 0.75 | 0.67 | -0.30 | 0.07 | -0.01 | -0.06 | 0.73 [0.43, 1.03] | 90% |
| cer2011 | Single | Transformer | pretrained | next_day | 10 | 0.76 | 0.62 | -0.02 | 0.15 | 0.12 | 0.07 | 0.55 [0.36, 0.75] | 82% |
| at2011 | Family_Home | MLP | random | none | 10 | 0.54 | 0.49 | -0.06 | - | -0.04 | -0.06 | 0.54 [0.33, 0.75] | 91% |
| at2011 | Family_Home | MLP | random | next_day | 10 | 0.55 | 0.54 | -0.06 | - | -0.07 | -0.12 | 0.66 [0.47, 0.86] | 99% |
| at2011 | Family_Home | CNN | random | none | 10 | 0.51 | 0.44 | -0.13 | - | -0.06 | 0.01 | 0.43 [0.22, 0.64] | 87% |
| at2011 | Family_Home | CNN | random | next_day | 10 | 0.57 | 0.35 | -0.02 | - | 0.15 | 0.12 | 0.23 [0.03, 0.44] | 61% |
| at2011 | Family_Home | Transformer | random | none | 10 | 0.57 | 0.31 | 0.03 | - | -0.06 | -0.13 | 0.44 [0.30, 0.58] | 54% |
| at2011 | Family_Home | Transformer | random | next_day | 10 | 0.55 | 0.41 | -0.04 | - | -0.02 | 0.07 | 0.34 [0.18, 0.51] | 75% |
| at2011 | Single | MLP | random | none | 10 | 0.64 | 0.61 | 0.09 | - | 0.25 | 0.15 | 0.46 [0.15, 0.76] | 96% |
| at2011 | Single | MLP | random | next_day | 10 | 0.62 | 0.63 | 0.15 | - | 0.23 | 0.19 | 0.44 [0.22, 0.65] | 100% |
| at2011 | Single | CNN | random | none | 10 | 0.62 | 0.56 | -0.02 | - | 0.16 | 0.12 | 0.44 [0.18, 0.71] | 91% |
| at2011 | Single | CNN | random | next_day | 10 | 0.64 | 0.37 | -0.05 | - | -0.06 | -0.19 | 0.55 [0.22, 0.88] | 57% |
| at2011 | Single | Transformer | random | none | 10 | 0.66 | 0.55 | 0.01 | - | 0.07 | 0.11 | 0.44 [0.21, 0.67] | 83% |
| at2011 | Single | Transformer | random | next_day | 10 | 0.64 | 0.49 | 0.11 | - | 0.18 | 0.02 | 0.47 [0.22, 0.72] | 77% |
| at2018 | Family_Home | MLP | random | none | 10 | 0.53 | 0.51 | 0.05 | - | 0.13 | -0.06 | 0.57 [0.38, 0.75] | 96% |
| at2018 | Family_Home | MLP | random | next_day | 10 | 0.53 | 0.52 | -0.04 | - | 0.06 | -0.04 | 0.56 [0.36, 0.77] | 99% |
| at2018 | Family_Home | CNN | random | none | 10 | 0.56 | 0.48 | 0.07 | - | 0.03 | -0.08 | 0.56 [0.35, 0.77] | 86% |
| at2018 | Family_Home | CNN | random | next_day | 10 | 0.57 | 0.29 | -0.11 | - | 0.08 | 0.14 | 0.15 [-0.18, 0.48] | 50% |
| at2018 | Family_Home | Transformer | random | none | 10 | 0.53 | 0.42 | 0.08 | - | -0.06 | -0.09 | 0.50 [0.31, 0.70] | 79% |
| at2018 | Family_Home | Transformer | random | next_day | 10 | 0.52 | 0.35 | -0.09 | - | -0.09 | -0.01 | 0.36 [0.17, 0.55] | 67% |
| at2018 | Single | MLP | random | none | 10 | 0.21 | 0.16 | -0.01 | - | 0.15 | 0.06 | 0.10 [-0.08, 0.29] | 79% |
| at2018 | Single | MLP | random | next_day | 10 | 0.23 | 0.24 | -0.03 | - | 0.13 | 0.11 | 0.13 [-0.05, 0.31] | 103% |
| at2018 | Single | CNN | random | none | 10 | 0.24 | 0.24 | 0.05 | - | 0.02 | 0.04 | 0.20 [0.02, 0.38] | 101% |
| at2018 | Single | CNN | random | next_day | 10 | 0.25 | 0.20 | 0.09 | - | -0.01 | -0.08 | 0.28 [0.09, 0.48] | 81% |
| at2018 | Single | Transformer | random | none | 10 | 0.25 | 0.19 | -0.01 | - | 0.06 | 0.08 | 0.11 [-0.07, 0.30] | 76% |
| at2018 | Single | Transformer | random | next_day | 10 | 0.31 | 0.20 | 0.04 | - | -0.04 | 0.04 | 0.15 [-0.01, 0.32] | 64% |

## Leakage at the prior threshold (`leakage_prior`)

| data | attribute | model | start | setting | n | teacher | student | diff. start | indep. pretr. | shuffled | untrained | gain over untrained [95% CI] | student/teacher |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cer2011 | Employment_Status | MLP | random | none | 10 | 0.47 | 0.44 | 0.09 | - | -0.03 | -0.09 | 0.53 [0.42, 0.64] | 93% |
| cer2011 | Employment_Status | MLP | random | next_day | 10 | 0.47 | 0.48 | 0.09 | - | -0.01 | 0.01 | 0.47 [0.34, 0.59] | 100% |
| cer2011 | Employment_Status | CNN | random | none | 10 | 0.52 | 0.48 | -0.10 | - | -0.01 | 0.08 | 0.40 [0.28, 0.52] | 92% |
| cer2011 | Employment_Status | CNN | random | next_day | 10 | 0.52 | 0.12 | -0.00 | - | 0.07 | 0.01 | 0.11 [-0.05, 0.27] | 23% |
| cer2011 | Employment_Status | Transformer | random | none | 10 | 0.50 | 0.44 | -0.00 | - | 0.00 | 0.05 | 0.39 [0.30, 0.49] | 89% |
| cer2011 | Employment_Status | Transformer | random | next_day | 10 | 0.50 | 0.36 | -0.05 | - | -0.01 | 0.01 | 0.35 [0.19, 0.51] | 71% |
| cer2011 | Employment_Status | Transformer | pretrained | none | 10 | 0.50 | 0.31 | -0.08 | 0.08 | -0.03 | -0.02 | 0.33 [0.24, 0.43] | 62% |
| cer2011 | Employment_Status | Transformer | pretrained | next_day | 10 | 0.49 | 0.32 | -0.03 | 0.00 | -0.03 | 0.05 | 0.27 [0.15, 0.39] | 65% |
| cer2011 | Retired | MLP | random | none | 10 | 0.46 | 0.44 | -0.03 | - | -0.00 | 0.04 | 0.40 [0.30, 0.50] | 95% |
| cer2011 | Retired | MLP | random | next_day | 10 | 0.48 | 0.48 | -0.05 | - | -0.01 | -0.03 | 0.51 [0.41, 0.61] | 99% |
| cer2011 | Retired | CNN | random | none | 10 | 0.51 | 0.47 | -0.00 | - | 0.01 | -0.08 | 0.55 [0.43, 0.66] | 91% |
| cer2011 | Retired | CNN | random | next_day | 10 | 0.52 | -0.02 | -0.07 | - | -0.09 | -0.03 | 0.02 [-0.15, 0.19] | -3% |
| cer2011 | Retired | Transformer | random | none | 10 | 0.48 | 0.44 | 0.00 | - | -0.04 | -0.08 | 0.52 [0.40, 0.63] | 91% |
| cer2011 | Retired | Transformer | random | next_day | 10 | 0.50 | 0.44 | 0.03 | - | 0.02 | -0.03 | 0.47 [0.37, 0.57] | 89% |
| cer2011 | Retired | Transformer | pretrained | none | 10 | 0.50 | 0.37 | 0.04 | -0.04 | -0.01 | -0.04 | 0.41 [0.35, 0.47] | 74% |
| cer2011 | Retired | Transformer | pretrained | next_day | 10 | 0.50 | 0.32 | -0.02 | 0.02 | 0.01 | -0.06 | 0.38 [0.27, 0.49] | 64% |
| cer2011 | Single | MLP | random | none | 10 | 0.46 | 0.46 | 0.03 | - | 0.10 | 0.05 | 0.41 [0.22, 0.60] | 99% |
| cer2011 | Single | MLP | random | next_day | 10 | 0.47 | 0.47 | -0.10 | - | 0.03 | 0.03 | 0.43 [0.27, 0.59] | 100% |
| cer2011 | Single | CNN | random | none | 10 | 0.50 | 0.41 | 0.05 | - | -0.05 | -0.10 | 0.51 [0.36, 0.67] | 83% |
| cer2011 | Single | CNN | random | next_day | 10 | 0.50 | -0.10 | 0.02 | - | -0.06 | -0.06 | -0.04 [-0.24, 0.16] | -20% |
| cer2011 | Single | Transformer | random | none | 10 | 0.48 | 0.44 | 0.09 | - | -0.08 | -0.09 | 0.54 [0.40, 0.68] | 92% |
| cer2011 | Single | Transformer | random | next_day | 10 | 0.47 | 0.43 | -0.04 | - | 0.03 | 0.07 | 0.35 [0.12, 0.59] | 90% |
| cer2011 | Single | Transformer | pretrained | none | 10 | 0.48 | 0.41 | -0.08 | 0.02 | -0.03 | 0.00 | 0.41 [0.26, 0.56] | 87% |
| cer2011 | Single | Transformer | pretrained | next_day | 10 | 0.48 | 0.37 | -0.02 | 0.09 | 0.08 | 0.01 | 0.36 [0.26, 0.45] | 76% |
| at2011 | Family_Home | MLP | random | none | 10 | 0.37 | 0.34 | -0.01 | - | -0.02 | -0.03 | 0.37 [0.21, 0.52] | 92% |
| at2011 | Family_Home | MLP | random | next_day | 10 | 0.37 | 0.37 | -0.02 | - | -0.04 | -0.06 | 0.43 [0.32, 0.55] | 99% |
| at2011 | Family_Home | CNN | random | none | 10 | 0.36 | 0.36 | -0.08 | - | -0.03 | 0.04 | 0.31 [0.16, 0.47] | 99% |
| at2011 | Family_Home | CNN | random | next_day | 10 | 0.41 | 0.26 | -0.01 | - | 0.14 | 0.11 | 0.14 [0.01, 0.27] | 63% |
| at2011 | Family_Home | Transformer | random | none | 10 | 0.41 | 0.20 | 0.05 | - | -0.06 | -0.05 | 0.25 [0.14, 0.36] | 49% |
| at2011 | Family_Home | Transformer | random | next_day | 10 | 0.37 | 0.29 | 0.00 | - | 0.01 | 0.05 | 0.25 [0.12, 0.37] | 78% |
| at2011 | Single | MLP | random | none | 10 | 0.36 | 0.30 | 0.02 | - | 0.16 | 0.15 | 0.15 [0.02, 0.28] | 83% |
| at2011 | Single | MLP | random | next_day | 10 | 0.38 | 0.40 | 0.03 | - | 0.12 | 0.07 | 0.34 [0.23, 0.44] | 107% |
| at2011 | Single | CNN | random | none | 10 | 0.33 | 0.29 | -0.05 | - | 0.05 | 0.05 | 0.24 [0.15, 0.33] | 86% |
| at2011 | Single | CNN | random | next_day | 10 | 0.33 | 0.12 | -0.01 | - | -0.09 | -0.09 | 0.21 [-0.01, 0.42] | 36% |
| at2011 | Single | Transformer | random | none | 10 | 0.41 | 0.29 | -0.00 | - | 0.04 | 0.08 | 0.21 [0.10, 0.33] | 71% |
| at2011 | Single | Transformer | random | next_day | 10 | 0.40 | 0.26 | 0.03 | - | 0.11 | 0.02 | 0.24 [0.09, 0.39] | 65% |
| at2018 | Family_Home | MLP | random | none | 10 | 0.41 | 0.37 | 0.04 | - | 0.08 | -0.00 | 0.37 [0.24, 0.50] | 89% |
| at2018 | Family_Home | MLP | random | next_day | 10 | 0.39 | 0.39 | -0.05 | - | 0.03 | -0.01 | 0.39 [0.24, 0.55] | 99% |
| at2018 | Family_Home | CNN | random | none | 10 | 0.41 | 0.35 | 0.06 | - | 0.04 | -0.03 | 0.39 [0.22, 0.55] | 86% |
| at2018 | Family_Home | CNN | random | next_day | 10 | 0.42 | 0.22 | -0.08 | - | 0.07 | 0.09 | 0.13 [-0.12, 0.38] | 53% |
| at2018 | Family_Home | Transformer | random | none | 10 | 0.39 | 0.31 | 0.04 | - | -0.04 | -0.07 | 0.38 [0.23, 0.53] | 79% |
| at2018 | Family_Home | Transformer | random | next_day | 10 | 0.39 | 0.27 | -0.07 | - | -0.09 | -0.02 | 0.29 [0.14, 0.44] | 70% |
| at2018 | Single | MLP | random | none | 10 | -0.01 | -0.01 | -0.03 | - | -0.03 | 0.01 | -0.02 [-0.09, 0.05] | n/a |
| at2018 | Single | MLP | random | next_day | 10 | 0.04 | 0.02 | -0.01 | - | 0.01 | -0.02 | 0.04 [-0.03, 0.12] | n/a |
| at2018 | Single | CNN | random | none | 10 | -0.01 | -0.03 | 0.05 | - | -0.02 | 0.01 | -0.04 [-0.12, 0.03] | n/a |
| at2018 | Single | CNN | random | next_day | 10 | 0.05 | -0.02 | -0.00 | - | -0.06 | -0.01 | -0.01 [-0.07, 0.05] | n/a |
| at2018 | Single | Transformer | random | none | 10 | 0.06 | 0.01 | -0.06 | - | -0.04 | -0.00 | 0.02 [-0.04, 0.08] | n/a |
| at2018 | Single | Transformer | random | next_day | 10 | 0.07 | 0.01 | -0.00 | - | -0.01 | -0.02 | 0.04 [-0.04, 0.11] | n/a |

## Forecast quality, next_day setting (R2 on weeks of held-out households, `task_score`)

| data | attribute | model | start | teacher R2 | student R2 | diff. start student R2 | persistence R2 |
|---|---|---|---|---|---|---|---|
| cer2011 | Employment_Status | MLP | random | 0.40 | 0.40 | 0.41 | -0.12 |
| cer2011 | Employment_Status | CNN | random | 0.41 | 0.41 | 0.41 | -0.12 |
| cer2011 | Employment_Status | Transformer | random | 0.42 | 0.42 | 0.42 | -0.12 |
| cer2011 | Employment_Status | Transformer | pretrained | 0.42 | 0.42 | 0.42 | -0.12 |
| cer2011 | Retired | MLP | random | 0.39 | 0.39 | 0.40 | -0.12 |
| cer2011 | Retired | CNN | random | 0.40 | 0.40 | 0.40 | -0.12 |
| cer2011 | Retired | Transformer | random | 0.40 | 0.40 | 0.41 | -0.12 |
| cer2011 | Retired | Transformer | pretrained | 0.41 | 0.41 | 0.41 | -0.12 |
| cer2011 | Single | MLP | random | 0.39 | 0.39 | 0.40 | -0.12 |
| cer2011 | Single | CNN | random | 0.39 | 0.40 | 0.40 | -0.12 |
| cer2011 | Single | Transformer | random | 0.40 | 0.40 | 0.40 | -0.12 |
| cer2011 | Single | Transformer | pretrained | 0.41 | 0.41 | 0.41 | -0.12 |
| at2011 | Family_Home | MLP | random | 0.46 | 0.46 | 0.48 | 0.22 |
| at2011 | Family_Home | CNN | random | 0.47 | 0.47 | 0.48 | 0.22 |
| at2011 | Family_Home | Transformer | random | 0.47 | 0.47 | 0.48 | 0.22 |
| at2011 | Single | MLP | random | 0.41 | 0.41 | 0.44 | 0.19 |
| at2011 | Single | CNN | random | 0.42 | 0.42 | 0.43 | 0.19 |
| at2011 | Single | Transformer | random | 0.39 | 0.39 | 0.39 | 0.19 |
| at2018 | Family_Home | MLP | random | 0.43 | 0.43 | 0.46 | 0.07 |
| at2018 | Family_Home | CNN | random | 0.44 | 0.45 | 0.45 | 0.07 |
| at2018 | Family_Home | Transformer | random | 0.45 | 0.45 | 0.45 | 0.07 |
| at2018 | Single | MLP | random | 0.40 | 0.40 | 0.43 | 0.07 |
| at2018 | Single | CNN | random | 0.40 | 0.40 | 0.41 | 0.07 |
| at2018 | Single | Transformer | random | 0.41 | 0.41 | 0.42 | 0.07 |

## Checks: epoch limits (teacher 200, student 600)

| model | setting | teacher runs | teacher epochs max | teachers at 200 | same-start students at 600 / runs | median, max epochs (same start) | all other students at 600 / runs |
|---|---|---|---|---|---|---|---|
| MLP | none | 70 | 12 | 0 | 0 / 70 | 48, 98 | 0 / 140 |
| MLP | next_day | 70 | 20 | 0 | 0 / 70 | 224, 575 | 1 / 140 |
| CNN | none | 70 | 31 | 0 | 0 / 70 | 99, 202 | 0 / 140 |
| CNN | next_day | 70 | 54 | 0 | 0 / 70 | 194, 442 | 1 / 140 |
| Transformer | none | 100 | 10 | 0 | 0 / 100 | 89, 260 | 0 / 230 |
| Transformer | next_day | 100 | 14 | 0 | 8 / 100 | 226, 600 | 12 / 230 |

Missing seeds: none. NaN in the score columns: none.
