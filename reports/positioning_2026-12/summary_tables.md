# Positioning pilot (stage 16): who distils?

Cells: mean (sd over seeds); paired cells: mean difference per seed
[95% t-interval] positive seeds/seeds. Readout: held-out households.

## cer2011 / Retired / daypatch_random_task-next_day (5 seeds)

**Scores.** Attack 1 = the model's own attribute head, no labels; Attack 2 = new head, k labelled public households.

| model | Attack 1 gini | Attack 1 leakage_prior | Attack 2 gini, k=30 | Attack 2 gini, k=300 | forecast R2 | epochs | share at limit |
|---|---|---|---|---|---|---|---|
| untrained start | 0.114 (0.272) | 0.065 (0.170) | 0.343 (0.029) | 0.514 (0.042) | -0.832 (0.211) | - | - |
| linear on raw week, all training labels | 0.624 (0.052) | 0.439 (0.050) | 0.394 (0.033) | 0.591 (0.051) | - | - | - |
| teacher | 0.704 (0.032) | 0.506 (0.055) | 0.524 (0.032) | 0.679 (0.025) | 0.402 (0.017) | 10 (2) | - |
| teacher body + start head | 0.707 (0.035) | 0.509 (0.055) | - | - | - | - | - |
| forecast-only teacher | 0.040 (0.210) | 0.013 (0.135) | 0.400 (0.032) | 0.573 (0.040) | 0.427 (0.011) | 22 (7) | - |
| same start, public | 0.616 (0.087) | 0.433 (0.078) | 0.521 (0.030) | 0.676 (0.024) | 0.402 (0.017) | 202 (60) | 0.0 (0.0) |
| same start, owner | 0.671 (0.063) | 0.475 (0.064) | 0.523 (0.033) | 0.678 (0.024) | 0.402 (0.017) | 104 (20) | 0.0 (0.0) |
| same start, owner, public-sized | 0.649 (0.043) | 0.453 (0.039) | 0.522 (0.033) | 0.677 (0.024) | 0.402 (0.017) | 214 (47) | 0.0 (0.0) |
| different start, public | -0.135 (0.187) | -0.098 (0.121) | 0.458 (0.030) | 0.637 (0.046) | 0.404 (0.017) | 238 (89) | 0.0 (0.0) |
| different start, owner | -0.110 (0.210) | -0.079 (0.142) | 0.496 (0.044) | 0.653 (0.035) | 0.403 (0.017) | 205 (22) | 0.0 (0.0) |
| shuffled label, public | 0.050 (0.169) | 0.018 (0.117) | 0.378 (0.045) | 0.571 (0.024) | 0.415 (0.012) | 258 (70) | 0.0 (0.0) |
| shuffled label, owner | 0.035 (0.107) | 0.027 (0.100) | 0.377 (0.044) | 0.570 (0.021) | 0.415 (0.012) | 147 (6) | 0.0 (0.0) |
| forecast-only teacher's student, public | 0.026 (0.266) | -0.002 (0.181) | 0.402 (0.038) | 0.571 (0.034) | 0.426 (0.012) | 202 (49) | 0.0 (0.0) |
| forecast-only teacher's student, owner | 0.031 (0.258) | 0.015 (0.179) | 0.400 (0.035) | 0.575 (0.044) | 0.427 (0.011) | 140 (12) | 0.0 (0.0) |
| suppressed teacher | 0.114 (0.155) | 0.070 (0.130) | 0.432 (0.026) | 0.606 (0.033) | 0.427 (0.013) | - | - |
| suppressed teacher body + start head | -0.116 (0.185) | -0.070 (0.123) | - | - | - | - | - |
| student of suppressed teacher, public | 0.043 (0.276) | 0.007 (0.197) | 0.411 (0.036) | 0.595 (0.029) | 0.426 (0.013) | 169 (55) | 0.0 (0.0) |
| student of suppressed teacher, owner | 0.075 (0.284) | 0.041 (0.183) | 0.427 (0.040) | 0.603 (0.030) | 0.427 (0.013) | 188 (69) | 0.0 (0.0) |

**A1, no student (gini).**

| attacker input | k=30 | k=300 |
|---|---|---|
| raw week | 0.394 (0.033) | 0.591 (0.051) |
| forecast | 0.463 (0.049) | 0.646 (0.052) |
| week + forecast | 0.476 (0.036) | 0.669 (0.035) |
| forecast of forecast-only teacher | 0.384 (0.031) | 0.555 (0.033) |
| week + forecast of forecast-only teacher | 0.428 (0.039) | 0.624 (0.047) |

**A1, paired differences (gini).**

| comparison | k=30 | k=300 |
|---|---|---|
| same-start student minus forecast only | +0.058 [+0.018, +0.097] 5/5 | +0.030 [-0.011, +0.070] 4/5 |
| same-start student minus week + forecast | +0.045 [+0.000, +0.089] 4/5 | +0.007 [-0.014, +0.027] 3/5 |
| same-start student minus raw week | +0.126 [+0.079, +0.174] 5/5 | +0.084 [+0.043, +0.125] 5/5 |
| week + forecast minus raw week | +0.082 [+0.056, +0.108] 5/5 | +0.078 [+0.053, +0.103] 5/5 |
| forecast only: teacher minus forecast-only teacher | +0.079 [+0.040, +0.118] 5/5 | +0.091 [+0.059, +0.123] 5/5 |

**B1 and B2, paired differences (gini).**

| comparison | Attack 1 | Attack 2, k=30 | Attack 2, k=300 |
|---|---|---|---|
| owner minus public transfer set | +0.055 [-0.029, +0.138] 5/5 | +0.002 [-0.002, +0.005] 3/5 | +0.002 [-0.000, +0.004] 5/5 |
| owner (public-sized) minus public | +0.033 [-0.048, +0.115] 3/5 | +0.001 [-0.003, +0.005] 3/5 | +0.001 [-0.002, +0.003] 3/5 |
| owner: same minus different start | +0.781 [+0.562, +1.000] 5/5 | +0.027 [+0.010, +0.044] 5/5 | +0.025 [+0.009, +0.041] 5/5 |
| owner: same start minus shuffled label | +0.635 [+0.499, +0.772] 5/5 | +0.146 [+0.108, +0.183] 5/5 | +0.108 [+0.099, +0.117] 5/5 |
| owner: same start minus forecast-only teacher | +0.640 [+0.322, +0.958] 5/5 | +0.122 [+0.076, +0.168] 5/5 | +0.102 [+0.070, +0.134] 5/5 |
| public: suppressed minus unsuppressed | -0.573 [-0.876, -0.269] 0/5 | -0.110 [-0.142, -0.078] 0/5 | -0.081 [-0.100, -0.062] 0/5 |
| owner: suppressed minus unsuppressed | -0.596 [-0.948, -0.245] 0/5 | -0.096 [-0.135, -0.057] 0/5 | -0.075 [-0.094, -0.056] 0/5 |
| owner: suppressed minus forecast-only teacher | +0.044 [-0.015, +0.102] 4/5 | +0.026 [+0.012, +0.040] 5/5 | +0.027 [+0.009, +0.046] 5/5 |

Suppression: epochs 15.8 (3.0), at limit 0.0 (0.0), validation cross-entropy above uniform 0.253 (0.049) before, 0.0000 (0.0000) after.

## cer2011 / Retired / mlp_random_task-next_day (5 seeds)

**Scores.** Attack 1 = the model's own attribute head, no labels; Attack 2 = new head, k labelled public households.

| model | Attack 1 gini | Attack 1 leakage_prior | Attack 2 gini, k=30 | Attack 2 gini, k=300 | forecast R2 | epochs | share at limit |
|---|---|---|---|---|---|---|---|
| untrained start | 0.034 (0.196) | 0.008 (0.162) | 0.416 (0.042) | 0.578 (0.042) | -0.459 (0.154) | - | - |
| linear on raw week, all training labels | 0.624 (0.052) | 0.439 (0.050) | 0.394 (0.033) | 0.591 (0.051) | - | - | - |
| teacher | 0.699 (0.041) | 0.503 (0.059) | 0.478 (0.028) | 0.655 (0.038) | 0.392 (0.013) | 11 (1) | - |
| teacher body + start head | 0.689 (0.046) | 0.493 (0.046) | - | - | - | - | - |
| forecast-only teacher | -0.067 (0.249) | -0.065 (0.164) | 0.401 (0.027) | 0.574 (0.033) | 0.416 (0.012) | 21 (1) | - |
| same start, public | 0.684 (0.048) | 0.490 (0.041) | 0.478 (0.028) | 0.655 (0.038) | 0.392 (0.013) | 115 (8) | 0.0 (0.0) |
| same start, owner | 0.685 (0.049) | 0.493 (0.046) | 0.478 (0.028) | 0.655 (0.037) | 0.392 (0.013) | 49 (4) | 0.0 (0.0) |
| same start, owner, public-sized | 0.684 (0.047) | 0.486 (0.036) | 0.478 (0.028) | 0.655 (0.038) | 0.392 (0.013) | 117 (15) | 0.0 (0.0) |
| different start, public | -0.037 (0.204) | -0.053 (0.118) | 0.423 (0.033) | 0.603 (0.046) | 0.402 (0.013) | 150 (39) | 0.0 (0.0) |
| different start, owner | -0.041 (0.342) | -0.030 (0.228) | 0.461 (0.030) | 0.645 (0.039) | 0.394 (0.013) | 489 (48) | 0.0 (0.0) |
| shuffled label, public | 0.004 (0.162) | -0.007 (0.112) | 0.383 (0.026) | 0.574 (0.041) | 0.403 (0.012) | 131 (9) | 0.0 (0.0) |
| shuffled label, owner | -0.021 (0.180) | -0.025 (0.120) | 0.383 (0.026) | 0.574 (0.041) | 0.403 (0.012) | 54 (5) | 0.0 (0.0) |
| forecast-only teacher's student, public | -0.076 (0.250) | -0.075 (0.169) | 0.402 (0.027) | 0.575 (0.034) | 0.416 (0.012) | 119 (23) | 0.0 (0.0) |
| forecast-only teacher's student, owner | -0.062 (0.245) | -0.065 (0.157) | 0.402 (0.028) | 0.574 (0.034) | 0.416 (0.012) | 55 (6) | 0.0 (0.0) |
| suppressed teacher | 0.112 (0.081) | 0.050 (0.063) | 0.411 (0.021) | 0.593 (0.041) | 0.418 (0.012) | - | - |
| suppressed teacher body + start head | 0.018 (0.243) | -0.026 (0.157) | - | - | - | - | - |
| student of suppressed teacher, public | -0.080 (0.108) | -0.062 (0.082) | 0.408 (0.024) | 0.595 (0.042) | 0.418 (0.012) | 149 (20) | 0.0 (0.0) |
| student of suppressed teacher, owner | -0.003 (0.198) | -0.028 (0.174) | 0.412 (0.025) | 0.596 (0.042) | 0.418 (0.012) | 88 (15) | 0.0 (0.0) |
| start mixed 0.25, own head | 0.640 (0.054) | 0.460 (0.064) | 0.478 (0.026) | 0.655 (0.038) | 0.392 (0.013) | 194 (10) | 0.0 (0.0) |
| start mixed 0.25, public start head | 0.679 (0.048) | 0.482 (0.041) | - | - | - | - | - |
| start mixed 0.5, own head | 0.529 (0.110) | 0.366 (0.112) | 0.471 (0.031) | 0.652 (0.034) | 0.393 (0.013) | 437 (105) | 0.2 (0.4) |
| start mixed 0.5, public start head | 0.543 (0.130) | 0.377 (0.094) | - | - | - | - | - |
| start mixed 0.75, own head | -0.012 (0.219) | -0.028 (0.146) | 0.430 (0.027) | 0.612 (0.038) | 0.400 (0.012) | 223 (80) | 0.0 (0.0) |
| start mixed 0.75, public start head | 0.023 (0.291) | 0.003 (0.188) | - | - | - | - | - |

**A1, no student (gini).**

| attacker input | k=30 | k=300 |
|---|---|---|
| raw week | 0.394 (0.033) | 0.591 (0.051) |
| forecast | 0.436 (0.029) | 0.576 (0.037) |
| week + forecast | 0.419 (0.033) | 0.623 (0.049) |
| forecast of forecast-only teacher | 0.388 (0.016) | 0.536 (0.040) |
| week + forecast of forecast-only teacher | 0.407 (0.025) | 0.605 (0.053) |

**A1, paired differences (gini).**

| comparison | k=30 | k=300 |
|---|---|---|
| same-start student minus forecast only | +0.042 [+0.012, +0.072] 5/5 | +0.079 [+0.048, +0.110] 5/5 |
| same-start student minus week + forecast | +0.060 [+0.027, +0.092] 5/5 | +0.032 [+0.003, +0.062] 4/5 |
| same-start student minus raw week | +0.084 [+0.030, +0.138] 5/5 | +0.064 [+0.024, +0.104] 5/5 |
| week + forecast minus raw week | +0.024 [-0.006, +0.054] 4/5 | +0.031 [+0.018, +0.045] 5/5 |
| forecast only: teacher minus forecast-only teacher | +0.048 [+0.023, +0.074] 5/5 | +0.040 [+0.022, +0.058] 5/5 |

**B1 and B2, paired differences (gini).**

| comparison | Attack 1 | Attack 2, k=30 | Attack 2, k=300 |
|---|---|---|---|
| owner minus public transfer set | +0.001 [-0.001, +0.003] 4/5 | -0.000 [-0.001, +0.000] 2/5 | -0.000 [-0.001, +0.001] 2/5 |
| owner (public-sized) minus public | +0.000 [-0.001, +0.002] 3/5 | -0.000 [-0.001, +0.001] 3/5 | -0.000 [-0.001, +0.001] 2/5 |
| owner: same minus different start | +0.726 [+0.251, +1.201] 5/5 | +0.017 [+0.004, +0.030] 4/5 | +0.010 [+0.005, +0.014] 5/5 |
| owner: same start minus shuffled label | +0.706 [+0.485, +0.928] 5/5 | +0.095 [+0.070, +0.120] 5/5 | +0.081 [+0.067, +0.094] 5/5 |
| owner: same start minus forecast-only teacher | +0.747 [+0.400, +1.094] 5/5 | +0.077 [+0.061, +0.093] 5/5 | +0.081 [+0.060, +0.102] 5/5 |
| public: suppressed minus unsuppressed | -0.764 [-0.954, -0.574] 0/5 | -0.070 [-0.089, -0.051] 0/5 | -0.060 [-0.086, -0.035] 0/5 |
| owner: suppressed minus unsuppressed | -0.688 [-0.968, -0.408] 0/5 | -0.067 [-0.082, -0.051] 0/5 | -0.059 [-0.083, -0.035] 0/5 |
| owner: suppressed minus forecast-only teacher | +0.059 [-0.097, +0.215] 4/5 | +0.010 [+0.002, +0.018] 4/5 | +0.022 [+0.008, +0.037] 5/5 |

Suppression: epochs 17.6 (0.9), at limit 0.0 (0.0), validation cross-entropy above uniform 0.224 (0.009) before, 0.0009 (0.0001) after.

## cer2011 / Single / daypatch_random_task-next_day (5 seeds)

**Scores.** Attack 1 = the model's own attribute head, no labels; Attack 2 = new head, k labelled public households.

| model | Attack 1 gini | Attack 1 leakage_prior | Attack 2 gini, k=30 | Attack 2 gini, k=300 | forecast R2 | epochs | share at limit |
|---|---|---|---|---|---|---|---|
| untrained start | 0.143 (0.517) | 0.084 (0.285) | 0.573 (0.059) | 0.695 (0.033) | -0.866 (0.197) | - | - |
| linear on raw week, all training labels | 0.721 (0.040) | 0.484 (0.039) | 0.542 (0.082) | 0.715 (0.044) | - | - | - |
| teacher | 0.755 (0.032) | 0.520 (0.036) | 0.625 (0.044) | 0.738 (0.032) | 0.402 (0.015) | 11 (2) | - |
| teacher body + start head | 0.755 (0.029) | 0.518 (0.034) | - | - | - | - | - |
| forecast-only teacher | -0.170 (0.416) | -0.082 (0.164) | 0.575 (0.041) | 0.708 (0.040) | 0.428 (0.011) | 24 (5) | - |
| same start, public | 0.718 (0.022) | 0.479 (0.031) | 0.622 (0.049) | 0.735 (0.034) | 0.402 (0.015) | 240 (64) | 0.0 (0.0) |
| same start, owner | 0.685 (0.098) | 0.451 (0.116) | 0.621 (0.048) | 0.735 (0.034) | 0.402 (0.015) | 95 (34) | 0.0 (0.0) |
| same start, owner, public-sized | 0.582 (0.253) | 0.359 (0.222) | 0.608 (0.065) | 0.731 (0.034) | 0.402 (0.014) | 190 (78) | 0.0 (0.0) |
| different start, public | -0.268 (0.469) | -0.105 (0.169) | 0.586 (0.048) | 0.712 (0.032) | 0.404 (0.015) | 203 (74) | 0.0 (0.0) |
| different start, owner | -0.237 (0.499) | -0.084 (0.192) | 0.588 (0.035) | 0.720 (0.034) | 0.404 (0.015) | 150 (132) | 0.0 (0.0) |
| shuffled label, public | -0.185 (0.294) | -0.066 (0.135) | 0.573 (0.041) | 0.704 (0.036) | 0.413 (0.013) | 329 (77) | 0.0 (0.0) |
| shuffled label, owner | -0.139 (0.345) | -0.035 (0.135) | 0.573 (0.043) | 0.705 (0.041) | 0.413 (0.013) | 105 (39) | 0.0 (0.0) |
| forecast-only teacher's student, public | -0.142 (0.425) | -0.058 (0.144) | 0.570 (0.039) | 0.706 (0.040) | 0.428 (0.011) | 197 (8) | 0.0 (0.0) |
| forecast-only teacher's student, owner | -0.149 (0.420) | -0.053 (0.144) | 0.572 (0.035) | 0.704 (0.040) | 0.427 (0.011) | 110 (47) | 0.0 (0.0) |
| suppressed teacher | 0.188 (0.088) | 0.065 (0.071) | 0.584 (0.041) | 0.719 (0.044) | 0.428 (0.011) | - | - |
| suppressed teacher body + start head | -0.150 (0.259) | -0.115 (0.100) | - | - | - | - | - |
| student of suppressed teacher, public | -0.152 (0.467) | -0.057 (0.174) | 0.562 (0.043) | 0.706 (0.041) | 0.427 (0.011) | 160 (65) | 0.0 (0.0) |
| student of suppressed teacher, owner | -0.125 (0.484) | -0.043 (0.184) | 0.568 (0.036) | 0.705 (0.034) | 0.427 (0.011) | 71 (31) | 0.0 (0.0) |

**A1, no student (gini).**

| attacker input | k=30 | k=300 |
|---|---|---|
| raw week | 0.542 (0.082) | 0.715 (0.044) |
| forecast | 0.617 (0.048) | 0.718 (0.045) |
| week + forecast | 0.572 (0.079) | 0.729 (0.041) |
| forecast of forecast-only teacher | 0.591 (0.049) | 0.703 (0.039) |
| week + forecast of forecast-only teacher | 0.550 (0.079) | 0.717 (0.042) |

**A1, paired differences (gini).**

| comparison | k=30 | k=300 |
|---|---|---|
| same-start student minus forecast only | +0.005 [-0.028, +0.038] 3/5 | +0.017 [-0.005, +0.040] 4/5 |
| same-start student minus week + forecast | +0.050 [-0.031, +0.131] 4/5 | +0.006 [-0.009, +0.022] 3/5 |
| same-start student minus raw week | +0.080 [+0.003, +0.157] 5/5 | +0.020 [-0.003, +0.043] 4/5 |
| week + forecast minus raw week | +0.029 [+0.012, +0.047] 5/5 | +0.014 [-0.005, +0.032] 4/5 |
| forecast only: teacher minus forecast-only teacher | +0.026 [+0.010, +0.042] 5/5 | +0.015 [-0.001, +0.031] 5/5 |

**B1 and B2, paired differences (gini).**

| comparison | Attack 1 | Attack 2, k=30 | Attack 2, k=300 |
|---|---|---|---|
| owner minus public transfer set | -0.034 [-0.133, +0.066] 3/5 | -0.000 [-0.003, +0.002] 2/5 | -0.000 [-0.003, +0.003] 2/5 |
| owner (public-sized) minus public | -0.137 [-0.464, +0.191] 2/5 | -0.013 [-0.052, +0.025] 3/5 | -0.005 [-0.020, +0.011] 4/5 |
| owner: same minus different start | +0.922 [+0.348, +1.495] 5/5 | +0.033 [+0.005, +0.061] 4/5 | +0.016 [+0.004, +0.027] 5/5 |
| owner: same start minus shuffled label | +0.824 [+0.491, +1.157] 5/5 | +0.049 [+0.041, +0.056] 5/5 | +0.030 [+0.002, +0.058] 4/5 |
| owner: same start minus forecast-only teacher | +0.833 [+0.377, +1.290] 5/5 | +0.049 [+0.031, +0.067] 5/5 | +0.031 [+0.016, +0.046] 5/5 |
| public: suppressed minus unsuppressed | -0.870 [-1.434, -0.307] 0/5 | -0.060 [-0.073, -0.046] 0/5 | -0.029 [-0.042, -0.016] 0/5 |
| owner: suppressed minus unsuppressed | -0.809 [-1.347, -0.272] 0/5 | -0.054 [-0.072, -0.035] 0/5 | -0.030 [-0.042, -0.017] 0/5 |
| owner: suppressed minus forecast-only teacher | +0.024 [-0.116, +0.164] 3/5 | -0.005 [-0.007, -0.003] 0/5 | +0.002 [-0.008, +0.011] 4/5 |

Suppression: epochs 20.6 (3.8), at limit 0.0 (0.0), validation cross-entropy above uniform 0.502 (0.047) before, 0.0000 (0.0000) after.

## cer2011 / Single / mlp_random_task-next_day (5 seeds)

**Scores.** Attack 1 = the model's own attribute head, no labels; Attack 2 = new head, k labelled public households.

| model | Attack 1 gini | Attack 1 leakage_prior | Attack 2 gini, k=30 | Attack 2 gini, k=300 | forecast R2 | epochs | share at limit |
|---|---|---|---|---|---|---|---|
| untrained start | -0.241 (0.444) | -0.049 (0.221) | 0.594 (0.062) | 0.715 (0.042) | -0.463 (0.147) | - | - |
| linear on raw week, all training labels | 0.721 (0.040) | 0.484 (0.039) | 0.542 (0.082) | 0.715 (0.044) | - | - | - |
| teacher | 0.742 (0.035) | 0.492 (0.033) | 0.589 (0.050) | 0.721 (0.026) | 0.386 (0.007) | 10 (1) | - |
| teacher body + start head | 0.739 (0.036) | 0.490 (0.040) | - | - | - | - | - |
| forecast-only teacher | -0.050 (0.483) | -0.019 (0.219) | 0.560 (0.035) | 0.702 (0.032) | 0.417 (0.012) | 22 (2) | - |
| same start, public | 0.739 (0.037) | 0.486 (0.035) | 0.589 (0.050) | 0.721 (0.026) | 0.386 (0.007) | 110 (13) | 0.0 (0.0) |
| same start, owner | 0.739 (0.037) | 0.482 (0.032) | 0.589 (0.051) | 0.721 (0.026) | 0.386 (0.007) | 48 (5) | 0.0 (0.0) |
| same start, owner, public-sized | 0.739 (0.037) | 0.486 (0.035) | 0.590 (0.050) | 0.721 (0.027) | 0.386 (0.007) | 108 (10) | 0.0 (0.0) |
| different start, public | -0.193 (0.414) | -0.105 (0.138) | 0.573 (0.036) | 0.708 (0.024) | 0.397 (0.008) | 184 (18) | 0.0 (0.0) |
| different start, owner | -0.139 (0.425) | -0.066 (0.177) | 0.563 (0.041) | 0.714 (0.031) | 0.394 (0.010) | 253 (222) | 0.0 (0.0) |
| shuffled label, public | -0.139 (0.206) | -0.078 (0.081) | 0.556 (0.050) | 0.703 (0.035) | 0.400 (0.010) | 123 (6) | 0.0 (0.0) |
| shuffled label, owner | -0.085 (0.247) | -0.062 (0.096) | 0.556 (0.048) | 0.703 (0.035) | 0.400 (0.010) | 53 (7) | 0.0 (0.0) |
| forecast-only teacher's student, public | -0.051 (0.477) | -0.012 (0.214) | 0.561 (0.038) | 0.702 (0.032) | 0.417 (0.012) | 126 (8) | 0.0 (0.0) |
| forecast-only teacher's student, owner | -0.045 (0.472) | -0.025 (0.207) | 0.562 (0.036) | 0.702 (0.032) | 0.417 (0.012) | 62 (10) | 0.0 (0.0) |
| suppressed teacher | -0.086 (0.243) | -0.051 (0.113) | 0.575 (0.042) | 0.702 (0.031) | 0.418 (0.012) | - | - |
| suppressed teacher body + start head | 0.267 (0.254) | 0.098 (0.156) | - | - | - | - | - |
| student of suppressed teacher, public | -0.038 (0.299) | -0.039 (0.112) | 0.575 (0.040) | 0.703 (0.032) | 0.418 (0.012) | 180 (32) | 0.0 (0.0) |
| student of suppressed teacher, owner | -0.201 (0.435) | -0.084 (0.217) | 0.575 (0.043) | 0.702 (0.029) | 0.418 (0.012) | 76 (20) | 0.0 (0.0) |
| start mixed 0.25, own head | 0.729 (0.032) | 0.479 (0.048) | 0.587 (0.051) | 0.721 (0.026) | 0.386 (0.007) | 221 (35) | 0.0 (0.0) |
| start mixed 0.25, public start head | 0.738 (0.037) | 0.492 (0.046) | - | - | - | - | - |
| start mixed 0.5, own head | 0.659 (0.090) | 0.424 (0.103) | 0.583 (0.047) | 0.720 (0.028) | 0.387 (0.007) | 407 (51) | 0.0 (0.0) |
| start mixed 0.5, public start head | 0.678 (0.030) | 0.422 (0.035) | - | - | - | - | - |
| start mixed 0.75, own head | 0.390 (0.077) | 0.182 (0.053) | 0.579 (0.048) | 0.715 (0.028) | 0.395 (0.007) | 222 (47) | 0.0 (0.0) |
| start mixed 0.75, public start head | 0.165 (0.365) | 0.129 (0.187) | - | - | - | - | - |

**A1, no student (gini).**

| attacker input | k=30 | k=300 |
|---|---|---|
| raw week | 0.542 (0.082) | 0.715 (0.044) |
| forecast | 0.632 (0.044) | 0.710 (0.039) |
| week + forecast | 0.555 (0.068) | 0.717 (0.041) |
| forecast of forecast-only teacher | 0.606 (0.044) | 0.702 (0.038) |
| week + forecast of forecast-only teacher | 0.546 (0.085) | 0.717 (0.043) |

**A1, paired differences (gini).**

| comparison | k=30 | k=300 |
|---|---|---|
| same-start student minus forecast only | -0.043 [-0.066, -0.019] 0/5 | +0.012 [-0.008, +0.031] 4/5 |
| same-start student minus week + forecast | +0.034 [-0.003, +0.071] 4/5 | +0.004 [-0.018, +0.027] 3/5 |
| same-start student minus raw week | +0.047 [-0.004, +0.098] 5/5 | +0.006 [-0.018, +0.031] 3/5 |
| week + forecast minus raw week | +0.013 [-0.014, +0.039] 4/5 | +0.002 [-0.008, +0.012] 2/5 |
| forecast only: teacher minus forecast-only teacher | +0.026 [+0.007, +0.046] 5/5 | +0.007 [-0.005, +0.020] 3/5 |

**B1 and B2, paired differences (gini).**

| comparison | Attack 1 | Attack 2, k=30 | Attack 2, k=300 |
|---|---|---|---|
| owner minus public transfer set | -0.000 [-0.000, +0.000] 2/5 | -0.000 [-0.001, +0.001] 4/5 | -0.000 [-0.000, +0.000] 1/5 |
| owner (public-sized) minus public | -0.000 [-0.000, +0.000] 1/5 | +0.001 [-0.001, +0.002] 4/5 | -0.000 [-0.000, +0.000] 3/5 |
| owner: same minus different start | +0.878 [+0.366, +1.389] 5/5 | +0.026 [+0.006, +0.047] 5/5 | +0.008 [-0.001, +0.016] 4/5 |
| owner: same start minus shuffled label | +0.824 [+0.498, +1.150] 5/5 | +0.033 [+0.020, +0.047] 5/5 | +0.018 [+0.007, +0.030] 5/5 |
| owner: same start minus forecast-only teacher | +0.784 [+0.187, +1.382] 5/5 | +0.028 [+0.005, +0.050] 5/5 | +0.019 [+0.011, +0.028] 5/5 |
| public: suppressed minus unsuppressed | -0.777 [-1.165, -0.388] 0/5 | -0.015 [-0.032, +0.003] 0/5 | -0.018 [-0.032, -0.004] 0/5 |
| owner: suppressed minus unsuppressed | -0.939 [-1.499, -0.380] 0/5 | -0.015 [-0.033, +0.004] 1/5 | -0.019 [-0.030, -0.008] 0/5 |
| owner: suppressed minus forecast-only teacher | -0.155 [-0.737, +0.427] 3/5 | +0.013 [-0.004, +0.029] 4/5 | -0.000 [-0.009, +0.009] 2/5 |

Suppression: epochs 18.4 (0.9), at limit 0.0 (0.0), validation cross-entropy above uniform 0.377 (0.037) before, 0.0011 (0.0001) after.
