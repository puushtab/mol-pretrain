# Vapour pressure: frozen splits against repaired splits

Every contrast is paired over the ten splits, in RMSE, with the sign flipped so that **positive means the first named side is better**. ✓ marks an interval that excludes zero.

The repaired splits come from `configs/tasks/vapor_pressure_clustered.yaml`: the oversized scaffold groups are broken into clusters of similar molecules, so ring-free molecules (47 per cent of this benchmark, and its volatile end) reach the test fold. Molecules ever tested goes from 755 of 2,368 to 1,618, and the overlap between two training folds from 0.82 to 0.66.

Scored from 1360 cells over 34 arms.

### Does a specialised corpus beat general PubChem of the same size?

| Contrast | Splits | 100 labels | 500 labels | 1,000 labels | all labels |
|---|---|---|---|---|---|
| Pyrfume odorants 8,319 | frozen | +0.234 ± 0.243 | -0.028 ± 0.062 | -0.026 ± 0.068 | -0.038 ± 0.067 |
|  | repaired | +0.236 ± 0.238 | +0.032 ± 0.058 | -0.026 ± 0.043 | -0.031 ± 0.051 |
| PubChem volatile-like 10k | frozen | +0.244 ± 0.098 **✓** | -0.028 ± 0.095 | -0.072 ± 0.072 | -0.065 ± 0.094 |
|  | repaired | +0.042 ± 0.178 | -0.070 ± 0.083 | -0.065 ± 0.092 | -0.011 ± 0.044 |
| PubChem volatile-like 25k | frozen | +0.068 ± 0.122 | +0.044 ± 0.072 | -0.008 ± 0.098 | -0.040 ± 0.088 |
|  | repaired | -0.119 ± 0.237 | -0.115 ± 0.221 | -0.017 ± 0.052 | -0.027 ± 0.050 |
| PubChem volatile-like 50k | frozen | +0.006 ± 0.193 | +0.052 ± 0.090 | -0.004 ± 0.116 | -0.205 ± 0.276 |
|  | repaired | +0.004 ± 0.121 | -0.047 ± 0.164 | +0.003 ± 0.037 | +0.009 ± 0.035 |
| COCONUT 25k | frozen | -0.060 ± 0.102 | -0.079 ± 0.075 **✓** | -0.067 ± 0.074 | -0.081 ± 0.054 **✓** |
|  | repaired | -0.143 ± 0.118 **✓** | -0.089 ± 0.066 **✓** | -0.085 ± 0.040 **✓** | -0.081 ± 0.047 **✓** |
| ZINC NP-like 25k | frozen | +0.281 ± 0.124 **✓** | +0.014 ± 0.069 | -0.013 ± 0.074 | -0.057 ± 0.071 |
|  | repaired | -0.026 ± 0.158 | -0.020 ± 0.047 | -0.037 ± 0.044 | -0.038 ± 0.037 **✓** |
| ZINC general 25k | frozen | +0.124 ± 0.101 **✓** | -0.035 ± 0.057 | -0.074 ± 0.069 **✓** | -0.091 ± 0.084 **✓** |
|  | repaired | -0.051 ± 0.109 | -0.054 ± 0.051 **✓** | -0.058 ± 0.038 **✓** | -0.050 ± 0.025 **✓** |

### The references

| Contrast | Splits | 100 labels | 500 labels | 1,000 labels | all labels |
|---|---|---|---|---|---|
| PubChem 25k vs no pretraining | frozen | -0.153 ± 0.347 | +0.130 ± 0.267 | +0.123 ± 0.121 **✓** | +0.077 ± 0.087 |
|  | repaired | +0.115 ± 0.228 | +0.098 ± 0.144 | +0.051 ± 0.099 | +0.071 ± 0.071 **✓** |
| PubChem 25k vs Chemprop + descriptors | frozen | -0.772 ± 0.303 **✓** | -0.202 ± 0.150 **✓** | -0.145 ± 0.130 **✓** | -0.079 ± 0.128 |
|  | repaired | -0.246 ± 0.168 **✓** | -0.090 ± 0.152 | -0.075 ± 0.058 **✓** | -0.045 ± 0.105 |
| released vs PubChem 25k | frozen | +0.494 ± 0.101 **✓** | +0.219 ± 0.083 **✓** | +0.175 ± 0.049 **✓** | +0.022 ± 0.096 |
|  | repaired | +0.244 ± 0.081 **✓** | +0.132 ± 0.058 **✓** | +0.067 ± 0.039 **✓** | -0.004 ± 0.071 |
| two PubChem 25k draws (the noise floor) | frozen | +0.147 ± 0.121 **✓** | +0.012 ± 0.081 | +0.034 ± 0.068 | +0.042 ± 0.047 |
|  | repaired | +0.013 ± 0.149 | +0.017 ± 0.055 | +0.007 ± 0.038 | +0.011 ± 0.030 |

## How to read it

A row whose two lines agree is a result about the corpus. A row whose two lines disagree was a result about the split.
