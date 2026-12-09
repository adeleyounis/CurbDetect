| Model | CV wMAE [95% CI] | diff vs metadata ridge | Test wMAE [95% CI] | test diff vs metadata ridge |
|---|---|---|---|---|
| constant median | 2.493 [2.23, 2.81] | +0.182 [+0.01, +0.36] | 2.586 [1.61, 3.32] | +0.577 [-0.02, +0.99] |
| constant mean | 2.491 [2.24, 2.79] | +0.179 [+0.04, +0.33] | 2.456 [1.60, 3.11] | +0.448 [-0.02, +0.79] |
| median by side | 2.589 [2.30, 2.94] | +0.278 [+0.13, +0.45] | 2.501 [1.50, 3.23] | +0.493 [-0.13, +0.91] |
| median by depth | 2.439 [2.19, 2.75] | +0.128 [-0.04, +0.30] | 2.663 [1.78, 3.35] | +0.655 [+0.08, +1.03] |
| median by side depth | 2.581 [2.28, 2.93] | +0.269 [+0.11, +0.45] | 2.554 [1.67, 3.22] | +0.546 [+0.01, +0.91] |
| metadata depth | 2.424 [2.19, 2.71] | +0.112 [+0.00, +0.24] | 2.455 [1.71, 3.02] | +0.447 [+0.03, +0.71] |
| metadata depth side | 2.450 [2.20, 2.75] | +0.138 [+0.03, +0.27] | 2.409 [1.59, 3.01] | +0.401 [-0.05, +0.70] |
| metadata ridge | 2.311 [2.10, 2.54] | - | 2.008 [1.61, 2.34] | - |
| HOG + ridge, 96 px, image only | 2.167 [1.92, 2.40] | -0.145 [-0.35, +0.04] | 2.089 [1.50, 2.59] | +0.080 [-0.16, +0.28] |
| HOG + ridge, 32 px, image + depth+side+uv (residual) | 1.994 [1.83, 2.16] | -0.318 [-0.50, -0.15] | 1.454 [1.28, 1.61] | -0.554 [-0.78, -0.29] |
| ResNet-18 + ridge, 32 px, image only | 2.077 [1.88, 2.30] | -0.234 [-0.42, -0.06] | 2.019 [1.56, 2.44] | +0.011 [-0.13, +0.15] |
| ResNet-18 + ridge, 32 px, image + depth+side+uv (residual) | 1.816 [1.65, 1.99] | -0.496 [-0.67, -0.33] | 1.543 [1.33, 1.74] | -0.465 [-0.68, -0.14] |

CV = 5-fold block-wise cross-validation on train+val (1498 slices); intervals from a cluster bootstrap by block (2000 resamples). Diff = model minus metadata ridge (negative = better). Weighted MAE in cm. Test = 394 slices, fitted on train+val.
