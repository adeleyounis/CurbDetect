| A | B | A minus B, weighted MAE (cm) [95% CI] |
|---|---|---|
| HOG + ridge, 96 px, image only | HOG + ridge, 32 px, image + depth+side+uv (residual) | +0.173 [-0.00, +0.37] |
| HOG + ridge, 96 px, image only | ResNet-18 + ridge, 32 px, image only | +0.089 [-0.07, +0.24] |
| HOG + ridge, 96 px, image only | ResNet-18 + ridge, 32 px, image + depth+side+uv (residual) | +0.351 [+0.17, +0.52] |
| HOG + ridge, 32 px, image + depth+side+uv (residual) | ResNet-18 + ridge, 32 px, image only | -0.084 [-0.26, +0.05] |
| HOG + ridge, 32 px, image + depth+side+uv (residual) | ResNet-18 + ridge, 32 px, image + depth+side+uv (residual) | +0.178 [+0.09, +0.26] |
| ResNet-18 + ridge, 32 px, image only | ResNet-18 + ridge, 32 px, image + depth+side+uv (residual) | +0.262 [+0.17, +0.37] |

Negative = A is better. Cross-validated, cluster bootstrap by block.
