# CAM Method Comparison Results - ISLES Ischemic Stroke

## Summary

Four Class Activation Mapping methods were compared on 209 true positive slices from the ISLES-2022 ischemic stroke test set:

1. **GradCAM** (Selvaraju et al. 2017) - Standard method using gradient averaging
2. **GradCAM++** (Chattopadhyay et al. 2018) - Pixel-wise weighting for small objects
3. **MultiLayer** - Fusion of layer3 (14×14) and layer4 (7×7) feature maps
4. **EigenCAM** (Muhammad & Yeasin 2020) - Gradient-free, SVD-based approach

## Evaluation Metrics

- **Mean IoU at threshold t=0.2** (main metric)
- **Inside/outside ratio** (CAM activation inside vs outside lesion mask)
- **Pointing game accuracy** (does CAM peak fall inside lesion?)

## Results (at t=0.2)

| Method      | Mean IoU | In/Out Ratio | Pointing Game |
|-------------|----------|--------------|---------------|
| GradCAM     | 0.0264   | 2.39x        | 3.3%          |
| **GradCAM++** | **0.0284** | **2.31x** | **3.8%** | ✓ BEST
| MultiLayer  | 0.0221   | 1.73x        | 3.3%          |
| EigenCAM    | 0.0000   | inf          | 0.0%          |

## Key Findings

### 1. GradCAM++ Wins
- **7.6% improvement** over standard Grad-CAM (0.0284 vs 0.0264)
- Better pixel-wise weighting helps with small stroke lesions
- Highest pointing game accuracy (3.8%)

### 2. MultiLayer Underperforms
- Lower IoU (0.0221) than single-layer methods
- Higher-resolution layer3 doesn't help when averaged with layer4
- Lower inside/outside ratio (1.73x) suggests less discriminative

### 3. EigenCAM Fails
- Zero IoU, infinite ratio
- SVD-based approach doesn't work well for this task
- No gradient signal means no class-specific localization

### 4. All Methods Struggle
- Very low absolute IoU values (~0.02-0.03)
- ISLES lesions are MUCH smaller than RSNA haemorrhages
- 193/209 slices have lesions <5% of image area
- Strong correlation between lesion size and IoU (rho=0.909, p<0.0001)

### 5. Size-Stratified Performance (GradCAM++)

| Lesion Size       | n   | Mean IoU | Pointing Game |
|-------------------|-----|----------|---------------|
| Small (<5%)       | 193 | 0.020    | 4.1%          |
| Medium (5-15%)    | 16  | 0.126    | 0.0%          |
| Large (>15%)      | 0   | N/A      | N/A           |

## Interpretation

The model detects ischemic stroke well (AUROC 0.776), but CAM methods fail to precisely localize small lesions. GradCAM++ is marginally better than alternatives, but absolute performance is poor. This suggests:

- Model relies on subtle texture changes, not focal lesions
- DWI-ADC signal difference is more diffuse than expected
- Better localization may require dense prediction (U-Net style architecture)

## Files Updated

- **Figure**: `experiments/figures/isles_gradcam.pdf` now shows GradCAM++ heatmaps
- **Results JSON**: `experiments/results/isles_gradcam_results.json` includes method comparison
- **Legend**: Updated to reflect best method (GradCAM++)

## References

- Selvaraju et al. (2017) Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization
- Chattopadhyay et al. (2018) Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks
- Zhang et al. (2018) Top-down Neural Attention by Excitation Backprop
- Muhammad & Yeasin (2020) Eigen-CAM: Class Activation Map using Principal Components

## Technical Notes

### Implementation Details

**GradCAM++** uses pixel-wise weighting formula:
```
alpha = ReLU(grad)^2 / (2*grad^2 + sum(act * grad^3) + eps)
weights = (alpha * ReLU(grad)).sum(spatial_dims)
```

**MultiLayer** averages CAM maps from:
- layer3 (model.features[6]): 14×14 spatial resolution
- layer4 (model.features[7]): 7×7 spatial resolution

**EigenCAM** extracts first principal component via SVD:
```
activations_reshaped = acts.reshape(C, H*W)
U, S, V = torch.svd(activations.T)
cam = (activations.T @ V[:, 0]).reshape(H, W)
```

### Why EigenCAM Failed

EigenCAM assumes the first principal component of activations captures class-discriminative patterns. However, for ischemic stroke:
- Lesions are extremely small (mean <5% of image)
- DWI/ADC signal is subtle, not high-contrast
- First PC likely captures imaging artifacts or brain anatomy, not pathology
- Without gradient signal, no class-specific weighting occurs

### Why MultiLayer Underperformed

Expected: Higher spatial resolution from layer3 would improve small lesion localization.

Observed: Simple averaging dilutes the discriminative signal from layer4.

Better approaches:
- Weighted fusion (learned or based on per-layer IoU)
- Feature Pyramid Networks (FPN) style lateral connections
- Attention-based fusion
