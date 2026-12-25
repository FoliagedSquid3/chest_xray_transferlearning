# Chest X-Ray Pneumonia Classification

Classifies chest X-rays as **normal** or **pneumonia** with a fine-tuned ResNet18 in PyTorch.

> Learning project only. Not a medical diagnostic tool.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia): 5,856 images, downloaded with `kagglehub`.

The original folders were pooled and re-split about 70/15/15 **by patient**, so no inferred patient appears in more than one split.

| Split | Normal | Pneumonia |
|---|---|---|
| Train | 1074 | 3041 |
| Validation | 248 | 634 |
| Test | 261 | 598 |

## Method
- Images resized to 224×224 and normalized with ImageNet statistics
- ResNet18 pretrained on ImageNet, all layers fine-tuned
- Weighted cross-entropy loss for class imbalance
- Adam (learning rate 1e-4), batch size 32, 5 epochs
- Best model chosen by validation balanced accuracy

## Test results
| Metric | Score |
|---|---|
| Accuracy | 97.4% |
| Sensitivity (pneumonia recall) | 98.8% |
| Specificity (normal recall) | 94.3% |
| ROC-AUC | 0.993 |

| | Predicted normal | Predicted pneumonia |
|---|---|---|
| **Actual normal** | 246 | 15 |
| **Actual pneumonia** | 7 | 591 |

## Grad-CAM
A check of four test images showed attention mostly on the chest, but sometimes on areas outside the lungs.

## Limitations
- Images are from children at a single medical center, so results may not apply elsewhere.
- Patient IDs were inferred from filenames.
- No external test set.

## Run it
Open the notebook in Google Colab, select a T4 GPU, and run all cells. To run elsewhere:

```bash
pip install -r requirements.txt
```

## Future work
Data augmentation, lung cropping and testing on data from another hospital.
