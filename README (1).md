# Hand-Crafted vs. Deep Features for Flower Classification

CPS 843 final project. We compare HOG, LBP and SIFT bag-of-visual-words features against ImageNet-pretrained ResNet-18 features on Oxford Flowers-102. The classical and frozen-CNN features share the same linear SVM.

## Team
| Member | Role |
|---|---|
| Hetvi | Classical pipelines (HOG, LBP, SIFT-BoVW + SVM) |
| Arib | Deep pipelines (ResNet-18 frozen and fine-tuned) |
| jetplaying | Data loading, evaluation, results and report |

## How to run
1. Open `baselines.ipynb` in Google Colab.
2. Runtime → Change runtime type → T4 GPU.
3. Runtime → Run all (about 10 minutes). The dataset downloads automatically.

Results go to `results/results.csv`, and confusion matrices are saved as PNGs.

## Working rules
- Each person works in their own notebook (`classical.ipynb`, `deep.ipynb`) to avoid overwriting each other.
- Save to this repo from Colab with File → Save a copy in GitHub.
- Report validation-set numbers until the final runs. The test set is used once, at the end.
