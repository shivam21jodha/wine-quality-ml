# Red Wine Quality: Clustering, Regression and Classification

Complete ML pipeline on the Red Wine Quality dataset (Cortez et al., 2009): can chemistry predict a sommelier's score? Random Forest regression reaches R² 0.532 (RMSE 0.55 quality points) and a class-weighted classifier flags "good" wines at 93.1 percent accuracy with F1 0.74 on the rare positive class.

## Problem
Wine quality is judged subjectively by human experts. If chemical measurements alone can predict those judgements, quality control, pricing and vineyard decisions can be automated. The honest headline: they partly can, and the gap is itself informative.

## Data
1,599 Portuguese Vinho Verde red wines from OpenML (wine-quality-red), 11 physicochemical features, expert quality scores 0 to 10. No missing values; scores concentrate heavily in the 5 to 6 band, making both tails rare.

## Method
- EDA: quality distribution, correlation analysis (alcohol +0.48, volatile acidity -0.39 vs quality)
- Unsupervised: standardisation, PCA, K-Means with elbow and silhouette validation
- Regression: Random Forest predicting the exact quality score, five-fold cross-validation
- Classification: binary "good wine" target (quality >= 7, only 13.6 percent of samples), imbalance handled with class_weight='balanced' rather than resampling

## Results
| Task | Metric | Value |
|---|---|---|
| Regression | R² (held-out) | 0.532 |
| Regression | RMSE | 0.55 quality points |
| Classification | Accuracy | 93.1 percent |
| Classification | F1 (good wines) | 0.74 |
| Classification | Precision / Recall (good) | 0.76 / 0.72 |

Alcohol content is the strongest single predictor of quality; volatile acidity (vinegar taste) the strongest negative one. The moderate R² is a finding, not a failure: expert ratings carry subjectivity that chemistry cannot fully explain, and the model is honest about that ceiling.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook wine_quality_ml.ipynb
```

## What I would do next
- Ordinal regression instead of treating scores as continuous
- Calibrate classifier probabilities for use as a QC screening threshold
- Compare class weighting against SMOTE (used in my Adult Income project) on the same split
