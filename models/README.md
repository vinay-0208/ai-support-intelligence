# Serialized Model Artifacts

This directory stores trained classical ML model artifacts (e.g., `baseline_tfidf_lr.joblib`).
Binary model files (`*.joblib`, `*.pkl`) are excluded from Git via `.gitignore` and can be reproduced deterministically via:

```powershell
python -m services.train_baseline
```
