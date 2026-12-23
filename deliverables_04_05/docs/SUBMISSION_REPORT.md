# Machine Failure Detection: Stages 04 and 05

## 1. Objective
Predict machine failure (binary, Model 1) on AI4I 2020, evaluate and explain it, and serve it in Streamlit. No team model was retrained or changed.

## 2. Data, cleaning, features
- 10,000 rows. 18 rows with a failure-type flag but `Machine failure = 0` were relabelled 1. 9 failures with no type are flagged "Unknown".
- Corrected target: 357 failures (3.57%). Stratified 80/20 split, seed 42 (71 test failures). Scaler and encoder fitted on training data only.
- EDA plots are in `Data/analysis/`.
- Engineered: `Temperature Difference [K]` = Process - Air; `Mechanical Power Proxy` = Torque * rpm (a proxy, not watts).
- `train_sample_weights` only acts if passed to `.fit()`. The Model 1 training script does not pass it, and the saved forest has `class_weight=None`.

## 3. Baseline vs tuned (5-fold CV on training data, selection metric F1)
| Model | Baseline F1 | Tuned F1 | Baseline recall | Tuned recall |
|---|---|---|---|---|
| Random Forest (selected) | 0.804 | 0.806 | 0.696 | 0.699 |
| KNN | 0.475 | 0.533 | 0.336 | 0.416 |
| Logistic Regression | 0.354 | 0.407 | 0.234 | 0.283 |

These numbers come from running `src/10_model1_training.py` once in memory with saving disabled. Its final forest gave the same test probabilities as `best_model1.joblib`. Tuning added very little to the forest.

## 4. Test results (threshold 0.50)
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.9845 | 0.917 | 0.620 | 0.739 | 0.944 | 0.848 |

Confusion matrix: TN 1925, FP 4, **FN 27**, TP 44. Always predicting "healthy" scores 0.9645 accuracy, so recall matters more. **The model misses 38% of failures.**

## 5. Error analysis
| Mode (flags can overlap) | Test failures | Missed |
|---|---|---|
| TWF tool wear | 7 | 7 |
| RNF random | 4 | 4 |
| Unknown | 3 | 3 |
| OSF overstrain | 21 | 9 |
| HDF heat dissipation | 25 | 5 |
| PWF power | 13 | 0 |

Missed failures have high median tool wear (202 min vs 107 for true negatives). 18 of the 27 are Type L, which is also the largest group. Rows are in `eval_xai/outputs/misclassified.csv`.

## 6. Reliability
- Selection used cross-validation F1 on training data, not test data.
- Caveats: `src/9_feature_engineering_comparison.py` compared feature sets on the same test split, so test figures may be somewhat optimistic. The scaler was fitted before CV folds (little effect on a forest). This split had also been scored by the team's training script.
- Test recall (0.62) is below CV recall (0.70). With only 71 failures the uncertainty is large.
- Scores are **raw, uncalibrated** forest outputs. Brier 0.0109; see `reliability_table.csv`. In the 0.3 to 0.5 bin, 14 of 19 were failures, so 0.50 may be too high. Choose any new threshold from training out-of-fold scores, not from test data.

## 7. Explainability (SHAP TreeExplainer, class 1, probability units)
- Global: rotational speed and tool wear lead, then temperature difference, torque and power proxy. Type matters little.
- Caught failure (score 0.99; PWF and OSF): power proxy +0.65 and torque +0.30. High mechanical load is physically plausible.
- Near miss (score 0.50; OSF): 208 min wear, 53 Nm. Wear (+0.27) and torque (+0.11) raised the score, but not above the threshold.
- Healthy (score about 0): moderate torque and power lowered the score despite 187 min wear.
- Domain fit: load, wear and poor heat removal are plausible drivers.
- Limits: SHAP describes the model, not causes. Torque, speed and the power proxy are correlated and share credit, as do the temperatures and their difference.

## 8. Limitations
- Class imbalance (3.57%). The data is synthetic and is not evidence of performance on real machines.
- RNF is random by design and very rare, so sensor inputs are not expected to predict it. RNF-only rows relabelled as failures add noise to the Model 1 target.
- Model 2 (TWF, HDF, PWF, OSF, RNF, Unknown) was not evaluated here. The team's feature comparison (separate comparison forests, not `best_model2.joblib`) gave RNF F1 0.286 with engineered features.
- The preprocessor was saved with scikit-learn 1.8.0 and the model with 1.10.0. Under 1.10.0 the rebuilt test matrix matches the saved one, but re-saving both in one version is advisable.
- Not for safety or maintenance decisions without further validation.

## 9. Run locally (Python 3.13, from the project root)
    pip install -r deliverables_04_05/requirements.txt
    python deliverables_04_05/eval_xai/evaluate_and_explain.py
    streamlit run deliverables_04_05/app/streamlit_app.py

## 10. Deploy on Streamlit Community Cloud
1. Create a GitHub repository with `src/`, `Data/`, `deliverables_04_05/` at its root. Do not commit `.venv/`.
2. Confirm the model, preprocessor, npz and cleaned CSV are included (check `.gitignore`).
3. At share.streamlit.io choose Create app, then select the repository and branch.
4. Main file path: `deliverables_04_05/app/streamlit_app.py`.
5. In Advanced settings choose Python 3.13. `runtime.txt` is only a record; do not rely on it.
6. Deploy. The cloud finds `app/requirements.txt` (next to the entry file). Keep it identical to `deliverables_04_05/requirements.txt`.

## 11. Demo script (about 3 minutes)
1. Keep the defaults and press Predict: no failure flagged.
2. Set rpm 1300, torque 70, wear 220: failure flagged. Read out the top SHAP effects.
3. Clear air temperature, then type `abc`: show the error messages.
4. Show global importance.
5. Close with: recall is 0.62, scores are uncalibrated, tool-wear failures were all missed.
