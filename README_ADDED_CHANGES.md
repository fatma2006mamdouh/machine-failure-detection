# Machine Failure ML Project

## Run order
Run the scripts from the project root folder:

1. `python src/1_data_understanding.py`
2. `python src/2_failure_distribution.py`
3. `python src/3_data_validation.py`
4. `python src/4_outlier_detection.py`
5. `python src/5_eda.py`
6. `python src/6_data_cleaning.py`
7. `python src/7_preprocessing_model1.py`
8. `python src/8_preprocessing_model2.py`
9. `python src/9_feature_engineering_comparison.py`

## What was added
- Project-relative paths based on the script location, so the scripts work with the existing `Data/` folder on case-sensitive systems.
- Two input-only engineered features in both preprocessing pipelines:
  - `Temperature Difference [K]` = Process temperature - Air temperature.
  - `Mechanical Power Proxy` = Torque * Rotational speed.
- Class distribution reports for Model 1 and each Model 2 target. Balanced training sample weights are now saved too; no synthetic samples or test-set resampling are used.
- A before/after feature comparison script using the same fixed train/test split for each feature set. It saves results to `Data/processed/feature_comparison/`.
- Feature notes saved beside each model's preprocessing outputs.
- Model 1 balanced sample weights are stored as `train_sample_weights` inside `model1_data.npz`; the matching class-weight table is `model1/class_weights_model1.csv`.
- Model 2 stores one training-weight column per target in `train_sample_weights` inside `model2_data.npz`, in this order: TWF, HDF, PWF, OSF, RNF. The matching table is `model2/class_weights_model2.csv`. When training a separate classifier for each failure type, use the corresponding weight column as `sample_weight`.

## Important notes
- Existing corrected targets, unknown-reason handling, model splits, and original sensor columns were preserved.
- Scaling and encoding are fitted on training data only.
- The comparison script uses Random Forest models only as a controlled feature check; it does not replace or overwrite the team's final model-training code.
- The saved sample weights are prepared for the model-training stage; they do not automatically change a model unless its `.fit()` call receives the weights.
- Review the comparison CSV before deciding whether to keep both engineered features. In particular, check the per-label RNF score for Model 2 because it is a rare target and the current comparison score decreases after adding the engineered features.
- The supplied ZIP did not contain the team's final model-training/evaluation scripts, so this update does not claim that final models have been retrained. It completes the preprocessing outputs and provides the weights needed by the training stage.
