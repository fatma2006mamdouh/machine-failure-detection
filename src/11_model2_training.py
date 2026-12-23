###################################################
# Build & Train Model 2 
##################################################

#Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import cross_validate, GridSearchCV
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
    classification_report,
    multilabel_confusion_matrix
)

#Load Dataset
data=np.load("Data/processed/model2/model2_data.npz")

X_train=data["X_train"]
y_train=data["y_train"]
X_test=data["X_test"]
y_test=data["y_test"]

print("X_train shape: ",X_train.shape)
print("y_train shape: ",y_train.shape)
print("X_test shape: ",X_test.shape)
print("y_test shape: ",y_test.shape)

target_names=data["target_names"]
print("\nTarget Names:")
print(target_names)

#Create the three baseline pipeline models
models={
    'KNN':Pipeline([('knn',MultiOutputClassifier(KNeighborsClassifier()))]),
    'Random Forest':Pipeline([('rf',MultiOutputClassifier(RandomForestClassifier(random_state=42)))]),
    'Logistic Regression':Pipeline([("lr",MultiOutputClassifier(LogisticRegression()))])
    }


# Create Multilabel Stratified Cross-Validation
mskf=MultilabelStratifiedKFold(n_splits=3,shuffle=True,random_state=42)

cv_results=[]
complexity_results=[]

# Train and evaluate each model
for model_name, pipeline in models.items():
    scores=cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=mskf,
        scoring=["accuracy","precision_micro","recall_micro","f1_micro","f1_macro"],
        return_estimator=True
    )
    # Save validation results
    cv_results.append({
        'Model':model_name,
        'Mean Accuracy':scores['test_accuracy'].mean(),
        'Mean precision_micro':scores['test_precision_micro'].mean(),
        'Mean recall_micro':scores['test_recall_micro'].mean(),
        'Mean f1_micro':scores['test_f1_micro'].mean(),
        'Mean f1_macro':scores['test_f1_macro'].mean(),
        'Mean Fit Time':scores['fit_time'].mean()
    })
    
    # Calculate model complexity
    if model_name=='KNN':
        complexity=len(X_train)
        
    elif model_name=='Random Forest':
        all_depths=[]
        for estimator in scores["estimator"]:
            model=estimator.named_steps["rf"]
            for classifier in model.estimators_:
                for tree in classifier.estimators_:
                    all_depths.append(tree.tree_.max_depth)
        complexity=np.mean(all_depths)
        
    elif model_name=='Logistic Regression':
        complexity=scores['estimator'][0].named_steps['lr'].estimators_[0].coef_.shape[1]
        
    complexity_results.append({
        'Model':model_name,
        'Complexity Measure':complexity
    })


# Display Cross-Validation Results.
cv_results_df=pd.DataFrame(cv_results)
print('\n===== 3-Fold Cross-Validation Results =====')
print(cv_results_df.to_string(index=False))

# Display Model Complexity
complexity_df=pd.DataFrame(complexity_results)
print('\n===== Model Complexity =====')
print(complexity_df.to_string(index=False))


#Hyperparameter Tuning 
#KNN
knn_params={
    'knn__estimator__n_neighbors':[3,5,7,9,11],
    'knn__estimator__weights':['uniform','distance'],
    'knn__estimator__metric':['euclidean','manhattan']
}
knn_grid=GridSearchCV(
    estimator=models['KNN'],
    param_grid=knn_params,
    cv=mskf,
    scoring='f1_macro',
    n_jobs=-1
)
knn_grid.fit(X_train,y_train)
print('\nBest KNN parameters:',knn_grid.best_params_)
print('Best KNN f1_macro Score:',knn_grid.best_score_)

#Random Forest
rf_params = {
    'rf__estimator__n_estimators':[100,200],
    'rf__estimator__max_depth':[10,20,None],
    'rf__estimator__min_samples_split':[2,5],
    'rf__estimator__min_samples_leaf':[1,2]
}

rf_grid=GridSearchCV(
    estimator=models['Random Forest'],
    param_grid=rf_params,
    cv=mskf,
    scoring='f1_macro',
    n_jobs=-1
)
rf_grid.fit(X_train,y_train)
print('\nBest Random Forest parameters:',rf_grid.best_params_)
print('Best Random Forest f1_macro Score:',rf_grid.best_score_)

#Logistic Regression
lr_params = {
    'lr__estimator__alpha':[0.01,0.1,1,10,100],
    'lr__estimator__class_weight':[None,'balanced']
}
lr_grid=GridSearchCV(
    estimator=models['Logistic Regression'],
    param_grid=lr_params,
    cv=mskf,
    scoring='f1_macro',
    n_jobs=-1
)
lr_grid.fit(X_train,y_train)
print('\nBest Logistic Regression parameters:',lr_grid.best_params_)
print('Best Logistic Regression f1_macro Score:',lr_grid.best_score_)


# Baseline vs Tuned Models Comparison
# Store the best tuned models
tuned_models={
    'KNN':knn_grid.best_estimator_,
    'Random Forest':rf_grid.best_estimator_,
    'Logistic Regression':lr_grid.best_estimator_
}

comparison_results=[]

for model_name in models:
    # Baseline model
    baseline_scores=cross_validate(
        models[model_name],
        X_train,
        y_train,
        cv=mskf,
        scoring=["accuracy","precision_micro","recall_micro","f1_micro","f1_macro"],
)
    # Tuned model
    tuned_scores = cross_validate(
        tuned_models[model_name],
        X_train,
        y_train,
        cv=mskf,
        scoring=["accuracy","precision_micro","recall_micro","f1_micro","f1_macro"],
    )
    # Store comparison results
    comparison_results.append({
        'Model': model_name,
        'Baseline Mean Accuracy':baseline_scores['test_accuracy'].mean(),
        'Tuned Mean Accuracy':tuned_scores['test_accuracy'].mean(),
        'Baseline Mean precision_micro':baseline_scores['test_precision_micro'].mean(),
        'Tuned Mean precision_micro':tuned_scores['test_precision_micro'].mean(),
        'Baseline Mean recall_micro':baseline_scores['test_recall_micro'].mean(),
        'Tuned Mean recall_micro':tuned_scores['test_recall_micro'].mean(),
        'Baseline Mean f1_micro':baseline_scores['test_f1_micro'].mean(),
        'Tuned Mean f1_micro':tuned_scores['test_f1_micro'].mean(),
        'Baseline Mean f1_macro':baseline_scores['test_f1_macro'].mean(),
        'Tuned Mean f1_macro':tuned_scores['test_f1_macro'].mean(),
        'Baseline Mean Fit Time':baseline_scores['fit_time'].mean(),
        'Tuned Mean Fit Time':tuned_scores['fit_time'].mean(),
    })


# Display comparison
comparison_df=pd.DataFrame(comparison_results)
print("\n===== Baseline vs Tuned Comparison =====")
print(comparison_df.round(4).to_string(index=False))

# Simple Baseline vs Tuned Comparison
comparison_df.plot(
    x='Model',
    y=['Baseline Mean f1_macro','Tuned Mean f1_macro'],
    kind='bar',
    figsize=(8,5)
)
plt.title('Baseline vs Tuned Models (Mean Macro F1)')
plt.ylabel('f1_macro Score')
plt.ylim(0,1)
plt.xticks(rotation=0)
plt.grid(axis='y',alpha=0.3)
plt.tight_layout()
plt.show()

# Select Best Candidate
best_model=rf_grid.best_estimator_

print("\n===== Selected Candidate =====")
print("Selected Model: Tuned Random Forest")
print("Best Validation f1_macro Score:",rf_grid.best_score_)
print("Best Parameters:",rf_grid.best_params_)

# Final Test Evaluation
# Predict on unseen test data
y_pred = best_model.predict(X_test)

print("\n===== Final Random Forest Test Results =====")
print("Subset Accuracy:", accuracy_score(y_test,y_pred))
print("Micro Precision:",precision_score(y_test,y_pred, average='micro',zero_division=0))
print("Micro Recall:",recall_score(y_test,y_pred, average='micro',zero_division=0))
print("Micro F1:",f1_score(y_test,y_pred,average='micro',zero_division=0))
print("Macro F1:",f1_score(y_test,y_pred,average='macro',zero_division=0))


# Separate Confusion Matrix for Each Target
cms=multilabel_confusion_matrix(y_test,y_pred)

for i,target in enumerate(target_names):
    print(f"\nConfusion Matrix  {target}:")
    print(cms[i])
    
    ConfusionMatrixDisplay(
        confusion_matrix=cms[i],
        display_labels=['No','Yes']
    ).plot()
    
    plt.title(f'Confusion Matrix - {target}')
    plt.show()


# Classification Report
print("\n===== Classification Report =====")
print(classification_report(y_test,y_pred,target_names=target_names,zero_division=0))

OUTPUT_DIR = Path("Data/training/model 2")
joblib.dump(best_model,OUTPUT_DIR / "best_model2.joblib")