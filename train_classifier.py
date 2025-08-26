import os
import re
import glob
import json
import random, pickle
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, cross_validate
)
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    f1_score, make_scorer, accuracy_score, recall_score, precision_score
)

warnings.filterwarnings('ignore')

def postprocess_features(encoded_features):
    """Your existing postprocessing function"""
    # Process numeric answers
    numeric_features = ['member_late_numeric', 'member_camera_off_numeric', 'member_camera_ceiling_floor', 
                    'member_dark_numeric', 'member_privacy_issue', 'member_cigarette_numeric', 
                    'member_drinks_numeric', 'member_passive', 'member_self_harm']

    # Process scale ratings 
    scale_features = ['member_missed_session_question', 'member_denies_changes', 'member_lecturer_behavior',
                    'member_monopolize', 'member_unfocused', 'member_arrogant', 'member_disengaged',
                    'member_distressed', 'member_angry', 'member_afraid', 'member_minimizes']

    # Process yes/no questions
    yesno_features = ['member_absence_question', 'member_missed_session_answer']

    processed_features = {}

    for key, value in encoded_features.items():
        if key in numeric_features:
            # Extract first number
            match = re.search(r'\d+', value)
            processed_features[key] = int(match.group()) if match else None
            
        elif key in scale_features:
            # Extract rating number
            match = re.search(r'Rating: (\d+)/5', value)
            processed_features[key] = int(match.group(1)) if match else None
            
        elif key in yesno_features:
            # Extract first yes/no
            match = re.search(r'^(Yes|No)', value)
            processed_features[key] = match.group(1) if match else None
    
    return processed_features

def prepare_data(data_list, labels):
    """
    Convert list of processed features to a DataFrame suitable for modeling
    
    Args:
        data_list: List of dictionaries containing processed features
        labels: Binary labels (0 or 1) for each sample
    
    Returns:
        X: Feature matrix
        y: Labels
        feature_names: List of feature names
    """
    # Convert to DataFrame
    df = pd.DataFrame(data_list)
    
    # Convert yes/no to binary
    yesno_columns = ['member_absence_question', 'member_missed_session_answer']
    for col in yesno_columns:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(df)
    
    feature_names = df.columns.tolist()
    
    return X, np.array(labels), feature_names

def load_data_from_file(file_path):
    with open(file_path) as f:
        data = json.load(f)
    
    features = []
    labels = []
    
    for encoded_feature_dict in data:
        features.append(encoded_feature_dict['processed_features'])
        labels.append(encoded_feature_dict['metadata']['label'])
    
    return features, labels

def perform_cv_with_model_selection(X, y, models, scaled_models, cv_folds=5, random_state=42):
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    cv_results = {}
    
    print(f"\n{'='*80}")
    print(f"{'CROSS-VALIDATION WITH MODEL SELECTION':<80}")
    print(f"{'='*80}")
    print(f"{'Model':<20} {'CV Mean F1':<12} {'CV Std F1':<12} {'Best Fold F1':<13}")
    print('-'*80)
    
    for name, model_template in models.items():
        fold_models = []
        fold_scores = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            
            model = clone(model_template)
            
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            if name in scaled_models:
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train_fold)
                X_val_scaled = scaler.transform(X_val_fold)
                model.fit(X_train_scaled, y_train_fold)
                y_pred = model.predict(X_val_scaled)
                y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
                fold_models.append({'model': model, 'scaler': scaler})
            else:
                model.fit(X_train_fold, y_train_fold)
                y_pred = model.predict(X_val_fold)
                y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
                fold_models.append({'model': model, 'scaler': None})
            
            # 计算这个fold的性能
            fold_f1 = f1_score(y_val_fold, y_pred)
            fold_acc = accuracy_score(y_val_fold, y_pred)
            fold_auc = roc_auc_score(y_val_fold, y_pred_proba)
            fold_recall = recall_score(y_val_fold, y_pred)
            fold_scores.append({
                'f1': fold_f1,
                'accuracy': fold_acc,
                'auc': fold_auc,
                'recall': fold_recall,
            })
        
        mean_f1 = np.mean([score['f1'] for score in fold_scores])
        std_f1 = np.std([score['f1'] for score in fold_scores])
        mean_acc = np.mean([score['accuracy'] for score in fold_scores])
        std_acc = np.std([score['accuracy'] for score in fold_scores])
        mean_auc = np.mean([score['auc'] for score in fold_scores])
        std_auc = np.std([score['auc'] for score in fold_scores])
        mean_recall = np.mean([score['recall'] for score in fold_scores])
        std_recall = np.std([score['recall'] for score in fold_scores])
        mean_precision = np.mean([score['f1'] for score in fold_scores])
        std_precision = np.std([score['f1'] for score in fold_scores])
        
        best_fold_idx = np.argmax([score['f1'] for score in fold_scores])
        best_model_info = fold_models[best_fold_idx]
        best_fold_f1 = fold_scores[best_fold_idx]['f1']
        
        cv_results[name] = {
            'best_model': best_model_info['model'],
            'best_scaler': best_model_info['scaler'],
            'best_fold_f1': best_fold_f1,
            'mean_f1': mean_f1,
            'std_f1': std_f1,
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'mean_auc': mean_auc,
            'std_auc': std_auc,
            'mean_recall': mean_recall,
            'std_recall': std_recall,
            'mean_precision': mean_precision,
            'std_precision': std_precision,
            'all_fold_scores': fold_scores
        }
        
        print(f"{name:<20} {mean_f1:<12.3f} {std_f1:<12.3f} {best_fold_f1:<13.3f}")
    
    print('-'*80)
    
    best_model_name = max(cv_results.items(), 
                         key=lambda x: x[1]['mean_f1'])[0]
    
    print(f"Best model by CV F1: {best_model_name} ({cv_results[best_model_name]['mean_f1']:.3f})")
    
    return cv_results, best_model_name

def build_model_with_cv_selection(X_train, y_train, X_test, y_test, cv_folds=5):
    
    models = {
        'Logistic Regression': LogisticRegression(
                penalty='elasticnet',
                C=1.0,
                l1_ratio=0.1,
                solver='saga',
                class_weight={0: 1, 1: 2},
                max_iter=1000,
                random_state=42
        ),
    }
    
    scaled_models = ['Logistic Regression', 'SVM', 'K-Nearest Neighbors', 'Neural Network']
    
    cv_results, best_model_name = perform_cv_with_model_selection(
        X_train, y_train, models, scaled_models, cv_folds
    )
    
    best_model_info = cv_results[best_model_name]
    best_model = best_model_info['best_model']
    best_scaler = best_model_info['best_scaler']
    
    if best_scaler:
        X_test_scaled = best_scaler.transform(X_test)
        y_test_pred = best_model.predict(X_test_scaled)
        y_test_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    test_performance = {
        'model_name': best_model_name,
        'test_f1': f1_score(y_test, y_test_pred),
        'test_accuracy': accuracy_score(y_test, y_test_pred),
        'test_precision': precision_score(y_test, y_test_pred),
        'test_recall': recall_score(y_test, y_test_pred),
        'test_auc': roc_auc_score(y_test, y_test_pred_proba),
        'cv_mean_f1': best_model_info['mean_f1'],
        'cv_std_f1': best_model_info['std_f1'],
        'cv_mean_accuracy': best_model_info['mean_accuracy'],
        'cv_std_accuracy': best_model_info['std_accuracy'],
        'cv_mean_auc': best_model_info['mean_auc'],
        'cv_std_auc': best_model_info['std_auc'],
        'cv_mean_recall': best_model_info['mean_recall'],
        'cv_std_recall': best_model_info['std_recall'],
    }
    
    return test_performance, best_model, cv_results

import json, os, glob

result_files = glob.glob('results/results_*.json')
sample_data = []
sample_labels = []


for file in result_files:
    with open(file) as f:
        data = json.load(f)

        for encoded_feature_dict in data:
            sample_data.append(encoded_feature_dict['processed_features'])
            sample_labels.append(encoded_feature_dict['metadata']['label'])  # List of 0s and 1s

sample_data_test = []
sample_labels_test = []

pilot_result_files = glob.glob('results*.json')
for pilot_result_file in pilot_result_files:
    with open(pilot_result_file) as ft:
        data_test = json.load(ft)
        

    # Example of how to use:
for encoded_feature_dict in data_test:
    sample_data_test.append(encoded_feature_dict['processed_features'])
    sample_labels_test.append(encoded_feature_dict['metadata']['label'])  # List of 0s and 1s


X, y, feature_names = prepare_data(sample_data, sample_labels)

# # Prepare test data
Xtest, ytest, _ = prepare_data(sample_data_test, sample_labels_test)
test_performance, cv_results = build_model_with_cv_selection(X, y, Xtest, ytest)

best_model_name = test_performance['model_name']
best_model_info = cv_results[best_model_name]

trained_classifier = best_model_info['best_model']
trained_scaler = best_model_info['best_scaler']

save_dir = 'saved_models'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

classifier_path = os.path.join(save_dir, 'best_classifier.pkl')
with open(classifier_path, 'wb') as f:
    pickle.dump(trained_classifier, f)

if trained_scaler is not None:
    scaler_path = os.path.join(save_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(trained_scaler, f)