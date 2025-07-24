#!/usr/bin/env python3
"""
Quick Baseline Test for Jigsaw Rules Classification
Tests the enhanced baseline and generates submission file
"""

import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    """Enhanced text cleaning for Reddit comments"""
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'/r/\w+', '', text)
    text = re.sub(r'/u/\w+', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'[^\w\s.!?,]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_text_features(text):
    """Extract additional text features"""
    if pd.isna(text) or text == '':
        return {
            'text_length': 0, 'word_count': 0, 'avg_word_length': 0,
            'exclamation_count': 0, 'question_count': 0, 'uppercase_ratio': 0
        }
    
    text = str(text)
    features = {
        'text_length': len(text),
        'word_count': len(text.split()),
        'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
        'exclamation_count': text.count('!'),
        'question_count': text.count('?'),
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0
    }
    return features

def create_rule_aware_features(df):
    """Create rule-aware features"""
    # Rule and subreddit encoding
    rule_encoder = {rule: idx for idx, rule in enumerate(df['rule'].unique())}
    df['rule_encoded'] = df['rule'].map(rule_encoder)
    
    subreddit_encoder = {sub: idx for idx, sub in enumerate(df['subreddit'].unique())}
    df['subreddit_encoded'] = df['subreddit'].map(subreddit_encoder)
    
    # Example similarity features if available
    if 'positive_example_1' in df.columns:
        df['pos_example_1_similarity'] = df.apply(
            lambda row: len(set(row['cleaned_body'].split()) & set(str(row['positive_example_1']).split())) / 
                       max(len(set(row['cleaned_body'].split())), 1), axis=1
        )
        df['pos_example_2_similarity'] = df.apply(
            lambda row: len(set(row['cleaned_body'].split()) & set(str(row['positive_example_2']).split())) / 
                       max(len(set(row['cleaned_body'].split())), 1), axis=1
        )
        df['neg_example_1_similarity'] = df.apply(
            lambda row: len(set(row['cleaned_body'].split()) & set(str(row['negative_example_1']).split())) / 
                       max(len(set(row['cleaned_body'].split())), 1), axis=1
        )
        df['neg_example_2_similarity'] = df.apply(
            lambda row: len(set(row['cleaned_body'].split()) & set(str(row['negative_example_2']).split())) / 
                       max(len(set(row['cleaned_body'].split())), 1), axis=1
        )
        df['pos_similarity_avg'] = (df['pos_example_1_similarity'] + df['pos_example_2_similarity']) / 2
        df['neg_similarity_avg'] = (df['neg_example_1_similarity'] + df['neg_example_2_similarity']) / 2
        df['violation_indicator'] = df['pos_similarity_avg'] - df['neg_similarity_avg']
    
    return df

def main():
    print("🚀 JIGSAW RULES CLASSIFICATION - QUICK BASELINE TEST")
    print("=" * 60)
    
    # Load data
    try:
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
        print("✓ Data loaded successfully")
    except FileNotFoundError:
        print("⚠ Using sample data")
        import subprocess
        subprocess.run(['python', 'data_structure_analysis.py'], capture_output=True)
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
    
    print(f"Training data: {train_df.shape}")
    print(f"Test data: {test_df.shape}")
    
    # Preprocessing
    print("\n📝 Preprocessing data...")
    train_df['cleaned_body'] = train_df['body'].apply(clean_text)
    test_df['cleaned_body'] = test_df['body'].apply(clean_text)
    
    # Extract features
    text_features = train_df['body'].apply(extract_text_features)
    text_features_df = pd.DataFrame(text_features.tolist())
    train_df = pd.concat([train_df, text_features_df], axis=1)
    
    test_text_features = test_df['body'].apply(extract_text_features)
    test_text_features_df = pd.DataFrame(test_text_features.tolist())
    test_df = pd.concat([test_df, test_text_features_df], axis=1)
    
    # Rule-aware features
    train_df = create_rule_aware_features(train_df)
    test_df = create_rule_aware_features(test_df)
    
    # Feature engineering
    print("🔧 Creating features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=3000, ngram_range=(1, 3), min_df=2, max_df=0.95,
        stop_words='english', sublinear_tf=True
    )
    
    X_tfidf = tfidf_vectorizer.fit_transform(train_df['cleaned_body'])
    X_test_tfidf = tfidf_vectorizer.transform(test_df['cleaned_body'])
    
    # Base features that should always be available
    base_features = [
        'rule_encoded', 'subreddit_encoded', 'text_length', 'word_count',
        'avg_word_length', 'exclamation_count', 'question_count', 'uppercase_ratio'
    ]
    
    # Check which features are available
    available_features = [f for f in base_features if f in train_df.columns]
    print(f"Available features: {available_features}")
    
    # Add rule-aware features if they exist
    rule_features = ['pos_similarity_avg', 'neg_similarity_avg', 'violation_indicator']
    for feature in rule_features:
        if feature in train_df.columns:
            available_features.append(feature)
    
    print(f"Final feature set: {available_features}")
    
    X_additional = train_df[available_features].values
    X_test_additional = test_df[available_features].values
    
    X_combined = hstack([X_tfidf, X_additional])
    X_test_combined = hstack([X_test_tfidf, X_test_additional])
    
    y = train_df['rule_violation']
    
    print(f"Feature matrix shape: {X_combined.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Model training
    print("\n🤖 Training models...")
    
    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_combined, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Test multiple models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'LightGBM': lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, random_state=42, verbose=-1),
        'XGBoost': xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, random_state=42, eval_metric='auc')
    }
    
    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        val_pred_proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_pred_proba)
        results[name] = auc
        print(f"{name} AUC: {auc:.4f}")
    
    # Select best model
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    best_auc = results[best_model_name]
    
    print(f"\n🏆 Best model: {best_model_name} (AUC: {best_auc:.4f})")
    
    # Cross-validation
    print("\n📊 Cross-validation...")
    cv_scores = cross_val_score(best_model, X_combined, y, cv=5, scoring='roc_auc')
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Generate predictions
    print("\n📤 Generating predictions...")
    test_pred_proba = best_model.predict_proba(X_test_combined)[:, 1]
    
    submission_df = pd.DataFrame({
        'row_id': test_df['row_id'],
        'rule_violation': test_pred_proba
    })
    
    submission_df.to_csv('submission.csv', index=False)
    print("✓ Submission file saved as 'submission.csv'")
    
    # Performance summary
    print("\n" + "=" * 60)
    print("📈 PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"Validation AUC: {best_auc:.4f}")
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"Predictions generated: {len(test_pred_proba)}")
    print(f"Prediction range: {test_pred_proba.min():.4f} - {test_pred_proba.max():.4f}")
    
    # Competition targets
    print("\n🎯 COMPETITION TARGETS:")
    print(f"Traditional ML Baseline: 0.543 {'✓' if best_auc > 0.543 else '❌'}")
    print(f"CV Leader: 0.571 {'✓' if cv_scores.mean() > 0.571 else '❌'}")
    print(f"Current Best: 0.588 {'✓' if cv_scores.mean() > 0.588 else '❌'}")
    
    print("\n✅ Ready for submission!")
    print("Upload 'submission.csv' to Kaggle to get your first score.")

if __name__ == "__main__":
    main() 