#!/usr/bin/env python3
"""
Simple Baseline for Jigsaw Rules Classification
Quick test with basic features to get started
"""

import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    """Basic text cleaning"""
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_basic_features(text):
    """Extract basic text features"""
    if pd.isna(text) or text == '':
        return {
            'text_length': 0, 'word_count': 0, 'avg_word_length': 0
        }
    
    text = str(text)
    words = text.split()
    features = {
        'text_length': len(text),
        'word_count': len(words),
        'avg_word_length': np.mean([len(word) for word in words]) if words else 0
    }
    return features

def main():
    print("🚀 JIGSAW RULES CLASSIFICATION - SIMPLE BASELINE")
    print("=" * 50)
    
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
    
    # Basic preprocessing
    print("\n📝 Preprocessing data...")
    train_df['cleaned_body'] = train_df['body'].apply(clean_text)
    test_df['cleaned_body'] = test_df['body'].apply(clean_text)
    
    # Extract basic features
    text_features = train_df['body'].apply(extract_basic_features)
    text_features_df = pd.DataFrame(text_features.tolist())
    train_df = pd.concat([train_df, text_features_df], axis=1)
    
    test_text_features = test_df['body'].apply(extract_basic_features)
    test_text_features_df = pd.DataFrame(test_text_features.tolist())
    test_df = pd.concat([test_df, test_text_features_df], axis=1)
    
    # Simple rule and subreddit encoding
    rule_encoder = {rule: idx for idx, rule in enumerate(train_df['rule'].unique())}
    train_df['rule_encoded'] = train_df['rule'].map(rule_encoder)
    test_df['rule_encoded'] = test_df['rule'].map(rule_encoder)
    
    subreddit_encoder = {sub: idx for idx, sub in enumerate(train_df['subreddit'].unique())}
    train_df['subreddit_encoded'] = train_df['subreddit'].map(subreddit_encoder)
    test_df['subreddit_encoded'] = test_df['subreddit'].map(subreddit_encoder)
    
    # Feature engineering
    print("🔧 Creating features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=1000, ngram_range=(1, 2), min_df=1, max_df=0.9,
        stop_words='english'
    )
    
    X_tfidf = tfidf_vectorizer.fit_transform(train_df['cleaned_body'])
    X_test_tfidf = tfidf_vectorizer.transform(test_df['cleaned_body'])
    
    # Additional features
    additional_features = ['rule_encoded', 'subreddit_encoded', 'text_length', 'word_count', 'avg_word_length']
    X_additional = train_df[additional_features].values
    X_test_additional = test_df[additional_features].values
    
    # Combine features
    from scipy.sparse import hstack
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
    
    # Test models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'LightGBM': lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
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
    cv_scores = cross_val_score(best_model, X_combined, y, cv=3, scoring='roc_auc')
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
    print("\n" + "=" * 50)
    print("📈 PERFORMANCE SUMMARY")
    print("=" * 50)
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