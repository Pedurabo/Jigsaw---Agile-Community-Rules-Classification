#!/usr/bin/env python3
"""
Data Structure Analysis for Jigsaw Rules Classification
Based on the actual competition dataset description
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_train_data_structure():
    """Analyze the expected structure of train.csv"""
    print("📊 TRAIN.CSV STRUCTURE ANALYSIS")
    print("=" * 50)
    
    expected_columns = [
        'body',                    # Comment text
        'rule',                    # Rule being violated
        'subreddit',               # Subreddit where comment was made
        'positive_example_1',      # Example of rule violation
        'positive_example_2',      # Another example of rule violation
        'negative_example_1',      # Example of non-violation
        'negative_example_2',      # Another example of non-violation
        'rule_violation'           # Binary target (0/1)
    ]
    
    print("Expected columns in train.csv:")
    for i, col in enumerate(expected_columns, 1):
        print(f"{i:2d}. {col}")
    
    print("\n📋 KEY INSIGHTS:")
    print("• Multi-rule classification (not binary)")
    print("• Training data contains only 2 rules")
    print("• Test data contains additional unseen rules")
    print("• Models must generalize to unseen rules")
    print("• Each rule has positive/negative examples")
    
    return expected_columns

def analyze_test_data_structure():
    """Analyze the expected structure of test.csv"""
    print("\n📊 TEST.CSV STRUCTURE ANALYSIS")
    print("=" * 50)
    
    expected_columns = [
        'row_id',                  # Unique identifier
        'body',                    # Comment text
        'rule',                    # Rule (may include unseen rules)
        'subreddit'                # Subreddit
    ]
    
    print("Expected columns in test.csv:")
    for i, col in enumerate(expected_columns, 1):
        print(f"{i:2d}. {col}")
    
    print("\n⚠️  CHALLENGES:")
    print("• Test set contains rules not seen in training")
    print("• Must predict rule_violation probability")
    print("• Need to generalize across different rules")
    
    return expected_columns

def analyze_submission_format():
    """Analyze the submission format"""
    print("\n📊 SUBMISSION FORMAT ANALYSIS")
    print("=" * 50)
    
    print("Required format: sample_submission.csv")
    print("Columns:")
    print("1. row_id - Unique identifier")
    print("2. rule_violation - Probability (0.0 to 1.0)")
    
    print("\nExample:")
    print("row_id,rule_violation")
    print("2029,0.5")
    print("2030,0.67")
    print("2031,0.1")
    
    print("\n📋 REQUIREMENTS:")
    print("• One prediction per test sample")
    print("• Probabilities between 0 and 1")
    print("• File must be named submission.csv")

def create_updated_sample_data():
    """Create sample data matching the actual competition structure"""
    print("\n🎯 CREATING UPDATED SAMPLE DATA")
    print("=" * 50)
    
    # Sample rules (only 2 in training data)
    training_rules = [
        "Be respectful and civil",
        "No personal attacks or harassment"
    ]
    
    # Sample subreddits
    subreddits = [
        "r/technology", "r/science", "r/politics", 
        "r/AskReddit", "r/worldnews", "r/entertainment"
    ]
    
    # Sample comments for each rule
    rule_examples = {
        "Be respectful and civil": {
            "positive": [
                "You're an idiot and your opinion is worthless.",
                "This is the dumbest thing I've ever read.",
                "Go kill yourself, nobody cares about your stupid post."
            ],
            "negative": [
                "I disagree with your point, but I understand your perspective.",
                "Thanks for sharing this information!",
                "Interesting take, I'll have to think about this more."
            ]
        },
        "No personal attacks or harassment": {
            "positive": [
                "You're a complete moron who doesn't know anything.",
                "This is why you have no friends.",
                "You're clearly mentally deficient."
            ],
            "negative": [
                "I think you've made some good points here.",
                "Can you provide more details about this?",
                "This is exactly what I was looking for."
            ]
        }
    }
    
    # Create training data
    train_data = []
    for rule in training_rules:
        # Add positive examples
        for i, comment in enumerate(rule_examples[rule]["positive"]):
            train_data.append({
                'body': comment,
                'rule': rule,
                'subreddit': np.random.choice(subreddits),
                'positive_example_1': rule_examples[rule]["positive"][0],
                'positive_example_2': rule_examples[rule]["positive"][1],
                'negative_example_1': rule_examples[rule]["negative"][0],
                'negative_example_2': rule_examples[rule]["negative"][1],
                'rule_violation': 1
            })
        
        # Add negative examples
        for i, comment in enumerate(rule_examples[rule]["negative"]):
            train_data.append({
                'body': comment,
                'rule': rule,
                'subreddit': np.random.choice(subreddits),
                'positive_example_1': rule_examples[rule]["positive"][0],
                'positive_example_2': rule_examples[rule]["positive"][1],
                'negative_example_1': rule_examples[rule]["negative"][0],
                'negative_example_2': rule_examples[rule]["negative"][1],
                'rule_violation': 0
            })
    
    # Shuffle and create DataFrame
    np.random.shuffle(train_data)
    train_df = pd.DataFrame(train_data)
    
    # Create test data (including unseen rules)
    test_rules = training_rules + ["No spam or self-promotion", "Stay on topic"]
    test_data = []
    
    for i in range(200):
        rule = np.random.choice(test_rules)
        comment = f"Test comment {i} for rule: {rule}"
        test_data.append({
            'row_id': 2000 + i,
            'body': comment,
            'rule': rule,
            'subreddit': np.random.choice(subreddits)
        })
    
    test_df = pd.DataFrame(test_data)
    
    # Save files
    train_df.to_csv('train.csv', index=False)
    test_df.to_csv('test.csv', index=False)
    
    # Create sample submission
    submission_df = pd.DataFrame({
        'row_id': test_df['row_id'],
        'rule_violation': np.random.uniform(0, 1, len(test_df))
    })
    submission_df.to_csv('sample_submission.csv', index=False)
    
    print("✓ Created updated sample files:")
    print(f"  - train.csv: {len(train_df)} samples")
    print(f"  - test.csv: {len(test_df)} samples")
    print(f"  - sample_submission.csv: {len(submission_df)} predictions")
    
    print(f"\n📊 Training data summary:")
    print(f"  - Rules: {train_df['rule'].nunique()}")
    print(f"  - Subreddits: {train_df['subreddit'].nunique()}")
    print(f"  - Violations: {train_df['rule_violation'].sum()} ({train_df['rule_violation'].mean():.1%})")
    
    return train_df, test_df, submission_df

def main():
    """Main analysis function"""
    print("🔍 JIGSAW RULES CLASSIFICATION - DATA ANALYSIS")
    print("=" * 60)
    
    # Analyze data structures
    train_cols = analyze_train_data_structure()
    test_cols = analyze_test_data_structure()
    analyze_submission_format()
    
    # Create updated sample data
    train_df, test_df, submission_df = create_updated_sample_data()
    
    print("\n" + "=" * 60)
    print("✅ UPDATED APPROACH REQUIRED")
    print("=" * 60)
    print("Based on the actual competition structure:")
    print("\n1. MULTI-RULE CLASSIFICATION")
    print("   • Train on 2 rules, test on more rules")
    print("   • Need to generalize to unseen rules")
    print("   • Use rule examples for few-shot learning")
    
    print("\n2. FEATURE ENGINEERING")
    print("   • Comment text (body)")
    print("   • Rule information")
    print("   • Subreddit context")
    print("   • Positive/negative examples")
    
    print("\n3. MODEL STRATEGY")
    print("   • Rule-aware models")
    print("   • Few-shot learning approaches")
    print("   • Cross-rule generalization")
    print("   • Ensemble methods")
    
    print("\n4. NEXT STEPS")
    print("   • Update notebook for multi-rule classification")
    print("   • Implement rule-aware feature engineering")
    print("   • Test generalization to unseen rules")
    print("   • Optimize for cross-rule performance")

if __name__ == "__main__":
    main() 