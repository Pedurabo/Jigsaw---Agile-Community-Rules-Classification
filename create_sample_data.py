#!/usr/bin/env python3
"""
Create sample data files for testing the Jigsaw competition notebook
This allows you to test your pipeline while waiting for the actual Kaggle data.
"""

import pandas as pd
import numpy as np
import random

def create_sample_dev_data(n_samples=1000):
    """Create sample dev.csv with labeled data"""
    print("Creating sample dev.csv...")
    
    # Sample Reddit comments (mix of normal and potentially rule-breaking)
    normal_comments = [
        "This is a great post, thanks for sharing!",
        "I agree with your point about the topic.",
        "Interesting perspective, I hadn't thought of it that way.",
        "Can you provide more details about this?",
        "This reminds me of a similar situation I experienced.",
        "Thanks for the helpful information!",
        "I think this approach makes a lot of sense.",
        "What do you think about the alternatives?",
        "This is exactly what I was looking for.",
        "Great discussion, everyone has good points."
    ]
    
    rule_breaking_comments = [
        "You're an idiot and your opinion is worthless.",
        "This is the dumbest thing I've ever read.",
        "Go kill yourself, nobody cares about your stupid post.",
        "You're a complete moron who doesn't know anything.",
        "This is absolute garbage, delete your account.",
        "You're such a loser, get a life.",
        "This is the worst take I've ever seen.",
        "You're clearly mentally deficient.",
        "Nobody asked for your worthless opinion.",
        "This is why you have no friends."
    ]
    
    # Create data
    data = []
    
    # Add normal comments (mostly non-violations)
    for i in range(int(n_samples * 0.7)):
        comment = random.choice(normal_comments)
        # Add some variation
        comment = comment + " " + random.choice(["", "👍", "Interesting!", "Thanks!", "Good point!"])
        data.append({
            'row_id': i,
            'comment_text': comment,
            'rule_violation': 0
        })
    
    # Add rule-breaking comments (mostly violations)
    for i in range(int(n_samples * 0.7), n_samples):
        comment = random.choice(rule_breaking_comments)
        # Add some variation
        comment = comment + " " + random.choice(["", "😡", "Ugh!", "Terrible!", "Awful!"])
        data.append({
            'row_id': i,
            'comment_text': comment,
            'rule_violation': 1
        })
    
    # Shuffle the data
    random.shuffle(data)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to file
    df.to_csv('dev.csv', index=False)
    print(f"✓ Created dev.csv with {len(df)} samples")
    print(f"  - {df['rule_violation'].sum()} violations ({df['rule_violation'].mean():.1%})")
    print(f"  - {len(df) - df['rule_violation'].sum()} non-violations")
    
    return df

def create_sample_test_data(n_samples=500):
    """Create sample test.csv with unlabeled data"""
    print("Creating sample test.csv...")
    
    # Sample comments for test set (mix of types)
    test_comments = [
        "This is a reasonable comment that should be fine.",
        "I disagree with your opinion but respect your right to have it.",
        "You're absolutely wrong and should feel bad about yourself.",
        "Thanks for sharing this helpful information!",
        "This is the most stupid thing I've ever seen posted.",
        "Interesting perspective, I'll have to think about this more.",
        "You're a complete idiot who doesn't understand anything.",
        "Great post, very informative and well-written.",
        "This is garbage and you should be ashamed.",
        "I appreciate you taking the time to explain this.",
        "Your opinion is worthless and you should shut up.",
        "This makes a lot of sense, thanks for the explanation.",
        "You're clearly not very bright if you think this.",
        "Excellent analysis, very thorough and well-reasoned.",
        "This is the dumbest take I've ever read on this topic.",
        "I think you've made some good points here.",
        "You're a moron and your post is terrible.",
        "This is exactly what I needed to read today.",
        "Nobody cares about your stupid opinion.",
        "Thanks for the thoughtful response!"
    ]
    
    # Create data
    data = []
    
    for i in range(n_samples):
        comment = random.choice(test_comments)
        # Add some variation
        comment = comment + " " + random.choice(["", "👍", "😊", "😡", "Interesting!", "Thanks!", "Ugh!"])
        data.append({
            'row_id': i + 1000,  # Different range from dev set
            'comment_text': comment
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to file
    df.to_csv('test.csv', index=False)
    print(f"✓ Created test.csv with {len(df)} samples")
    
    return df

def main():
    """Create sample data files"""
    print("🎯 Creating Sample Data for Jigsaw Competition")
    print("=" * 50)
    print("This creates sample data files to test your notebook")
    print("while waiting for the actual Kaggle data.\n")
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Create sample files
    dev_df = create_sample_dev_data(1000)
    test_df = create_sample_test_data(500)
    
    print("\n" + "=" * 50)
    print("📋 SAMPLE DATA SUMMARY")
    print("=" * 50)
    print(f"Dev set: {len(dev_df)} samples")
    print(f"Test set: {len(test_df)} samples")
    print("\nSample dev data:")
    print(dev_df.head())
    print("\nSample test data:")
    print(test_df.head())
    
    print("\n" + "=" * 50)
    print("✅ READY TO TEST!")
    print("=" * 50)
    print("You can now run your notebook with this sample data:")
    print("1. jupyter notebook jigsaw_rules_classification_starter.ipynb")
    print("2. Execute all cells")
    print("3. Check the generated submission.csv")
    print("\nNote: This is sample data - replace with real data when available!")

if __name__ == "__main__":
    main() 