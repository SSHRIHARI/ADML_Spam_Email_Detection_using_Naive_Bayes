#!/usr/bin/env python3
"""
Quick test script for Spam Email Detection
"""

import warnings
warnings.filterwarnings('ignore')

from preprocess import EmailPreprocessor
from model import SpamClassifier

def quick_test():
    print("="*50)
    print("QUICK SPAM DETECTION TEST")
    print("="*50)
    
    # Initialize components
    preprocessor = EmailPreprocessor()
    classifier = SpamClassifier()
    
    # Load and preprocess data
    print("\n1. Loading data...")
    df = preprocessor.load_data("dataset/sample_spam.csv")
    df_processed = preprocessor.preprocess_data(df)
    
    # Extract features
    print("\n2. Extracting features...")
    features = preprocessor.extract_features(df_processed['processed_text'], method='tfidf')
    
    # Split data
    X_tfidf = features['tfidf']
    y = df_processed['label_numeric']
    X_train, X_test, y_train, y_test = preprocessor.split_data(X_tfidf, y)
    
    # Train model
    print("\n3. Training Multinomial Naive Bayes...")
    classifier.train_multinomial_nb(X_train, y_train)
    
    # Evaluate
    print("\n4. Evaluating model...")
    metrics, predictions = classifier.evaluate_model('multinomial', X_test, y_test)
    
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    
    # Test custom emails
    print("\n5. Testing custom emails...")
    test_emails = [
        "Congratulations! You've won $1000! Click here now!",
        "Hi, can we schedule a meeting for tomorrow?",
        "FREE MONEY! Call 1-800-GET-RICH now!",
        "Thanks for the presentation yesterday."
    ]
    
    for i, email in enumerate(test_emails, 1):
        result = classifier.predict_single_email(
            preprocessor, email, 
            model_name='multinomial', 
            method='tfidf'
        )
        
        print(f"\nEmail {i}: {email}")
        print(f"Prediction: {result['prediction']} (Confidence: {result['confidence']:.3f})")

if __name__ == "__main__":
    quick_test()