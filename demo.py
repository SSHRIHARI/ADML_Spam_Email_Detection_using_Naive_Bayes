#!/usr/bin/env python3
"""
Demo script for Spam Email Detection
Shows key functionality without interactive components
"""

import warnings
warnings.filterwarnings('ignore')

from preprocess import EmailPreprocessor
from model import SpamClassifier
from evaluate import ModelEvaluator

def demo():
    print("="*60)
    print("SPAM EMAIL DETECTION DEMO")
    print("="*60)
    
    # Initialize components
    preprocessor = EmailPreprocessor()
    classifier = SpamClassifier()
    evaluator = ModelEvaluator()
    
    # Load and preprocess data
    print("\n1. Loading and preprocessing data...")
    df = preprocessor.load_data("dataset/extended_spam.csv")
    df_processed = preprocessor.preprocess_data(df)
    
    # Extract features
    print("\n2. Extracting features...")
    features = preprocessor.extract_features(df_processed['processed_text'], method='both')
    
    # Split data
    X_tfidf = features['tfidf']
    y = df_processed['label_numeric']
    X_train, X_test, y_train, y_test = preprocessor.split_data(X_tfidf, y)
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Train models
    print("\n3. Training models...")
    classifier.train_multinomial_nb(X_train, y_train)
    classifier.train_gaussian_nb(X_train, y_train)
    
    # Evaluate models
    print("\n4. Evaluating models...")
    results = classifier.compare_models(X_test, y_test)
    
    # Print classification reports
    for model_name in results:
        evaluator.print_classification_report(
            y_test, 
            results[model_name]['predictions'], 
            model_name
        )
    
    # Create summary
    evaluator.create_evaluation_summary(results)
    
    # Test sample emails
    print("\n5. Testing sample emails...")
    test_emails = [
        "Congratulations! You've won $1000! Click here to claim your prize now!",
        "Hi, can we schedule a meeting for tomorrow at 3 PM?",
        "FREE MONEY! No strings attached! Call now 1-800-GET-RICH",
        "Don't forget about our team lunch today at noon.",
        "URGENT: Your account will be suspended unless you verify immediately!",
        "Thanks for the great presentation yesterday. Looking forward to working together."
    ]
    
    print("\nTesting with Multinomial Naive Bayes:")
    print("-" * 50)
    
    for i, email in enumerate(test_emails, 1):
        result = classifier.predict_single_email(
            preprocessor, email, 
            model_name='multinomial', 
            method='tfidf'
        )
        
        print(f"\nEmail {i}: {email[:60]}...")
        print(f"Prediction: {result['prediction']} (Confidence: {result['confidence']:.3f})")
        print(f"Spam Probability: {result['spam_probability']:.3f}")
    
    print("\n" + "="*60)
    print("DEMO COMPLETE!")
    print("="*60)
    print("The spam detection system is working correctly!")
    print("You can run 'python main.py' for the full interactive version.")

if __name__ == "__main__":
    demo()