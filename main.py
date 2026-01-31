#!/usr/bin/env python3
"""
Spam Email Detection using Naive Bayes
A complete machine learning project for classifying emails as spam or ham
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from preprocess import EmailPreprocessor
from model import SpamClassifier
from evaluate import ModelEvaluator

def main():
    print("="*60)
    print("SPAM EMAIL DETECTION USING NAIVE BAYES")
    print("="*60)
    
    # Initialize components
    preprocessor = EmailPreprocessor()
    classifier = SpamClassifier()
    evaluator = ModelEvaluator()
    
    # Step 1: Load and preprocess data
    print("\n1. LOADING AND PREPROCESSING DATA")
    print("-" * 40)
    
    # Try to load dataset
    dataset_path = "dataset/extended_spam.csv"
    if not os.path.exists(dataset_path):
        dataset_path = "dataset/sample_spam.csv"
        if not os.path.exists(dataset_path):
            print(f"Dataset not found. Please ensure you have a CSV file with 'label' and 'message' columns")
            return
    
    # Load data
    df = preprocessor.load_data(dataset_path)
    if df is None:
        print("Failed to load dataset")
        return
    
    # Preprocess data
    df_processed = preprocessor.preprocess_data(df)
    
    # Step 2: Feature extraction
    print("\n2. FEATURE EXTRACTION")
    print("-" * 40)
    
    # Extract features using both methods
    features = preprocessor.extract_features(df_processed['processed_text'], method='both')
    
    # Step 3: Split data
    print("\n3. SPLITTING DATA")
    print("-" * 40)
    
    X_bow = features['bow']
    X_tfidf = features['tfidf']
    y = df_processed['label_numeric']
    
    # Split data for both feature sets
    X_bow_train, X_bow_test, y_train, y_test = preprocessor.split_data(X_bow, y)
    X_tfidf_train, X_tfidf_test, _, _ = preprocessor.split_data(X_tfidf, y)
    
    print(f"Training set size: {X_bow_train.shape[0]}")
    print(f"Test set size: {X_bow_test.shape[0]}")
    
    # Step 4: Train models
    print("\n4. TRAINING MODELS")
    print("-" * 40)
    
    # Train Multinomial NB with TF-IDF features
    classifier.train_multinomial_nb(X_tfidf_train, y_train)
    
    # Train Gaussian NB with TF-IDF features
    classifier.train_gaussian_nb(X_tfidf_train, y_train)
    
    # Step 5: Evaluate models
    print("\n5. MODEL EVALUATION")
    print("-" * 40)
    
    # Compare models
    results = classifier.compare_models(X_tfidf_test, y_test)
    
    # Add probabilities for ROC curve
    for model_name in results:
        results[model_name]['probabilities'] = classifier.predict_proba(model_name, X_tfidf_test)
    
    # Print detailed classification reports
    for model_name in results:
        evaluator.print_classification_report(
            y_test, 
            results[model_name]['predictions'], 
            model_name
        )
    
    # Step 6: Visualizations
    print("\n6. GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    # Plot confusion matrices
    for model_name in results:
        evaluator.plot_confusion_matrix(
            y_test, 
            results[model_name]['predictions'], 
            model_name,
            save_path=f"confusion_matrix_{model_name}.png"
        )
    
    # Plot ROC curves
    evaluator.plot_roc_curve(results, y_test, save_path="roc_curves.png")
    
    # Plot Precision-Recall curves
    evaluator.plot_precision_recall_curve(results, y_test, save_path="pr_curves.png")
    
    # Plot model comparison
    evaluator.plot_model_comparison(results, save_path="model_comparison.png")
    
    # Plot feature importance for Multinomial NB
    if 'multinomial' in classifier.trained_models:
        evaluator.plot_feature_importance(
            preprocessor.tfidf_vectorizer,
            classifier.trained_models['multinomial'],
            top_n=20,
            save_path="feature_importance.png"
        )
    
    # Create evaluation summary
    evaluator.create_evaluation_summary(results)
    
    # Step 7: Test with custom emails
    print("\n7. TESTING WITH CUSTOM EMAILS")
    print("-" * 40)
    
    # Sample test emails
    test_emails = [
        "Congratulations! You've won $1000! Click here to claim your prize now!",
        "Hi, can we schedule a meeting for tomorrow at 3 PM?",
        "FREE MONEY! No strings attached! Call now 1-800-GET-RICH",
        "Don't forget about our team lunch today at noon.",
        "URGENT: Your account will be suspended unless you verify immediately!",
        "Thanks for the great presentation yesterday. Looking forward to working together."
    ]
    
    print("Testing emails with Multinomial Naive Bayes (TF-IDF):")
    print("-" * 50)
    
    for i, email in enumerate(test_emails, 1):
        result = classifier.predict_single_email(
            preprocessor, email, 
            model_name='multinomial', 
            method='tfidf'
        )
        
        print(f"\nEmail {i}: {email[:50]}...")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Spam Probability: {result['spam_probability']:.4f}")
    
    # Step 8: Interactive prediction
    print("\n8. INTERACTIVE PREDICTION")
    print("-" * 40)
    print("Enter your own email text to classify (or 'quit' to exit):")
    
    while True:
        user_input = input("\nEnter email text: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            print("Please enter some text.")
            continue
        
        try:
            result = classifier.predict_single_email(
                preprocessor, user_input,
                model_name='multinomial',
                method='tfidf'
            )
            
            print(f"\nPrediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print(f"Spam Probability: {result['spam_probability']:.4f}")
            
        except Exception as e:
            print(f"Error making prediction: {e}")
    
    print("\n" + "="*60)
    print("SPAM DETECTION ANALYSIS COMPLETE!")
    print("="*60)
    print("Generated files:")
    print("- confusion_matrix_multinomial.png")
    print("- confusion_matrix_gaussian.png") 
    print("- roc_curves.png")
    print("- pr_curves.png")
    print("- model_comparison.png")
    print("- feature_importance.png")

if __name__ == "__main__":
    main()