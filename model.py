import numpy as np
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

class SpamClassifier:
    def __init__(self):
        self.multinomial_nb = MultinomialNB()
        self.gaussian_nb = GaussianNB()
        self.models = {
            'multinomial': self.multinomial_nb,
            'gaussian': self.gaussian_nb
        }
        self.trained_models = {}
    
    def train_multinomial_nb(self, X_train, y_train):
        """Train Multinomial Naive Bayes model"""
        print("Training Multinomial Naive Bayes...")
        self.multinomial_nb.fit(X_train, y_train)
        self.trained_models['multinomial'] = self.multinomial_nb
        print("Multinomial Naive Bayes training completed")
        return self.multinomial_nb
    
    def train_gaussian_nb(self, X_train, y_train):
        """Train Gaussian Naive Bayes model"""
        print("Training Gaussian Naive Bayes...")
        # Convert sparse matrix to dense for Gaussian NB
        if hasattr(X_train, 'toarray'):
            X_train_dense = X_train.toarray()
        else:
            X_train_dense = X_train
        
        self.gaussian_nb.fit(X_train_dense, y_train)
        self.trained_models['gaussian'] = self.gaussian_nb
        print("Gaussian Naive Bayes training completed")
        return self.gaussian_nb
    
    def predict(self, model_name, X_test):
        """Make predictions using specified model"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        
        # Handle sparse matrix for Gaussian NB
        if model_name == 'gaussian' and hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        return model.predict(X_test)
    
    def predict_proba(self, model_name, X_test):
        """Get prediction probabilities"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        
        # Handle sparse matrix for Gaussian NB
        if model_name == 'gaussian' and hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        return model.predict_proba(X_test)
    
    def evaluate_model(self, model_name, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(model_name, X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions),
            'recall': recall_score(y_test, predictions),
            'f1_score': f1_score(y_test, predictions)
        }
        
        return metrics, predictions
    
    def compare_models(self, X_test, y_test):
        """Compare performance of all trained models"""
        results = {}
        
        for model_name in self.trained_models:
            print(f"\nEvaluating {model_name.title()} Naive Bayes...")
            metrics, predictions = self.evaluate_model(model_name, X_test, y_test)
            results[model_name] = {
                'metrics': metrics,
                'predictions': predictions
            }
            
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print(f"F1 Score: {metrics['f1_score']:.4f}")
        
        return results
    
    def save_model(self, model_name, filepath):
        """Save trained model to file"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        joblib.dump(self.trained_models[model_name], filepath)
        print(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, model_name, filepath):
        """Load trained model from file"""
        model = joblib.load(filepath)
        self.trained_models[model_name] = model
        print(f"Model {model_name} loaded from {filepath}")
        return model
    
    def predict_single_email(self, preprocessor, email_text, model_name='multinomial', method='tfidf'):
        """Predict spam/ham for a single email"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        # Transform the email text
        X_transformed = preprocessor.transform_new_text(email_text, method=method)
        
        # Make prediction
        prediction = self.predict(model_name, X_transformed)[0]
        probability = self.predict_proba(model_name, X_transformed)[0]
        
        result = {
            'prediction': 'Spam' if prediction == 1 else 'Ham',
            'confidence': max(probability),
            'spam_probability': probability[1],
            'ham_probability': probability[0]
        }
        
        return result