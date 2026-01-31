import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.metrics import precision_recall_curve
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Ham', 'Spam'], 
                   yticklabels=['Ham', 'Spam'])
        plt.title(f'Confusion Matrix - {model_name.title()} Naive Bayes')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_roc_curve(self, models_results, y_test, save_path=None):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, results in models_results.items():
            if model_name in ['multinomial', 'gaussian']:
                # Get prediction probabilities
                y_pred_proba = results.get('probabilities')
                if y_pred_proba is not None:
                    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
                    roc_auc = auc(fpr, tpr)
                    
                    plt.plot(fpr, tpr, linewidth=2, 
                           label=f'{model_name.title()} NB (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Spam Email Detection')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, models_results, y_test, save_path=None):
        """Plot Precision-Recall curves"""
        plt.figure(figsize=(10, 8))
        
        for model_name, results in models_results.items():
            if model_name in ['multinomial', 'gaussian']:
                y_pred_proba = results.get('probabilities')
                if y_pred_proba is not None:
                    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
                    pr_auc = auc(recall, precision)
                    
                    plt.plot(recall, precision, linewidth=2,
                           label=f'{model_name.title()} NB (AUC = {pr_auc:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves - Spam Email Detection')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_classification_report(self, y_true, y_pred, model_name):
        """Print detailed classification report"""
        print(f"\n{'='*50}")
        print(f"CLASSIFICATION REPORT - {model_name.upper()} NAIVE BAYES")
        print(f"{'='*50}")
        
        report = classification_report(y_true, y_pred, 
                                     target_names=['Ham', 'Spam'],
                                     digits=4)
        print(report)
    
    def plot_feature_importance(self, vectorizer, model, top_n=20, save_path=None):
        """Plot top features for Multinomial Naive Bayes"""
        if hasattr(model, 'feature_log_prob_'):
            feature_names = vectorizer.get_feature_names_out()
            
            # Get log probabilities for spam class (class 1)
            spam_features = model.feature_log_prob_[1]
            ham_features = model.feature_log_prob_[0]
            
            # Calculate feature importance as difference
            feature_importance = spam_features - ham_features
            
            # Get top features
            top_indices = np.argsort(feature_importance)[-top_n:]
            top_features = [feature_names[i] for i in top_indices]
            top_scores = feature_importance[top_indices]
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(top_features)), top_scores)
            plt.yticks(range(len(top_features)), top_features)
            plt.xlabel('Feature Importance (Log Probability Difference)')
            plt.title(f'Top {top_n} Features for Spam Detection')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
    
    def create_evaluation_summary(self, models_results):
        """Create a summary table of model performance"""
        summary_data = []
        
        for model_name, results in models_results.items():
            if 'metrics' in results:
                metrics = results['metrics']
                summary_data.append({
                    'Model': model_name.title() + ' NB',
                    'Accuracy': f"{metrics['accuracy']:.4f}",
                    'Precision': f"{metrics['precision']:.4f}",
                    'Recall': f"{metrics['recall']:.4f}",
                    'F1-Score': f"{metrics['f1_score']:.4f}"
                })
        
        summary_df = pd.DataFrame(summary_data)
        
        print(f"\n{'='*60}")
        print("MODEL PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False))
        print(f"{'='*60}")
        
        return summary_df
    
    def plot_model_comparison(self, models_results, save_path=None):
        """Plot model comparison bar chart"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        model_names = []
        metric_values = {metric: [] for metric in metrics}
        
        for model_name, results in models_results.items():
            if 'metrics' in results:
                model_names.append(model_name.title() + ' NB')
                for metric in metrics:
                    metric_values[metric].append(results['metrics'][metric])
        
        x = np.arange(len(model_names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for i, metric in enumerate(metrics):
            ax.bar(x + i * width, metric_values[metric], width, 
                  label=metric.title().replace('_', '-'))
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(model_names)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()