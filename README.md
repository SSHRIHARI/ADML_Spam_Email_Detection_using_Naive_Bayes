# Spam Email Detection using Naive Bayes

A complete machine learning project that classifies emails as Spam or Ham (Not Spam) using Naive Bayes algorithms with comprehensive evaluation and visualization.

## 🚀 Features

- **Data Preprocessing**: Text cleaning, stopword removal, tokenization
- **Feature Extraction**: Bag of Words (CountVectorizer) and TF-IDF (TfidfVectorizer)
- **Multiple Models**: Multinomial and Gaussian Naive Bayes implementations
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC Curves
- **Visualizations**: Multiple plots for model comparison and feature analysis
- **Interactive Testing**: Test custom emails in real-time

## 📁 Project Structure

```
spam-email-detection/
├── main.py                 # Main execution script
├── preprocess.py           # Data preprocessing and feature extraction
├── model.py               # Naive Bayes model implementations
├── evaluate.py            # Model evaluation and visualization
├── requirements.txt       # Python dependencies
├── dataset/
│   └── sample_spam.csv    # Sample dataset
└── README.md             # Project documentation
```

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data (automatic on first run):**
   The script will automatically download required NLTK data (punkt, stopwords) on first execution.

## 📊 Dataset

The project includes a sample dataset (`dataset/sample_spam.csv`) with the following format:

| Column  | Description |
|---------|-------------|
| label   | 'spam' or 'ham' |
| message | Email text content |

### Using Your Own Dataset

Replace `dataset/sample_spam.csv` with your own CSV file containing:
- `label` column: 'spam' or 'ham' labels
- `message` column: Email text content

Popular datasets you can use:
- [SMS Spam Collection Dataset](https://www.kaggle.com/uciml/sms-spam-collection-dataset)
- [Enron Email Dataset](https://www.kaggle.com/wcukierski/enron-email-dataset)

## 🏃‍♂️ Usage

### Basic Usage

Run the complete pipeline:
```bash
python main.py
```

### What the Script Does

1. **Data Loading & Preprocessing**
   - Loads dataset from CSV
   - Cleans text (removes HTML, URLs, punctuation)
   - Removes stopwords and tokenizes
   - Converts labels to numeric format

2. **Feature Extraction**
   - Creates Bag of Words features
   - Creates TF-IDF features
   - Splits data into training/testing sets

3. **Model Training**
   - Trains Multinomial Naive Bayes
   - Trains Gaussian Naive Bayes

4. **Model Evaluation**
   - Calculates accuracy, precision, recall, F1-score
   - Generates confusion matrices
   - Creates ROC curves and Precision-Recall curves
   - Compares model performance

5. **Visualization**
   - Confusion matrix heatmaps
   - ROC curves comparison
   - Feature importance plots
   - Model performance comparison

6. **Interactive Testing**
   - Tests predefined sample emails
   - Allows custom email input for real-time classification

## 📈 Model Performance

The project implements two Naive Bayes variants:

### Multinomial Naive Bayes
- **Best for**: Text classification with discrete features
- **Features**: Works well with TF-IDF and Bag of Words
- **Typical Performance**: Higher accuracy for spam detection

### Gaussian Naive Bayes
- **Best for**: Continuous features (converted from sparse)
- **Features**: Assumes normal distribution
- **Typical Performance**: Good baseline performance

## 🎯 Evaluation Metrics

The project provides comprehensive evaluation:

- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification breakdown

## 📊 Generated Outputs

The script generates several visualization files:

- `confusion_matrix_multinomial.png` - Multinomial NB confusion matrix
- `confusion_matrix_gaussian.png` - Gaussian NB confusion matrix
- `roc_curves.png` - ROC curves comparison
- `pr_curves.png` - Precision-Recall curves
- `model_comparison.png` - Model performance comparison
- `feature_importance.png` - Top features for spam detection

## 🔧 Customization

### Adjusting Parameters

In `preprocess.py`:
```python
# Change max features
features = preprocessor.extract_features(texts, max_features=10000)

# Adjust n-gram range
CountVectorizer(ngram_range=(1, 3))  # Include trigrams
```

In `main.py`:
```python
# Change train/test split
X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.3)
```

### Adding New Models

Extend the `SpamClassifier` class in `model.py`:
```python
from sklearn.ensemble import RandomForestClassifier

def train_random_forest(self, X_train, y_train):
    self.rf_model = RandomForestClassifier()
    self.rf_model.fit(X_train, y_train)
```

## 🐛 Troubleshooting

### Common Issues

1. **NLTK Data Error**
   ```
   LookupError: Resource punkt not found
   ```
   **Solution**: The script automatically downloads NLTK data. If it fails, manually run:
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   ```

2. **Memory Error with Large Datasets**
   **Solution**: Reduce `max_features` in feature extraction:
   ```python
   features = preprocessor.extract_features(texts, max_features=1000)
   ```

3. **Encoding Issues**
   **Solution**: The script tries multiple encodings automatically. For specific encoding:
   ```python
   df = pd.read_csv('dataset.csv', encoding='utf-8')
   ```

## 📚 Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **nltk**: Natural language processing
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical data visualization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🎓 Learning Objectives

This project demonstrates:

- Text preprocessing techniques
- Feature extraction methods (Bag of Words, TF-IDF)
- Naive Bayes algorithm implementation
- Model evaluation and comparison
- Data visualization best practices
- Interactive machine learning applications

## 🔮 Future Enhancements

- Add more sophisticated preprocessing (stemming, lemmatization)
- Implement ensemble methods
- Add cross-validation
- Create web interface
- Add email header analysis
- Implement deep learning models (LSTM, BERT)

---

**Happy Spam Detecting! 🛡️📧**