import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class EmailPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.count_vectorizer = None
        self.tfidf_vectorizer = None
    
    def load_data(self, file_path):
        """Load dataset from CSV file"""
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    print(f"Dataset loaded successfully with {encoding} encoding")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Could not read file with any encoding")
            
            print(f"Dataset shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def remove_stopwords(self, text):
        """Remove stopwords from text"""
        tokens = word_tokenize(text)
        filtered_tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        return ' '.join(filtered_tokens)
    
    def preprocess_data(self, df, text_column='message', label_column='label'):
        """Complete preprocessing pipeline"""
        # Handle missing values
        df = df.dropna(subset=[text_column, label_column])
        
        # Clean text
        print("Cleaning text data...")
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove stopwords
        print("Removing stopwords...")
        df['processed_text'] = df['cleaned_text'].apply(self.remove_stopwords)
        
        # Convert labels to numeric (spam=1, ham=0)
        print("Converting labels...")
        label_mapping = {'spam': 1, 'ham': 0}
        df['label_numeric'] = df[label_column].map(label_mapping)
        
        # Remove rows where label mapping failed
        df = df.dropna(subset=['label_numeric'])
        df['label_numeric'] = df['label_numeric'].astype(int)
        
        print(f"Preprocessing complete. Final dataset shape: {df.shape}")
        print(f"Label distribution:\n{df['label_numeric'].value_counts()}")
        
        return df
    
    def extract_features(self, texts, method='both', max_features=5000):
        """Extract features using Bag of Words and/or TF-IDF"""
        features = {}
        
        if method in ['bow', 'both']:
            print("Extracting Bag of Words features...")
            self.count_vectorizer = CountVectorizer(
                max_features=max_features,
                stop_words='english',
                ngram_range=(1, 2)
            )
            bow_features = self.count_vectorizer.fit_transform(texts)
            features['bow'] = bow_features
        
        if method in ['tfidf', 'both']:
            print("Extracting TF-IDF features...")
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                stop_words='english',
                ngram_range=(1, 2)
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
            features['tfidf'] = tfidf_features
        
        return features
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    def transform_new_text(self, text, method='tfidf'):
        """Transform new text using fitted vectorizers"""
        cleaned_text = self.remove_stopwords(self.clean_text(text))
        
        if method == 'bow' and self.count_vectorizer:
            return self.count_vectorizer.transform([cleaned_text])
        elif method == 'tfidf' and self.tfidf_vectorizer:
            return self.tfidf_vectorizer.transform([cleaned_text])
        else:
            raise ValueError("Vectorizer not fitted or invalid method")