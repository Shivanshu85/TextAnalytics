"""
preprocess.py - Text Preprocessing Module

This module handles all text cleaning and preprocessing tasks:
- Converting text to lowercase
- Removing punctuation
- Tokenization (splitting text into words)
- Removing stopwords (common words like 'the', 'is', 'at')
- Lemmatization (converting words to their base form)

Author: NLP App
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (only needed once)
# These downloads happen silently if data already exists
def download_nltk_data():
    """
    Download required NLTK datasets.
    This function ensures all necessary data is available.
    """
    required_packages = [
        'punkt',           # For tokenization
        'stopwords',       # For stopword removal
        'wordnet',         # For lemmatization
        'averaged_perceptron_tagger',  # For POS tagging
        'punkt_tab'        # Updated tokenizer data
    ]
    
    for package in required_packages:
        try:
            nltk.download(package, quiet=True)
        except Exception as e:
            print(f"Warning: Could not download {package}: {e}")

# Run downloads when module is imported
download_nltk_data()


class TextPreprocessor:
    """
    A class to handle text preprocessing tasks.
    
    This class provides methods to clean and prepare text for NLP analysis.
    It's designed to be simple and easy to understand for beginners.
    """
    
    def __init__(self):
        """
        Initialize the preprocessor with required tools.
        """
        # Initialize the lemmatizer (converts words to base form)
        # Example: "running" -> "run", "better" -> "good"
        self.lemmatizer = WordNetLemmatizer()
        
        # Load English stopwords (common words to remove)
        # Examples: 'the', 'is', 'at', 'which', 'on'
        self.stop_words = set(stopwords.words('english'))
    
    def to_lowercase(self, text):
        """
        Convert all text to lowercase.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Lowercase text
            
        Example:
            "Hello World" -> "hello world"
        """
        return text.lower()
    
    def remove_punctuation(self, text):
        """
        Remove all punctuation marks from text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text without punctuation
            
        Example:
            "Hello, World!" -> "Hello World"
        """
        # string.punctuation contains: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
        # We create a translation table that maps each punctuation to None
        translator = str.maketrans('', '', string.punctuation)
        return text.translate(translator)
    
    def remove_numbers(self, text):
        """
        Remove all numbers from text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text without numbers
            
        Example:
            "I have 3 apples" -> "I have  apples"
        """
        return re.sub(r'\d+', '', text)
    
    def remove_extra_whitespace(self, text):
        """
        Remove extra whitespace and trim the text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text with single spaces only
            
        Example:
            "Hello    World" -> "Hello World"
        """
        return ' '.join(text.split())
    
    def tokenize(self, text):
        """
        Split text into individual words (tokens).
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of words
            
        Example:
            "Hello World" -> ["Hello", "World"]
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Remove common stopwords from a list of tokens.
        
        Args:
            tokens (list): List of words
            
        Returns:
            list: List of words without stopwords
            
        Example:
            ["the", "cat", "is", "sleeping"] -> ["cat", "sleeping"]
        """
        return [word for word in tokens if word.lower() not in self.stop_words]
    
    def lemmatize(self, tokens):
        """
        Convert words to their base/dictionary form.
        
        Args:
            tokens (list): List of words
            
        Returns:
            list: List of lemmatized words
            
        Example:
            ["running", "cats", "better"] -> ["running", "cat", "better"]
        """
        return [self.lemmatizer.lemmatize(word) for word in tokens]
    
    def preprocess(self, text, return_tokens=False):
        """
        Apply all preprocessing steps to the text.
        
        This is the main method that combines all preprocessing steps:
        1. Convert to lowercase
        2. Remove punctuation
        3. Remove numbers
        4. Remove extra whitespace
        5. Tokenize
        6. Remove stopwords
        7. Lemmatize
        
        Args:
            text (str): Input text to preprocess
            return_tokens (bool): If True, return list of tokens; 
                                  if False, return cleaned string
            
        Returns:
            str or list: Preprocessed text or list of tokens
            
        Example:
            Input: "The cats are running quickly! They have 3 lives."
            Output: "cat running quickly life"
        """
        # Step 1: Lowercase
        text = self.to_lowercase(text)
        
        # Step 2: Remove punctuation
        text = self.remove_punctuation(text)
        
        # Step 3: Remove numbers
        text = self.remove_numbers(text)
        
        # Step 4: Remove extra whitespace
        text = self.remove_extra_whitespace(text)
        
        # Step 5: Tokenize
        tokens = self.tokenize(text)
        
        # Step 6: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Step 7: Lemmatize
        tokens = self.lemmatize(tokens)
        
        # Return based on preference
        if return_tokens:
            return tokens
        else:
            return ' '.join(tokens)


# Simple test when running this file directly
if __name__ == "__main__":
    # Create preprocessor instance
    preprocessor = TextPreprocessor()
    
    # Test text
    sample_text = "The quick brown foxes are jumping over the lazy dogs! They have 5 lives."
    
    print("Original text:")
    print(sample_text)
    print("\nPreprocessed text:")
    print(preprocessor.preprocess(sample_text))
    print("\nPreprocessed tokens:")
    print(preprocessor.preprocess(sample_text, return_tokens=True))