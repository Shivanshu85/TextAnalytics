"""
keywords.py - Keyword Extraction Module

This module extracts important keywords from text using two methods:
1. TF-IDF (Term Frequency-Inverse Document Frequency)
2. Simple frequency-based extraction with POS tagging

Keywords help summarize the main topics in a text.

Author: NLP App
"""

import re
import string
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Download required NLTK data
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)


class KeywordExtractor:
    """
    A class to extract keywords from text.
    
    This class provides methods to identify the most important
    words in a piece of text, which helps summarize content.
    """
    
    def __init__(self):
        """
        Initialize the keyword extractor.
        """
        # Load stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom stopwords (common words that aren't useful as keywords)
        custom_stopwords = {
            'also', 'would', 'could', 'should', 'might', 'must',
            'said', 'say', 'says', 'like', 'just', 'really',
            'thing', 'things', 'get', 'got', 'make', 'made',
            'know', 'think', 'want', 'need', 'use', 'used'
        }
        self.stop_words.update(custom_stopwords)
    
    def clean_text(self, text):
        """
        Clean text for keyword extraction.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_with_frequency(self, text, num_keywords=10):
        """
        Extract keywords using word frequency.
        
        This is the simplest method: count how often each word
        appears and return the most common ones.
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to return
            
        Returns:
            list: List of (keyword, score) tuples
        """
        # Clean the text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(cleaned_text)
        
        # Remove stopwords and short words
        filtered_tokens = [
            word for word in tokens 
            if word not in self.stop_words and len(word) > 2
        ]
        
        # Count word frequencies
        word_counts = Counter(filtered_tokens)
        
        # Get most common words
        most_common = word_counts.most_common(num_keywords)
        
        # Normalize scores (convert counts to 0-1 range)
        if most_common:
            max_count = most_common[0][1]
            return [(word, round(count/max_count, 3)) for word, count in most_common]
        
        return []
    
    def extract_with_pos(self, text, num_keywords=10):
        """
        Extract keywords using Part-of-Speech tagging.
        
        This method focuses on nouns and adjectives, which are
        typically more meaningful as keywords.
        
        POS tags we look for:
        - NN, NNS, NNP, NNPS: Nouns
        - JJ, JJR, JJS: Adjectives
        - VB, VBD, VBG, VBN, VBP, VBZ: Verbs
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to return
            
        Returns:
            list: List of (keyword, score) tuples
        """
        # Clean the text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(cleaned_text)
        
        # Get POS tags
        tagged_tokens = pos_tag(tokens)
        
        # Define which POS tags we want (nouns and adjectives)
        important_tags = {
            'NN', 'NNS', 'NNP', 'NNPS',  # Nouns
            'JJ', 'JJR', 'JJS'            # Adjectives
        }
        
        # Filter tokens by POS tag and remove stopwords
        keywords = [
            word for word, tag in tagged_tokens
            if tag in important_tags 
            and word not in self.stop_words 
            and len(word) > 2
        ]
        
        # Count frequencies
        word_counts = Counter(keywords)
        
        # Get most common
        most_common = word_counts.most_common(num_keywords)
        
        # Normalize scores
        if most_common:
            max_count = most_common[0][1]
            return [(word, round(count/max_count, 3)) for word, count in most_common]
        
        return []
    
    def extract_noun_phrases(self, text, num_keywords=10):
        """
        Extract noun phrases (multi-word keywords).
        
        This method finds phrases like "machine learning" or 
        "natural language processing" rather than single words.
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to return
            
        Returns:
            list: List of (phrase, score) tuples
        """
        from textblob import TextBlob
        
        # Create TextBlob object
        blob = TextBlob(text.lower())
        
        # Extract noun phrases
        noun_phrases = blob.noun_phrases
        
        # Filter out very short or stopword-only phrases
        filtered_phrases = [
            phrase for phrase in noun_phrases
            if len(phrase) > 3 
            and phrase not in self.stop_words
        ]
        
        # Count frequencies
        phrase_counts = Counter(filtered_phrases)
        
        # Get most common
        most_common = phrase_counts.most_common(num_keywords)
        
        # Normalize scores
        if most_common:
            max_count = most_common[0][1]
            return [(phrase, round(count/max_count, 3)) for phrase, count in most_common]
        
        return []
    
    def extract(self, text, num_keywords=10, method='pos'):
        """
        Extract keywords using the specified method.
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to return
            method (str): Extraction method - 'frequency', 'pos', or 'phrases'
            
        Returns:
            dict: Keywords and metadata
        """
        if not text or not text.strip():
            return {
                "keywords": [],
                "method": method,
                "error": "Empty text provided"
            }
        
        # Choose extraction method
        if method == 'frequency':
            keywords = self.extract_with_frequency(text, num_keywords)
        elif method == 'phrases':
            keywords = self.extract_noun_phrases(text, num_keywords)
        else:  # default to POS method
            keywords = self.extract_with_pos(text, num_keywords)
        
        return {
            "keywords": keywords,
            "method": method,
            "count": len(keywords)
        }
    
    def extract_all_methods(self, text, num_keywords=10):
        """
        Extract keywords using all methods for comparison.
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords per method
            
        Returns:
            dict: Results from all methods
        """
        return {
            "frequency": self.extract_with_frequency(text, num_keywords),
            "pos_based": self.extract_with_pos(text, num_keywords),
            "noun_phrases": self.extract_noun_phrases(text, num_keywords)
        }


# Simple test when running this file directly
if __name__ == "__main__":
    # Create extractor instance
    extractor = KeywordExtractor()
    
    # Test text (about Python programming)
    test_text = """
    Python is a popular programming language known for its simplicity and readability.
    It is widely used in data science, machine learning, and web development.
    Python has a large community and many useful libraries like NumPy, Pandas, and TensorFlow.
    Many developers love Python because it makes coding easier and more enjoyable.
    The language supports multiple programming paradigms including procedural, 
    object-oriented, and functional programming.
    """
    
    print("Keyword Extraction Tests\n" + "="*50)
    print(f"\nTest text:\n{test_text[:200]}...")
    
    # Test each method
    print("\n--- Frequency-based keywords ---")
    result = extractor.extract(test_text, num_keywords=5, method='frequency')
    for word, score in result['keywords']:
        print(f"  {word}: {score}")
    
    print("\n--- POS-based keywords ---")
    result = extractor.extract(test_text, num_keywords=5, method='pos')
    for word, score in result['keywords']:
        print(f"  {word}: {score}")
    
    print("\n--- Noun phrases ---")
    result = extractor.extract(test_text, num_keywords=5, method='phrases')
    for phrase, score in result['keywords']:
        print(f"  {phrase}: {score}")