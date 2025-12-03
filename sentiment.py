"""
sentiment.py - Sentiment Analysis Module

This module performs sentiment analysis on text using two methods:
1. TextBlob - Simple and easy to use
2. NLTK VADER - Better for social media text

Sentiment analysis determines if text is positive, negative, or neutral.

Author: NLP App
"""

from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon (sentiment dictionary)
nltk.download('vader_lexicon', quiet=True)


class SentimentAnalyzer:
    """
    A class to perform sentiment analysis on text.
    
    This class provides two methods for sentiment analysis:
    - TextBlob: Uses pattern matching and is simple to understand
    - VADER: Specifically designed for social media text
    """
    
    def __init__(self, method='textblob'):
        """
        Initialize the sentiment analyzer.
        
        Args:
            method (str): Analysis method - 'textblob' or 'vader'
        """
        self.method = method.lower()
        
        # Initialize VADER analyzer if needed
        if self.method == 'vader':
            self.vader = SentimentIntensityAnalyzer()
    
    def analyze_with_textblob(self, text):
        """
        Analyze sentiment using TextBlob.
        
        TextBlob returns:
        - Polarity: -1 (negative) to 1 (positive)
        - Subjectivity: 0 (objective) to 1 (subjective)
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Sentiment results
        """
        # Create TextBlob object
        blob = TextBlob(text)
        
        # Get polarity score (-1 to 1)
        polarity = blob.sentiment.polarity
        
        # Determine sentiment label based on polarity
        if polarity > 0.1:
            sentiment_label = "positive"
        elif polarity < -0.1:
            sentiment_label = "negative"
        else:
            sentiment_label = "neutral"
        
        return {
            "polarity": round(polarity, 3),
            "subjectivity": round(blob.sentiment.subjectivity, 3),
            "sentiment": sentiment_label,
            "method": "textblob"
        }
    
    def analyze_with_vader(self, text):
        """
        Analyze sentiment using NLTK VADER.
        
        VADER (Valence Aware Dictionary and sEntiment Reasoner) is
        specifically designed for social media text. It handles:
        - Emoticons :)
        - Slang (lol, omg)
        - Punctuation emphasis (great!!!)
        - Capitalization (AMAZING)
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Sentiment results
        """
        # Get VADER scores
        scores = self.vader.polarity_scores(text)
        
        # VADER returns:
        # - neg: negative score (0-1)
        # - neu: neutral score (0-1)
        # - pos: positive score (0-1)
        # - compound: overall score (-1 to 1)
        
        compound = scores['compound']
        
        # Determine sentiment label based on compound score
        # These thresholds are recommended by VADER authors
        if compound >= 0.05:
            sentiment_label = "positive"
        elif compound <= -0.05:
            sentiment_label = "negative"
        else:
            sentiment_label = "neutral"
        
        return {
            "polarity": round(compound, 3),
            "positive_score": round(scores['pos'], 3),
            "negative_score": round(scores['neg'], 3),
            "neutral_score": round(scores['neu'], 3),
            "sentiment": sentiment_label,
            "method": "vader"
        }
    
    def analyze(self, text):
        """
        Analyze sentiment using the configured method.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Sentiment analysis results
            
        Example:
            Input: "I love this product! It's amazing!"
            Output: {
                "polarity": 0.625,
                "sentiment": "positive",
                "method": "textblob"
            }
        """
        if not text or not text.strip():
            return {
                "polarity": 0,
                "sentiment": "neutral",
                "method": self.method,
                "error": "Empty text provided"
            }
        
        if self.method == 'vader':
            return self.analyze_with_vader(text)
        else:
            return self.analyze_with_textblob(text)
    
    def analyze_with_both(self, text):
        """
        Analyze sentiment using both methods for comparison.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Results from both methods
        """
        return {
            "textblob": self.analyze_with_textblob(text),
            "vader": self.analyze_with_vader(text)
        }


# Simple test when running this file directly
if __name__ == "__main__":
    # Create analyzer instance
    analyzer = SentimentAnalyzer()
    
    # Test sentences
    test_texts = [
        "I love this product! It's absolutely amazing!",
        "This is terrible. I hate it so much.",
        "The weather is okay today.",
        "OMG this is the BEST thing ever!!! :) :) :)"
    ]
    
    print("Sentiment Analysis Tests\n" + "="*50)
    
    for text in test_texts:
        print(f"\nText: {text}")
        
        # Analyze with TextBlob
        result_tb = analyzer.analyze_with_textblob(text)
        print(f"TextBlob: {result_tb['sentiment']} (polarity: {result_tb['polarity']})")
        
        # Analyze with VADER
        result_vader = analyzer.analyze_with_vader(text)
        print(f"VADER: {result_vader['sentiment']} (polarity: {result_vader['polarity']})")