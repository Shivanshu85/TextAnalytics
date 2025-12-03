"""
main.py - Main NLP Application

This is the main entry point for the NLP application.
It provides both a Command Line Interface (CLI) and a Web API.

Usage:
    CLI Mode: python main.py
    API Mode: python main.py --api

Author: NLP App
"""

import sys
import json
import argparse

# Import our custom modules
from preprocess import TextPreprocessor
from sentiment import SentimentAnalyzer
from keywords import KeywordExtractor


class NLPApp:
    """
    Main NLP Application class that combines all functionality.
    
    This class provides a unified interface to:
    - Preprocess text
    - Analyze sentiment
    - Extract keywords
    """
    
    def __init__(self, sentiment_method='vader', keyword_method='pos'):
        """
        Initialize the NLP application.
        
        Args:
            sentiment_method (str): 'textblob' or 'vader'
            keyword_method (str): 'frequency', 'pos', or 'phrases'
        """
        print("Initializing NLP Application...")
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.sentiment_analyzer = SentimentAnalyzer(method=sentiment_method)
        self.keyword_extractor = KeywordExtractor()
        
        # Store default methods
        self.keyword_method = keyword_method
        
        print("NLP Application ready!\n")
    
    def analyze(self, text, num_keywords=5):
        """
        Perform complete text analysis.
        
        This method runs all NLP tasks:
        1. Preprocess the text
        2. Analyze sentiment
        3. Extract keywords
        
        Args:
            text (str): Input text to analyze
            num_keywords (int): Number of keywords to extract
            
        Returns:
            dict: Complete analysis results
        """
        if not text or not text.strip():
            return {
                "error": "Please provide some text to analyze",
                "original_text": text
            }
        
        # Store original text
        original_text = text
        
        # Preprocess text
        cleaned_text = self.preprocessor.preprocess(text)
        tokens = self.preprocessor.preprocess(text, return_tokens=True)
        
        # Analyze sentiment (on original text for better accuracy)
        sentiment = self.sentiment_analyzer.analyze(original_text)
        
        # Extract keywords (from original text)
        keywords_result = self.keyword_extractor.extract(
            original_text, 
            num_keywords=num_keywords,
            method=self.keyword_method
        )
        
        # Compile results
        return {
            "original_text": original_text,
            "cleaned_text": cleaned_text,
            "tokens": tokens,
            "word_count": {
                "original": len(original_text.split()),
                "after_preprocessing": len(tokens)
            },
            "sentiment": sentiment,
            "keywords": keywords_result
        }
    
    def format_results(self, results, verbose=True):
        """
        Format analysis results for display.
        
        Args:
            results (dict): Analysis results
            verbose (bool): If True, show detailed output
            
        Returns:
            str: Formatted string for display
        """
        if "error" in results:
            return f"Error: {results['error']}"
        
        output = []
        output.append("=" * 60)
        output.append("NLP ANALYSIS RESULTS")
        output.append("=" * 60)
        
        # Original text (truncated if too long)
        text = results['original_text']
        if len(text) > 100:
            text = text[:100] + "..."
        output.append(f"\n📝 Original Text:\n   {text}")
        
        # Cleaned text
        if verbose:
            cleaned = results['cleaned_text']
            if len(cleaned) > 100:
                cleaned = cleaned[:100] + "..."
            output.append(f"\n🧹 Cleaned Text:\n   {cleaned}")
        
        # Word count
        output.append(f"\n📊 Word Count:")
        output.append(f"   Original: {results['word_count']['original']} words")
        output.append(f"   After preprocessing: {results['word_count']['after_preprocessing']} words")
        
        # Sentiment
        sent = results['sentiment']
        sentiment_emoji = {
            'positive': '😊',
            'negative': '😞',
            'neutral': '😐'
        }
        emoji = sentiment_emoji.get(sent['sentiment'], '❓')
        
        output.append(f"\n💭 Sentiment Analysis:")
        output.append(f"   Sentiment: {sent['sentiment'].upper()} {emoji}")
        output.append(f"   Polarity Score: {sent['polarity']} (range: -1 to 1)")
        output.append(f"   Method: {sent['method']}")
        
        # Keywords
        output.append(f"\n🔑 Keywords ({results['keywords']['method']} method):")
        for i, (keyword, score) in enumerate(results['keywords']['keywords'], 1):
            bar = '█' * int(score * 10)
            output.append(f"   {i}. {keyword:<20} {bar} ({score})")
        
        output.append("\n" + "=" * 60)
        
        return "\n".join(output)


def run_cli():
    """
    Run the application in CLI (Command Line Interface) mode.
    
    This function provides an interactive text interface where
    users can type text and get analysis results.
    """
    print("\n" + "="*60)
    print("       Welcome to the NLP Text Analyzer!")
    print("="*60)
    print("\nThis tool will analyze your text and provide:")
    print("  • Text preprocessing and cleaning")
    print("  • Sentiment analysis (positive/negative/neutral)")
    print("  • Keyword extraction")
    print("\nType 'quit' or 'exit' to stop the program.")
    print("Type 'help' for more options.")
    print("="*60 + "\n")
    
    # Initialize the app
    app = NLPApp()
    
    while True:
        # Get user input
        print("\n" + "-"*40)
        user_input = input("📝 Enter your text (or command): ").strip()
        
        # Check for exit commands
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using NLP Text Analyzer! Goodbye! 👋\n")
            break
        
        # Check for help command
        if user_input.lower() == 'help':
            print("""
Available commands:
  quit/exit/q  - Exit the program
  help         - Show this help message
  demo         - Run analysis on sample text
  
Just type any text to analyze it!
            """)
            continue
        
        # Demo command
        if user_input.lower() == 'demo':
            user_input = """
            I absolutely love this new Python library! It makes natural language 
            processing so much easier. The documentation is excellent and the 
            community support is amazing. Highly recommended for any developer 
            interested in machine learning and text analysis.
            """
            print(f"Using demo text: {user_input[:50]}...")
        
        # Skip empty input
        if not user_input:
            print("Please enter some text to analyze.")
            continue
        
        # Analyze the text
        results = app.analyze(user_input)
        
        # Display formatted results
        print("\n" + app.format_results(results))


def run_api():
    """
    Run the application as a Web API using Flask.
    
    This provides HTTP endpoints for programmatic access.
    """
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        print("Flask is not installed. Install it with: pip install flask")
        print("Running CLI mode instead...\n")
        run_cli()
        return
    
    # Create Flask app
    api = Flask(__name__)
    
    # Initialize NLP app
    nlp_app = NLPApp()
    
    @api.route('/', methods=['GET'])
    def home():
        """Home endpoint with API documentation."""
        return jsonify({
            "name": "NLP Text Analyzer API",
            "version": "1.0",
            "endpoints": {
                "POST /analyze": "Analyze text (send JSON with 'text' field)",
                "POST /sentiment": "Get sentiment only",
                "POST /keywords": "Get keywords only",
                "POST /preprocess": "Get preprocessed text only"
            },
            "example": {
                "endpoint": "POST /analyze",
                "body": {"text": "Your text here"},
                "optional_params": {
                    "num_keywords": "Number of keywords (default: 5)",
                    "keyword_method": "frequency, pos, or phrases (default: pos)"
                }
            }
        })
    
    @api.route('/analyze', methods=['POST'])
    def analyze():
        """Full text analysis endpoint."""
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Please provide 'text' in JSON body"}), 400
        
        text = data['text']
        num_keywords = data.get('num_keywords', 5)
        
        results = nlp_app.analyze(text, num_keywords=num_keywords)
        return jsonify(results)
    
    @api.route('/sentiment', methods=['POST'])
    def sentiment():
        """Sentiment analysis only endpoint."""
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Please provide 'text' in JSON body"}), 400
        
        result = nlp_app.sentiment_analyzer.analyze(data['text'])
        return jsonify(result)
    
    @api.route('/keywords', methods=['POST'])
    def keywords():
        """Keyword extraction only endpoint."""
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Please provide 'text' in JSON body"}), 400
        
        num_keywords = data.get('num_keywords', 10)
        method = data.get('method', 'pos')
        
        result = nlp_app.keyword_extractor.extract(
            data['text'], 
            num_keywords=num_keywords,
            method=method
        )
        return jsonify(result)
    
    @api.route('/preprocess', methods=['POST'])
    def preprocess():
        """Text preprocessing only endpoint."""
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Please provide 'text' in JSON body"}), 400
        
        cleaned = nlp_app.preprocessor.preprocess(data['text'])
        tokens = nlp_app.preprocessor.preprocess(data['text'], return_tokens=True)
        
        return jsonify({
            "original": data['text'],
            "cleaned": cleaned,
            "tokens": tokens
        })
    
    # Run the API server
    print("\n" + "="*60)
    print("       NLP Text Analyzer API Server")
    print("="*60)
    print("\nAPI is starting...")
    print("Server will run at: http://localhost:5000")
    print("\nEndpoints:")
    print("  GET  /           - API documentation")
    print("  POST /analyze    - Full text analysis")
    print("  POST /sentiment  - Sentiment analysis only")
    print("  POST /keywords   - Keyword extraction only")
    print("  POST /preprocess - Text preprocessing only")
    print("\nExample curl command:")
    print('  curl -X POST http://localhost:5000/analyze \\')
    print('       -H "Content-Type: application/json" \\')
    print('       -d \'{"text": "I love Python programming!"}\'')
    print("\nPress Ctrl+C to stop the server.")
    print("="*60 + "\n")
    
    api.run(debug=True, port=5000)


def main():
    """
    Main entry point for the application.
    
    Parses command line arguments and runs the appropriate mode.
    """
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description='NLP Text Analyzer - Analyze text with NLP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py           # Run in CLI mode (interactive)
  python main.py --api     # Run as web API server
  python main.py --demo    # Run demo analysis
        """
    )
    
    parser.add_argument(
        '--api', 
        action='store_true',
        help='Run as web API server (requires Flask)'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run a demo analysis and exit'
    )
    
    parser.add_argument(
        '--text',
        type=str,
        help='Text to analyze (for single analysis)'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Run demo if requested
    if args.demo or args.text:
        app = NLPApp()
        
        if args.text:
            text = args.text
        else:
            text = """
            Python is an amazing programming language that I absolutely love!
            It has excellent libraries for machine learning, data science, and web development.
            The community is supportive and the documentation is clear.
            However, sometimes it can be slow compared to compiled languages.
            Overall, Python is perfect for beginners and experts alike.
            """
        
        results = app.analyze(text)
        print(app.format_results(results))
        return
    
    # Run API mode if requested
    if args.api:
        run_api()
    else:
        # Default: run CLI mode
        run_cli()


# Entry point
if __name__ == "__main__":
    main()