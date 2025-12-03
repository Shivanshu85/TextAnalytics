# 🔤 NLP Text Analyzer

A beginner-friendly Natural Language Processing (NLP) application that can:
- ✨ Clean and preprocess text
- 💭 Analyze sentiment (positive/negative/neutral)
- 🔑 Extract keywords

## 📋 Features

| Feature | Description |
|---------|-------------|
| **Text Preprocessing** | Lowercasing, punctuation removal, tokenization, stopword removal, lemmatization |
| **Sentiment Analysis** | Uses TextBlob or VADER to determine text sentiment |
| **Keyword Extraction** | Multiple methods: frequency-based, POS-based, noun phrases |
| **Two Interfaces** | Command-line (CLI) and Web API (Flask) |

## 🛠️ Installation & Setup

Follow these steps to set up the project on your computer.

### 1. Clone or Download This Project

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data

The app will automatically download required NLTK data on first run. If you want to download it manually:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('vader_lexicon'); nltk.download('averaged_perceptron_tagger'); nltk.download('punkt_tab')"
```

## 🚀 How to Run

You can run this application in different modes depending on your needs.

### Option A: CLI Mode (Interactive)

This is the easiest way to test the app. It opens a chat-like interface in your terminal.

```bash
python main.py
```

Once it starts, simply type your text and press Enter to see the analysis.

### Option B: Web API Mode

If you want to use this as a backend for a website, run it as an API server.

```bash
python main.py --api
```

The server will start at `http://localhost:5000`

### Option C: Quick Demo

Run a comprehensive analysis on a pre-written sample text to see what the app can do.

```bash
python main.py --demo
```

## 📦 Project Structure

```
NLPapp/
├── main.py              # Main application entry point
├── preprocess.py        # Text preprocessing module
├── sentiment.py         # Sentiment analysis module
├── keywords.py          # Keyword extraction module
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🔧 Modules

### preprocess.py
Handles text cleaning and preprocessing:
- Convert to lowercase
- Remove punctuation and numbers
- Tokenization
- Stopword removal
- Lemmatization

### sentiment.py
Performs sentiment analysis with two methods:
- **TextBlob**: Simple pattern-based sentiment analysis
- **VADER**: Optimized for social media text (handles emoticons, slang, emphasis)

### keywords.py
Extracts important keywords using three methods:
- **Frequency**: Most common words
- **POS-based**: Focuses on nouns and adjectives
- **Noun Phrases**: Multi-word keywords

## 📝 Examples

### CLI Example
```bash
$ python main.py
Enter your text: I love Python! It's amazing!

NLP ANALYSIS RESULTS
==================================================
📝 Original Text:
   I love Python! It's amazing!

💭 Sentiment Analysis:
   Sentiment: POSITIVE 😊
   Polarity Score: 0.625 (range: -1 to 1)
   Method: vader

🔑 Keywords (pos method):
   1. python               ██████████ (1.0)
   2. amazing              ██████████ (1.0)
```

### API Example
```bash
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I love Python programming!"}'
```

Response:
```json
{
  "original_text": "I love Python programming!",
  "sentiment": {
    "polarity": 0.625,
    "sentiment": "positive",
    "method": "vader"
  },
  "keywords": {
    "keywords": [["python", 1.0], ["programming", 1.0]],
    "method": "pos",
    "count": 2
  }
}
```

## 💡 Use Cases

- Analyze customer reviews and feedback
- Monitor social media sentiment
- Extract key topics from documents
- Understand public opinion
- Content analysis and categorization

## 🤝 Contributing

Feel free to fork this project and submit pull requests with improvements!

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙋 Support

If you encounter any issues or have questions, please open an issue on GitHub.
