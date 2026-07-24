import string
import re
import nltk

# Ensure required NLTK resources are available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
    except Exception:
        pass

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Initialize stemmer
stemmer = PorterStemmer()

# Fallback English stop words set in case NLTK download fails
FALLBACK_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
    "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
    'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
    'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a',
    'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
    'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on',
    'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now',
    'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
    "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren',
    "weren't", 'won', "won't", 'wouldn', "wouldn't"
}

def get_stopwords():
    """Retrieve English stopwords from NLTK or fallback set."""
    try:
        return set(stopwords.words('english'))
    except Exception:
        return FALLBACK_STOPWORDS

def clean_text(text: str) -> str:
    """
    Applies text preprocessing pipeline:
    1. Converts text to lower case
    2. Removes non-alphanumeric punctuation and special characters
    3. Tokenizes words
    4. Removes stop words
    5. Performs stemming using PorterStemmer
    
    Args:
        text (str): Input raw text message.
        
    Returns:
        str: Cleaned, stemmed, space-separated string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1: Lower Casing
    text = text.lower()

    # Step 2: Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    # Step 3: Tokenization (splitting by whitespace or NLTK tokenizer)
    words = text.split()

    # Step 4: Stopword Removal & Step 5: Stemming
    stop_words = get_stopwords()
    cleaned_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(cleaned_words)

if __name__ == "__main__":
    sample = "Congratulations!!! You won a $1000 Walmart gift card. Click http://win.com to claim now!"
    print("Original Text: ", sample)
    print("Cleaned Text:  ", clean_text(sample))
