from .search_utils import STOPWORDS_PATH
import string
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def load_stopwords() -> set[str]:
    with open(STOPWORDS_PATH, "r") as f:
        return {preprocess_text(word) for word in f.read().splitlines()}

STOPWORDS = load_stopwords()

def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    return [stemmer.stem(token) for token in text.split() if token and token not in STOPWORDS]

def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False
