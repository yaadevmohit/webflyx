from .preprocess import tokenize_text
import pickle
import os
import math
from collections import defaultdict, Counter

from .search_utils import (
    DEFAULT_SEARCH_LIMIT, 
    load_movies, 
    CACHE_DIR, 
    BM25_K1, 
    BM25_B,
    Movie
)



def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    query_tokens = tokenize_text(query)
    idx = InvertedIndex()
    idx.load()
    seen, results = set(), []
    if limit <= 0:
        return results
    for token in query_tokens:
        matching_doc_ids = idx.get_documents(token)
        for doc_id in matching_doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc = idx.docmap.get(doc_id)
            results.append(doc)
            if len(results) >= limit:
                return results
    return results     


class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap: dict[int, Movie] = {}
        self.term_frequencies = defaultdict(Counter)
        self.doc_lengths = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        curr_doc = self.term_frequencies[doc_id]
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            self.index[token].add(doc_id)
            curr_doc[token] += 1

    def get_tf(self, doc_id, term) -> int:
        return self.term_frequencies.get(doc_id, {}).get(term, 0)      

    def get_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        term_doc_count = len(self.index.get(term, set()))
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
        length_norm = 1 - b + b * (self.doc_lengths.get(doc_id, 0) / self.__get_avg_doc_length())
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)
        
    def get_bm25_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        term_doc_count = len(self.index.get(term, set()))
        return math.log((doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)
    
    def __get_avg_doc_length(self) -> float:
        if len(self.doc_lengths) > 0:
            return sum(self.doc_lengths.values()) / len(self.doc_lengths)
        return 0.0

    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            doc_id = movie["id"]
            combined_text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie["id"], combined_text)
            self.docmap[doc_id] = movie

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)
    
    def load(self) -> None:
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
        with open(self.docmap_path, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_frequencies_path, "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)

def build_command():
    index = InvertedIndex()
    index.build()
    index.save()
    
def tokenize_word(word: str) -> str:
    tokens = tokenize_text(word)
    if len(tokens) != 1:
        raise ValueError("Tokenization must return a single token")
    return tokens[0]

def tf_command(doc_id: int, term: str) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, tokenize_word(term))


def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(tokenize_word(term))

def tfidf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    tokenized_word = tokenize_word(term)
    return idx.get_tf(doc_id, tokenized_word) * idx.get_idf(tokenized_word)

def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    tokenized_word = tokenize_word(term)
    return idx.get_bm25_idf(tokenized_word)

def bm25_tf_command(doc_id: int, term: str, k1: float=BM25_K1, b: float=BM25_B) -> float:
    idx = InvertedIndex()
    idx.load()
    tokenized_word = tokenize_word(term)
    return idx.get_bm25_tf(doc_id, tokenized_word, k1, b)