from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies, CACHE_DIR
from .preprocess import tokenize_text
import pickle
import os
import math
from collections import defaultdict, Counter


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
        self.docmap: dict[int, dict] = {}
        self.term_frequencies = defaultdict(Counter)
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        curr_doc = self.term_frequencies[doc_id]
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

    def get_bm25_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        term_doc_count = len(self.index.get(term, set()))
        return math.log((doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)
    


    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            combined_text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie["id"], combined_text)
            self.docmap[movie["id"]] = movie

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        
    def load(self) -> None:
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
        with open(self.docmap_path, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_frequencies_path, "rb") as f:
            self.term_frequencies = pickle.load(f)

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