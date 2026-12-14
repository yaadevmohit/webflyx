from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies, CACHE_DIR
from .preprocess import tokenize_text, has_matching_token
import pickle
import os
from collections import defaultdict

# what is index?


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    query_tokens = tokenize_text(query)
    idx = InvertedIndex()
    idx.load()
    seen, results = set(), []
    for token in query_tokens:
        matching_doc_ids = idx.get_documents(token)
        for doc_id in matching_doc_ids:
            if doc_id in seen:
                continue
            doc = idx.docmap.get(doc_id)
            results.append(doc)
            if len(results) >= limit:
                return results
class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in tokens:
            self.index[token].add(doc_id)

    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))
    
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
        
    def load(self) -> None:
        try:
            if os.path.exists(self.index_path) and os.path.exists(self.docmap_path):
                with open(self.index_path, "rb") as f:
                    self.index = pickle.load(f)
                with open(self.docmap_path, "rb") as f:
                    self.docmap = pickle.load(f)
            else:
                raise FileNotFoundError("Index files not found. Please build the index first.")
        except Exception as e:
            raise e

def build_command():
    index = InvertedIndex()
    index.build()
    index.save()
    