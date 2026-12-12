from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies, CACHE_DIR
from .preprocess import tokenize_text, has_matching_token
import pickle
import os
from collections import defaultdict
def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    movies = load_movies()
    query_tokens = tokenize_text(query)
    results = []
    for movie in movies:
        title_tokens = tokenize_text(movie["title"])
        if has_matching_token(query_tokens, title_tokens):
            results.append(movie)
            if len(results) >= limit:
                break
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
        

def build_command():
    index = InvertedIndex()
    index.build()
    index.save()
    print(f"First document for token 'merida' = {index.index.get('merida', 'Not found')}")
    