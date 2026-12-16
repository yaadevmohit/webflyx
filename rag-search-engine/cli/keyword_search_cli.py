import argparse
import math
from lib.keyword_search import search_command, build_command, tokenize_word, tf_command, idf_command, tfidf_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    subparsers.add_parser("build", help="Build the inverted index")
    search_parser.add_argument("query", type=str, help="Search query")

    tf = subparsers.add_parser("tf", help="Calculate term frequency")
    tf.add_argument("doc_id", type=int, help="document id")
    tf.add_argument("term", type=str, help="term")
    
    idf = subparsers.add_parser("idf", help="Calculate inverse document frequency")
    idf.add_argument("term", type=str, help="term")
    
    tfidf = subparsers.add_parser("tfidf", help="Calculate term frequency-inverse document frequency")
    tfidf.add_argument("doc_id", type=int, help="document id")
    tfidf.add_argument("term", type=str, help="term")
    args = parser.parse_args()
    
    match args.command:
        case "search":
            print("Searching for:", args.query)
            results = search_command(args.query)
            for res in results:
                print(f'{res['title']}: {res['id']}')
        case "build":
            build_command()
        
        case "tf":
            doc_id = args.doc_id
            tokenized_term = tokenize_word(args.term)
            print(tf_command(doc_id, tokenized_term))

        case "idf":
            tokenized_term = tokenize_word(args.term)
            print(idf_command(tokenized_term))

        case "tfidf":
            tf_idf = tfidf_command(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()