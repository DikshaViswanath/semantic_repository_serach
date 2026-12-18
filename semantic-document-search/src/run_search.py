"""Run the six required example queries against the lexical index."""
from pathlib import Path
from .document_manager import DocumentManager, load_records

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [
    ("Exact", "Python data analysis"),
    ("Synonym", "server API services"),
    ("Misspelling", "cybersecurty password safety"),
    ("Out of domain", "underwater basket weaving"),
    ("Rare course code", "GT099"),
    ("Paraphrase", "How can I keep online accounts safe from scams?"),
]

def main():
    manager = DocumentManager(load_records(ROOT / "data" / "workshops.csv"))
    for label, query in QUERIES:
        print(f"\n{label}: {query}")
        for result in manager.search(query, 3):
            print(f"  {result['id']} | {result['title']} | score={result['score']:.6f}")

if __name__ == "__main__":
    main()
