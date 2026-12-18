"""Small in-memory document manager with stable-ID upsert and delete."""
import csv
from pathlib import Path
from .lexical_search import LexicalSearch

def load_records(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

class DocumentManager:
    def __init__(self, records):
        self.search_engine = LexicalSearch(records)

    @property
    def records(self):
        return self.search_engine.records

    def insert(self, record):
        """Insert a new ID or replace the existing record with that stable ID."""
        self.search_engine.upsert(record)

    def update(self, record_id, changes):
        if record_id not in self.records:
            return False
        updated = dict(self.records[record_id])
        updated.update(changes)
        updated["id"] = record_id
        self.search_engine.upsert(updated)
        return True

    def delete(self, record_id):
        return self.search_engine.delete(record_id)

    def search(self, query, top_k=3):
        return self.search_engine.search(query, top_k)

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    docs = load_records(project_root / "data" / "workshops.csv")
    manager = DocumentManager(docs)
    print("Initial records:", len(manager.records))
    print("Search:", manager.search("Python data analysis"))
