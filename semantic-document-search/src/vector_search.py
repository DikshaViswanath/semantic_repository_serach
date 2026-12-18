"""
Learned embedding search using Sentence Transformers.

Install sentence-transformers separately and allow the model to download once.
Its dense vectors are stored separately from lexical Counter vectors.
"""
from pathlib import Path

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class SemanticSearch:
    def __init__(self, records, model_name=DEFAULT_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Sentence Transformers is not installed. Run: "
                "pip install sentence-transformers"
            ) from exc

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.records = {}
        self.vectors = {}
        for record in records:
            self.upsert(record)

    @staticmethod
    def text_for(record):
        return " ".join(str(record.get(field, "")) for field in
                        ("title", "category", "course_code", "description"))

    def upsert(self, record):
        record_id = record["id"]
        text = self.text_for(record)
        vector = self.model.encode(text, normalize_embeddings=True)
        self.records[record_id] = dict(record)
        self.vectors[record_id] = vector

    def delete(self, record_id):
        existed = record_id in self.records
        self.records.pop(record_id, None)
        self.vectors.pop(record_id, None)
        return existed

    def search(self, query, top_k=3):
        import numpy as np
        query_vector = self.model.encode(query, normalize_embeddings=True)
        results = []
        for record_id, vector in self.vectors.items():
            # Normalized vectors make dot product equal cosine similarity.
            score = float(np.dot(query_vector, vector))
            results.append({
                "id": record_id,
                "title": self.records[record_id]["title"],
                "score": round(score, 6),
            })
        results.sort(key=lambda item: (-item["score"], item["id"]))
        return results[:top_k]

    def index_metadata(self):
        return {
            "embedding_model": self.model_name,
            "vector_type": "dense_sentence_transformer",
            "normalized": True,
            "record_count": len(self.records),
        }
