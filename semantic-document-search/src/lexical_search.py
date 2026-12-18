"""Lightweight lexical search using token-frequency Counter vectors."""
from collections import Counter
from difflib import get_close_matches
import math
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SYNONYMS = {
    "backend": ["server", "api"],
    "server": ["backend"],
    "api": ["backend", "service"],
    "services": ["service"],
    "services": ["service"],
    "protect": ["security", "safety"],
    "secure": ["security", "safety"],
    "cyber": ["security"],
    "cloudy": ["cloud"],
    "deploying": ["deploy"],
    "visual": ["design", "ui"],
    "interface": ["ui", "ux"],
    "machine": ["ml"],
    "learning": ["training"],
    "database": ["sql", "data"],
    "collaboration": ["teamwork"],
    "scams": ["phishing"],
    "scam": ["phishing"],
    "accounts": ["password"],
}

def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())

def expand_tokens(tokens):
    """Add a small, transparent synonym expansion; not a learned language model."""
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(SYNONYMS.get(token, []))
    # Simple typo recovery against vocabulary built into this lab's synonym map
    vocabulary = set(SYNONYMS) | {"cybersecurity", "phishing", "password"}
    for token in tokens:
        if len(token) >= 5 and token not in vocabulary:
            match = get_close_matches(token, vocabulary, n=1, cutoff=0.82)
            if match:
                expanded.append(match[0])
    return expanded

def document_text(record):
    return " ".join(str(record.get(field, "")) for field in
                    ("title", "category", "course_code", "description"))

def counter_vector(text):
    return Counter(tokenize(text))

def cosine_counter(query_counter, document_counter):
    if not query_counter or not document_counter:
        return 0.0
    common = set(query_counter) & set(document_counter)
    dot = sum(query_counter[t] * document_counter[t] for t in common)
    q_norm = math.sqrt(sum(v * v for v in query_counter.values()))
    d_norm = math.sqrt(sum(v * v for v in document_counter.values()))
    if q_norm == 0 or d_norm == 0:
        return 0.0
    return dot / (q_norm * d_norm)

class LexicalSearch:
    def __init__(self, records):
        self.records = {}
        self.index = {}
        for record in records:
            self.upsert(record)

    def upsert(self, record):
        record_id = record["id"]
        self.records[record_id] = dict(record)
        # Index title, category, course code and description as searchable text.
        self.index[record_id] = counter_vector(document_text(record))

    def delete(self, record_id):
        existed = record_id in self.records
        self.records.pop(record_id, None)
        self.index.pop(record_id, None)
        return existed

    def search(self, query, top_k=3):
        query_tokens = expand_tokens(tokenize(query))
        query_vector = Counter(query_tokens)
        results = []
        for record_id, vector in self.index.items():
            score = cosine_counter(query_vector, vector)
            results.append({
                "id": record_id,
                "title": self.records[record_id]["title"],
                "score": round(score, 6),
            })
        results.sort(key=lambda item: (-item["score"], item["id"]))
        return results[:top_k]
