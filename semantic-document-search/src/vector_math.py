"""Tiny, dependency-free vector examples for the lab."""
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def cosine_similarity(a, b):
    norm_a = math.sqrt(dot(a, a))
    norm_b = math.sqrt(dot(b, b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot(a, b) / (norm_a * norm_b)

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

if __name__ == "__main__":
    query = (1, 0)
    for name, vector in [("A", (1, 1)), ("B", (0, 1))]:
        print(name, "cosine =", round(cosine_similarity(query, vector), 6),
              "euclidean =", round(euclidean_distance(query, vector), 6))
