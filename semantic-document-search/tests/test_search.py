"""Tests use small, separate fixtures rather than the workshop CSV."""
import unittest
from src.lexical_search import LexicalSearch, cosine_counter
from src.document_manager import DocumentManager
from src.vector_math import cosine_similarity, euclidean_distance

FIXTURES = [
    {"id": "T-A", "title": "Bread Baking", "category": "Cooking",
     "date": "2026-09-01", "course_code": "CK101",
     "description": "Mix dough and bake sourdough bread."},
    {"id": "T-B", "title": "Garden Basics", "category": "Outdoors",
     "date": "2026-09-02", "course_code": "GD102",
     "description": "Grow vegetables and care for garden soil."},
]

class SearchTests(unittest.TestCase):
    def setUp(self):
        self.manager = DocumentManager(FIXTURES)

    def test_initial_records_and_ordered_scores(self):
        results = self.manager.search("sourdough bread", 2)
        self.assertEqual(len(self.manager.records), 2)
        self.assertEqual(results[0]["id"], "T-A")
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_upsert_replaces_stable_id(self):
        self.manager.insert({
            "id": "T-A", "title": "Bread Decorating", "category": "Cooking",
            "date": "2026-09-03", "course_code": "CK101",
            "description": "Decorate cakes with icing."
        })
        self.assertEqual(len(self.manager.records), 2)
        self.assertEqual(self.manager.records["T-A"]["title"], "Bread Decorating")
        self.assertEqual(self.manager.search("cake icing", 1)[0]["id"], "T-A")

    def test_delete_removes_record_from_results(self):
        self.assertTrue(self.manager.delete("T-A"))
        self.assertNotIn("T-A", [r["id"] for r in self.manager.search("sourdough bread", 3)])
        self.assertEqual(len(self.manager.records), 1)

    def test_zero_vector_is_safe(self):
        self.assertEqual(cosine_counter({}, {"word": 1}), 0.0)
        self.assertEqual(cosine_similarity((0, 0), (1, 0)), 0.0)

    def test_vector_math(self):
        self.assertAlmostEqual(cosine_similarity((1, 0), (1, 1)), 1 / (2 ** 0.5))
        self.assertAlmostEqual(cosine_similarity((1, 0), (0, 1)), 0.0)
        self.assertAlmostEqual(euclidean_distance((1, 0), (1, 1)), 1.0)

if __name__ == "__main__":
    unittest.main()
