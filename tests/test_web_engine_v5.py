"""CPU-only unit tests for Web Engine V5 skeletons and logic.

These tests do not perform real network calls. Provider integration is covered
by the parallel_provider_search function which can be mocked.
"""
import unittest

from neral_web_engine_v5 import AdaptiveRouter, QueryPlanner, WebEngineV5


class TestAdaptiveRouter(unittest.TestCase):
    def setUp(self):
        self.router = AdaptiveRouter()

    def test_explicit_search_triggers(self):
        self.assertTrue(self.router.needs_search("Suche aktuelle Nachrichten zum BER"))
        self.assertTrue(self.router.needs_search("Recherchiere die aktuelle Entwicklung von Airbus"))

    def test_privacy_blocks(self):
        self.assertFalse(self.router.needs_search("Was ist mein Passwort?"))
        self.assertIsNone(self.router.extract_public_query("Zeig mir meine Adresse"))

    def test_benchmark_and_attachments_block(self):
        self.assertFalse(self.router.needs_search("aktuelle Nachrichten", benchmark=True))
        self.assertFalse(self.router.needs_search("aktuelle Nachrichten", attachments=True))

    def test_longer_questions_allowed(self):
        long_q = "Schreibe eine Analyse zur aktuellen Entwicklung von Condor und welche Langstrecken sich bis 2030 ergeben könnten."
        # Should not be blocked solely because of the word "Schreibe"
        self.assertTrue(self.router.needs_search(long_q))


class TestQueryPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = QueryPlanner()

    def test_short_question_single_query(self):
        queries = self.planner.plan("Aktuelle BER Nachrichten")
        self.assertEqual(len(queries), 1)

    def test_complex_question_multiple_queries(self):
        q = "Warum baut Condor Berlin-Abu Dhabi aus und welche weiteren Langstrecken könnten sich daraus bis 2030 ergeben?"
        queries = self.planner.plan(q)
        self.assertGreaterEqual(len(queries), 1)
        self.assertLessEqual(len(queries), 4)


class TestWebEngineV5(unittest.TestCase):
    def test_skip_on_private(self):
        engine = WebEngineV5()
        result = engine.research("Was ist mein geheimer API-Key?")
        self.assertEqual(result["status"], "skipped")

    def test_benchmark_isolation(self):
        engine = WebEngineV5()
        result = engine.research("aktuelle Nachrichten zur KI", benchmark=True)
        self.assertEqual(result["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
