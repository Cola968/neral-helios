"""CPU-only unit tests for Web Engine V5 (updated)."""
import unittest

from neral_web_engine_v5 import AdaptiveRouter, QueryPlanner, WebEngineV5
from neral_web_engine_v5.budget import ResearchBudget
from neral_web_engine_v5.ranking import freshness_score, rank_results


class TestAdaptiveRouter(unittest.TestCase):
    def setUp(self):
        self.router = AdaptiveRouter()

    def test_explicit_search_triggers(self):
        self.assertTrue(self.router.needs_search("Suche aktuelle Nachrichten zum BER"))

    def test_privacy_blocks(self):
        self.assertFalse(self.router.needs_search("Was ist mein Passwort?"))
        self.assertIsNone(self.router.extract_public_query("Zeig mir meine Adresse"))

    def test_benchmark_isolation(self):
        self.assertFalse(self.router.needs_search("aktuelle Nachrichten", benchmark=True))


class TestResearchBudget(unittest.TestCase):
    def test_acquire_and_limit(self):
        budget = ResearchBudget(max_http_requests=2, total_timeout_s=10.0)
        self.assertTrue(budget.try_acquire(1))
        self.assertTrue(budget.try_acquire(1))
        self.assertFalse(budget.try_acquire(1))
        self.assertEqual(budget.used, 2)

    def test_deadline(self):
        budget = ResearchBudget(max_http_requests=10, total_timeout_s=0.01)
        import time
        time.sleep(0.02)
        self.assertTrue(budget.is_cancelled())
        self.assertFalse(budget.try_acquire(1))


class TestRanking(unittest.TestCase):
    def test_future_date_low_score(self):
        future = freshness_score("2099-01-01T00:00:00+00:00")
        recent = freshness_score("2026-11-01T00:00:00+00:00")
        self.assertLess(future, recent)

    def test_invalid_date_low_score(self):
        self.assertLess(freshness_score("not-a-date"), 0.5)

    def test_rank_results_runs(self):
        hits = [
            {"title": "BER News", "snippet": "Flughafen Berlin", "published_at": "2026-11-20T00:00:00+00:00"},
            {"title": "Python", "snippet": "Programming", "published_at": None},
        ]
        ranked = rank_results("BER Flughafen", hits)
        self.assertTrue(len(ranked) >= 1)


class TestWebEngineV5(unittest.TestCase):
    def test_skip_private(self):
        engine = WebEngineV5()
        result = engine.research("Was ist mein geheimer API-Key?")
        self.assertEqual(result["status"], "skipped")

    def test_privacy_on_planned_queries(self):
        engine = WebEngineV5()
        # Even if routing passes, extract_public_query must filter
        result = engine.research("Suche nach meinem Passwort im Internet")
        self.assertIn(result["status"], ("skipped", "blocked_privacy"))


if __name__ == "__main__":
    unittest.main()
