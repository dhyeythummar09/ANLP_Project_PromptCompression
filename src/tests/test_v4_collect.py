"""Rate limits are waited out; real failures still stop the run."""
import unittest

from src.v4.collect import ask_patiently


class Fake:
    def __init__(self, *statuses):
        self.statuses, self.retries = list(statuses), []

    def ask(self, text, retry_failed=False):
        self.retries.append(retry_failed)
        return {"generation": {"status": self.statuses.pop(0)}}

    def stop_on(self, answer):
        if answer["generation"]["status"] != "ok":
            raise RuntimeError(answer["generation"]["status"])


class PatienceTests(unittest.TestCase):
    def test_rate_limit_is_retried_after_waiting(self):
        reader, waits = Fake("rate_limit", "network_error", "ok"), []
        ask_patiently(reader, "q", sleep=waits.append)
        self.assertEqual((reader.retries, waits), ([False, True, True], [30, 60]))

    def test_other_failures_stop_at_once(self):
        with self.assertRaises(RuntimeError):
            ask_patiently(Fake("served_model_mismatch"), "q", sleep=lambda s: self.fail("should not wait"))


if __name__ == "__main__":
    unittest.main()
