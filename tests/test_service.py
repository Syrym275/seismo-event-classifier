"""Check the input rules of the API and the explanation method. No networks and no downloads are used."""
import unittest
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

import explain
import service

ANSWER = {"event_id": "x", "region": "KYRGYZSTAN", "answer": "blast", "action": "labeled automatically", "reason": "",
          "p_blast": 0.99, "stations": [], "seconds": 0.1}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(service.app)                 # without "with": the networks are not loaded

    def post(self, **event):
        return self.client.post("/predict", json=event)

    def test_answer_contains_the_limits(self):
        with mock.patch.object(service.P, "run_event", return_value=dict(ANSWER)) as run:
            r = self.post(time="2023-06-22T12:24:52+05:00", lat=50, lon=78)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["limits"], [service.P.LOW, service.P.HIGH])
        self.assertEqual(run.call_args.args[1], "2023-06-22T07:24:52")          # local time becomes UTC

    def test_wrong_events_are_refused(self):
        with mock.patch.object(service.P, "run_event") as run:
            for event in ({"time": "2100-01-01T00:00:00", "lat": 42, "lon": 75}, {"time": "1980-01-01T00:00:00", "lat": 42, "lon": 75},
                          {"time": "abc", "lat": 42, "lon": 75}, {"time": "2023-01-01T00:00:00", "lat": 142, "lon": 75}):
                self.assertEqual(self.post(**event).status_code, 422)
        run.assert_not_called()

    def test_explanation_needs_a_known_event(self):
        for event_id in ("ev_unknown", "a.b", "a%20b", "x" * 200):
            self.assertEqual(self.client.get("/explain/" + event_id).status_code, 404)


class ExplainTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(0, .01, (3, explain.N)).astype(np.float32)
        self.x[:, explain.P:explain.P + 1500] *= 50

    def test_time_parts_cover_the_recording_once(self):
        for km in (1, 40, 150, 300):
            parts = list(explain.segments(km).values())
            self.assertEqual((parts[0][0], parts[-1][1]), (0, explain.N))
            self.assertTrue(all(a[1] == b[0] and a[0] < a[1] for a, b in zip(parts, parts[1:])))

    def test_only_the_hidden_part_changes(self):
        names, v = explain.hidden_versions(self.x, 100)
        np.testing.assert_array_equal(v[0], self.x)
        a, b = explain.segments(100)["s"]
        y = v[names.index(("time", "s"))]
        np.testing.assert_array_equal(y[:, :a], self.x[:, :a])
        np.testing.assert_array_equal(y[:, b:], self.x[:, b:])
        self.assertLess(np.abs(y[:, a:b]).max(), .1)                            # only background noise is left

    def test_bands_add_up_to_the_signal(self):
        total = sum(explain.band(self.x, lo, hi) for lo, hi in explain.BANDS)
        np.testing.assert_allclose(total, self.x, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
