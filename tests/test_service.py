"""Check the input rules of the API. No networks and no downloads are used."""
import unittest
from unittest import mock

from fastapi.testclient import TestClient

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


if __name__ == "__main__":
    unittest.main()
