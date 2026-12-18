import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_FILE_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = (
    _FILE_ROOT
    if (_FILE_ROOT / "app" / "projects").exists()
    else Path("/app")
)
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import health


class TestFastApiHealth(unittest.TestCase):
    def test_health_returns_200_when_redis_and_worker_up(self):
        with (
            patch("app.main.redis.ping", return_value=True),
            patch("app.main.execution_queue", new=[1]),
            patch("app.main.Worker.all", return_value=["w1"]),
        ):
            res = health()
        self.assertEqual(res.status_code, 200)
        body = json.loads(res.body.decode("utf-8"))
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["redis"], "connected")
        self.assertEqual(body["workerCount"], 1)
        self.assertEqual(body["queueDepth"], 1)

    def test_health_returns_503_when_no_workers_available(self):
        with (
            patch("app.main.redis.ping", return_value=True),
            patch("app.main.execution_queue", new=[1, 2]),
            patch("app.main.Worker.all", return_value=[]),
        ):
            res = health()
        self.assertEqual(res.status_code, 503)
        body = json.loads(res.body.decode("utf-8"))
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["workerCount"], 0)
        self.assertEqual(body["queueDepth"], 2)

    def test_health_returns_503_when_redis_unreachable(self):
        with patch("app.main.redis.ping", side_effect=ConnectionError("down")):
            res = health()
        self.assertEqual(res.status_code, 503)
        body = json.loads(res.body.decode("utf-8"))
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["redis"], "error")


if __name__ == "__main__":
    unittest.main(verbosity=2)
