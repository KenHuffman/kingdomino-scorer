import asyncio
import json
import threading
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from asgi_web_score_kingdom import app, jobs
import web_score_kingdom


class ASGIAnalysisJobTests(unittest.TestCase):
    async def _request(self, path, method="GET", body=b"", content_type=None):
        messages = []
        request_sent = False
        headers = []
        if content_type:
            headers.append((b"content-type", content_type.encode("ascii")))

        async def receive():
            nonlocal request_sent
            if request_sent:
                return {"type": "http.disconnect"}
            request_sent = True
            return {
                "type": "http.request",
                "body": body,
                "more_body": False,
            }

        async def send(message):
            messages.append(message)

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "root_path": "",
                "headers": headers,
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            },
            receive,
            send,
        )
        return messages

    def test_upload_returns_status_page_while_analysis_runs(self):
        async def verify_job_status():
            started = threading.Event()
            release = threading.Event()

            def slow_analysis(*_, progress_callback=None):
                started.set()
                if progress_callback is not None:
                    progress_callback("Detecting test squares...")
                if not release.wait(timeout=5):
                    raise TimeoutError("Test did not release the analysis worker")
                return [], object()

            image_ok, encoded_image = cv2.imencode(
                ".png", np.zeros((2, 2, 3), dtype=np.uint8)
            )
            self.assertTrue(image_ok)
            boundary = "kingdomino-test-boundary"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="grid_size"\r\n\r\n'
                "5\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="image"; filename="board.png"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode("ascii") + encoded_image.tobytes() + (
                f"\r\n--{boundary}--\r\n"
            ).encode("ascii")
            job_id = None
            try:
                with patch(
                    "asgi_web_score_kingdom._analyze_and_score", slow_analysis
                ):
                    response = await self._request(
                        "/",
                        method="POST",
                        body=body,
                        content_type=f"multipart/form-data; boundary={boundary}",
                    )
                    start = response[0]
                    self.assertEqual(start["status"], 303)
                    location = dict(start["headers"])[b"location"].decode("ascii")
                    job_id = location.removeprefix("/jobs/")

                    worker_started = await asyncio.get_running_loop().run_in_executor(
                        None, started.wait, 2
                    )
                    self.assertTrue(worker_started)

                    response = await self._request(f"/jobs/{job_id}/status")
                    for _ in range(50):
                        if (
                            json.loads(response[-1]["body"])["message"]
                            == "Detecting test squares..."
                        ):
                            break
                        await asyncio.sleep(0.01)
                        response = await self._request(
                            f"/jobs/{job_id}/status"
                        )
                    self.assertEqual(
                        json.loads(response[-1]["body"]),
                        {
                            "status": "running",
                            "message": "Detecting test squares...",
                        },
                    )

                    status_page = await self._request(f"/jobs/{job_id}")
                    self.assertIn(b"Board analysis", status_page[-1]["body"])
                    self.assertIn(
                        f"/jobs/{job_id}/status".encode("ascii"),
                        status_page[-1]["body"],
                    )
            finally:
                release.set()
                if job_id is not None:
                    for _ in range(100):
                        job = jobs.get(job_id)
                        if job is not None and job.status == "complete":
                            break
                        await asyncio.sleep(0.01)
                    jobs.pop(job_id, None)

        asyncio.run(verify_job_status())

    def test_analyze_and_score_reports_pipeline_steps(self):
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        rectified = object()
        squares = []
        score = object()
        progress_callback = Mock()

        with (
            patch.object(web_score_kingdom, "KingdomRectifier") as rectifier_type,
            patch.object(
                web_score_kingdom, "BFMatcherSquareDetector"
            ) as detector_type,
            patch.object(web_score_kingdom, "SquareScorer") as scorer_type,
        ):
            rectifier_type.return_value.rectify.return_value = rectified
            detector_type.return_value.analyze_image.return_value = squares
            scorer_type.return_value.score_board.return_value = score

            result = web_score_kingdom._analyze_and_score(
                "board.jpg",
                image,
                5,
                False,
                False,
                progress_callback=progress_callback,
            )

        self.assertEqual(result, (squares, score))
        self.assertEqual(
            progress_callback.call_args_list,
            [
                call("Locating the kingdom..."),
                call("Correcting perspective..."),
                call("Detecting squares..."),
                call("Scoring territories..."),
            ],
        )


if __name__ == "__main__":
    unittest.main()
