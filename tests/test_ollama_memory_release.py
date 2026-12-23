import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


from tests.paths import COMFY_ROOT, ONEKO_ROOT
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from Oneko_ComfyUI_Nodes.nodes import ollama_prompt_refiner as refiner
from Oneko_ComfyUI_Nodes.nodes import ollama_vision_captioner as captioner


class FakeResponse:
    def __init__(self, data):
        self.data = json.dumps(data).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.data


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class OllamaMemoryReleaseTests(unittest.TestCase):
    def test_nodes_default_to_4096_context_and_unload_enabled(self):
        prompt_inputs = refiner.OnekoOllamaPromptRefiner.INPUT_TYPES()
        vision_inputs = captioner.OnekoOllamaVisionCaptioner.INPUT_TYPES()
        self.assertEqual(prompt_inputs["required"]["context_length"][1]["default"], "4096")
        self.assertEqual(vision_inputs["required"]["context_length"][1]["default"], "4096")
        self.assertTrue(prompt_inputs["optional"]["unload_after_run"][1]["default"])
        self.assertTrue(vision_inputs["optional"]["unload_after_run"][1]["default"])

    def test_unload_request_uses_keep_alive_zero(self):
        responses = [FakeResponse({"done": True, "done_reason": "unload"}), FakeResponse({"models": []})]
        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=responses) as urlopen, \
             mock.patch.object(refiner.time, "monotonic", return_value=0):
            refiner._unload_ollama_model(
                "http://127.0.0.1:11434",
                "test-model",
                30,
            )
        request = urlopen.call_args_list[0].args[0]
        self.assertEqual(
            json.loads(request.data.decode("utf-8")),
            {"model": "test-model", "keep_alive": 0, "stream": False},
        )
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(urlopen.call_args_list[0].kwargs["timeout"], 10)
        status_request = urlopen.call_args_list[1].args[0]
        self.assertEqual(status_request.get_method(), "GET")
        self.assertEqual(status_request.full_url, "http://127.0.0.1:11434/api/ps")

    def test_unload_waits_until_requested_model_disappears(self):
        for requested, resident in (
            ("test-model", {"name": "test-model:latest"}),
            ("test-model:latest", {"name": "test-model"}),
            ("test-model", {"name": "registry.ollama.ai/library/test-model:latest"}),
            ("registry.ollama.ai/library/test-model:latest", {"name": "test-model:latest"}),
            ("TEST-MODEL", {"model": "library/test-model:latest"}),
        ):
            with self.subTest(requested=requested, resident=resident):
                responses = [
                    FakeResponse({"done": True, "done_reason": "unload"}),
                    FakeResponse({"models": [resident]}),
                    FakeResponse({"models": [resident]}),
                    FakeResponse({"models": []}),
                ]
                with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=responses) as urlopen, \
                     mock.patch.object(refiner.time, "monotonic", return_value=0), \
                     mock.patch.object(refiner.time, "sleep"):
                    refiner._unload_ollama_model("http://127.0.0.1:11434/api/generate", requested)
                self.assertEqual(urlopen.call_count, 4)

    def test_unload_does_not_wait_for_other_models_or_tags(self):
        shown = []

        def respond(request, timeout):
            if request.full_url.endswith("/generate"):
                return FakeResponse({"done": True, "done_reason": "unload"})
            if request.full_url.endswith("/ps"):
                return FakeResponse({"models": [
                    {"name": "unrelated:latest"}, {"name": "test-model:other"},
                    {"name": "someone/test-model:latest"}, {"name": "custom.example/library/test-model:latest"},
                ]})
            self.assertTrue(request.full_url.endswith("/show"))
            model = json.loads(request.data)["model"]
            shown.append(model)
            return FakeResponse({"modelfile": f"FROM /models/{model}\n"})

        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=respond) as urlopen, \
             mock.patch.object(refiner.time, "sleep") as sleep:
            refiner._unload_ollama_model("http://127.0.0.1:11434", "test-model")
        self.assertEqual(urlopen.call_count, 7)
        self.assertCountEqual(shown, [
            "test-model", "unrelated:latest", "test-model:other",
            "someone/test-model:latest", "custom.example/library/test-model:latest",
        ])
        sleep.assert_not_called()

    def test_unload_waits_for_alias_with_same_weights_and_caches_show_per_run(self):
        shown = []
        status_reads = []

        def respond(request, timeout):
            if request.full_url.endswith("/generate"):
                return FakeResponse({"done": True})
            if request.full_url.endswith("/ps"):
                status_reads.append(None)
                return FakeResponse({"models": [{"name": "original-name:latest"}] if len(status_reads) < 3 else []})
            self.assertTrue(request.full_url.endswith("/show"))
            self.assertEqual(request.get_method(), "POST")
            payload = json.loads(request.data)
            self.assertEqual(set(payload), {"model"})
            shown.append(payload["model"])
            return FakeResponse({"modelfile": (
                '# Model alias\nFROM "/models/sha256-shared-weights"\n'
                f'SYSTEM """\nFROM unrelated text for {payload["model"]}\n"""\n'
            )})

        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=respond), \
             mock.patch.object(refiner.time, "monotonic", return_value=0), \
             mock.patch.object(refiner.time, "sleep") as sleep:
            refiner._unload_ollama_model("http://127.0.0.1:11434", "requested-alias")
        self.assertEqual(len(status_reads), 3)
        self.assertCountEqual(shown, ["requested-alias", "original-name:latest"])
        self.assertEqual(sleep.call_count, 2)

    def test_unresolved_alias_source_does_not_confirm_unload(self):
        for invalid_source in ({}, [], {"modelfile": "PARAMETER temperature 0.7"}, {"modelfile": None}, {"modelfile": "FROM   \n"}):
            for failed_model in ("requested-alias", "original-name:latest"):
                with self.subTest(invalid_source=invalid_source, failed_model=failed_model):
                    def respond(request, timeout):
                        if request.full_url.endswith("/generate"):
                            return FakeResponse({"done": True})
                        if request.full_url.endswith("/ps"):
                            return FakeResponse({"models": [{"name": "original-name:latest"}]})
                        model = json.loads(request.data)["model"]
                        return FakeResponse(invalid_source if model == failed_model else {"modelfile": "FROM /models/weights"})

                    with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=respond):
                        with self.assertRaises(RuntimeError):
                            refiner._unload_ollama_model("http://127.0.0.1:11434", "requested-alias")

    def test_alias_source_http_failure_does_not_confirm_unload(self):
        responses = [
            FakeResponse({"done": True}),
            FakeResponse({"models": [{"name": "original-name:latest"}]}),
            refiner.urllib.error.HTTPError(
                "http://127.0.0.1:11434/api/show", 503, "Unavailable", {}, io.BytesIO(b"busy")
            ),
        ]
        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=responses):
            with self.assertRaises(RuntimeError):
                refiner._unload_ollama_model("http://127.0.0.1:11434", "requested-alias")

    def test_alias_lookups_share_remaining_unload_deadline(self):
        clock = FakeClock()
        show_timeouts = []

        def respond(request, timeout):
            if request.full_url.endswith("/generate"):
                clock.now += 9
                return FakeResponse({"done": True})
            if request.full_url.endswith("/ps"):
                return FakeResponse({"models": [{"name": "original-name:latest"}]})
            self.assertTrue(request.full_url.endswith("/show"))
            show_timeouts.append(timeout)
            if len(show_timeouts) == 1:
                clock.now += 0.75
                return FakeResponse({"modelfile": "FROM /models/weights"})
            clock.now += timeout
            raise TimeoutError("source lookup timed out")

        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=respond), \
             mock.patch.object(refiner.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(refiner.time, "sleep", side_effect=clock.sleep):
            with self.assertRaises(RuntimeError):
                refiner._unload_ollama_model("http://127.0.0.1:11434", "requested-alias", 30)
        self.assertEqual(show_timeouts, [1.0, 0.25])
        self.assertEqual(clock.now, 10)

    def test_unload_deadline_includes_post_and_status_polling(self):
        for timeout, post_seconds in ((30, 0), (30, 9.5), (2, 1.5)):
            with self.subTest(timeout=timeout, post_seconds=post_seconds):
                clock = FakeClock()

                def respond(request, timeout):
                    if request.get_method() == "POST":
                        clock.now += post_seconds
                        return FakeResponse({"done": True, "done_reason": "unload"})
                    return FakeResponse({"models": [{"name": "test-model:latest"}]})

                with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=respond) as urlopen, \
                     mock.patch.object(refiner.time, "monotonic", side_effect=clock.monotonic), \
                     mock.patch.object(refiner.time, "sleep", side_effect=clock.sleep):
                    with self.assertRaises(RuntimeError):
                        refiner._unload_ollama_model("http://127.0.0.1:11434", "test-model", timeout)
                self.assertLessEqual(clock.now, min(10, timeout))
                self.assertGreater(urlopen.call_count, 1)
                if post_seconds:
                    self.assertLessEqual(urlopen.call_args_list[1].kwargs["timeout"], min(10, timeout) - post_seconds)

    def test_status_http_failure_does_not_confirm_unload(self):
        error = refiner.urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/ps", 503, "Unavailable", {}, io.BytesIO(b"busy")
        )
        responses = [FakeResponse({"done": True}), error]
        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=responses):
            with self.assertRaises(RuntimeError):
                refiner._unload_ollama_model("http://127.0.0.1:11434", "test-model")

    def test_invalid_status_response_does_not_confirm_unload(self):
        for payload in ({}, [], {"models": None}, {"models": {}}, {"models": [{}]}, {"models": [None]}):
            with self.subTest(payload=payload):
                responses = [FakeResponse({"done": True}), FakeResponse(payload)]
                with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=responses):
                    with self.assertRaises(RuntimeError):
                        refiner._unload_ollama_model("http://127.0.0.1:11434", "test-model")
        invalid_json = FakeResponse(None)
        invalid_json.data = b"not json"
        with mock.patch.object(refiner.urllib.request, "urlopen", side_effect=[FakeResponse({"done": True}), invalid_json]):
            with self.assertRaises(RuntimeError):
                refiner._unload_ollama_model("http://127.0.0.1:11434", "test-model")

    def test_enabled_release_propagates_unload_failure(self):
        with mock.patch.object(refiner, "_unload_ollama_model", side_effect=RuntimeError("still loaded")):
            with self.assertRaisesRegex(RuntimeError, "still loaded"):
                refiner._unload_after_run("http://127.0.0.1:11434", "test-model", 30, True)

    def test_prompt_refiner_unloads_once_after_complete_run(self):
        events = []
        result = ("positive", "negative", "report", "base", "foreground", "background", "{}", "{}")
        node = refiner.OnekoOllamaPromptRefiner()
        with mock.patch.object(
            node,
            "_refine",
            side_effect=lambda *args: events.append("run") or result,
        ), mock.patch.object(
            refiner,
            "_unload_after_run",
            side_effect=lambda *args: events.append("unload"),
        ) as unload:
            self.assertEqual(
                node.refine(
                    "idea",
                    "http://127.0.0.1:11434",
                    "test-model",
                    "krea2",
                    0,
                    0.4,
                    0.9,
                    430,
                    30,
                    krea2_variant="RAW",
                ),
                result,
            )
        self.assertEqual(events, ["run", "unload"])
        unload.assert_called_once_with(
            "http://127.0.0.1:11434",
            "test-model",
            30,
            True,
        )

    def test_prompt_refiner_still_unloads_after_failure(self):
        node = refiner.OnekoOllamaPromptRefiner()
        with mock.patch.object(node, "_refine", side_effect=RuntimeError("failed")), mock.patch.object(
            refiner, "_unload_after_run"
        ) as unload:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                node.refine(
                    "idea",
                    "http://127.0.0.1:11434",
                    "test-model",
                    "krea2",
                    0,
                    0.4,
                    0.9,
                    430,
                    30,
                )
        unload.assert_called_once_with(
            "http://127.0.0.1:11434",
            "test-model",
            30,
            True,
        )

    def test_vision_captioner_unloads_after_complete_run(self):
        result = ("caption", "tags", "seed", "report", "hires")
        node = captioner.OnekoOllamaVisionCaptioner()
        with mock.patch.object(node, "_caption", return_value=result), mock.patch.object(
            captioner, "_unload_after_run"
        ) as unload:
            self.assertEqual(
                node.caption(
                    np.zeros((1, 8, 8, 3), dtype=np.float32),
                    "http://127.0.0.1:11434",
                    "vision-model",
                    "refiner_seed",
                    0,
                    0.25,
                    0.9,
                    30,
                ),
                result,
            )
        unload.assert_called_once_with(
            "http://127.0.0.1:11434",
            "vision-model",
            30,
            True,
        )

    def test_disabled_release_does_not_send_unload_request(self):
        with mock.patch.object(refiner, "_unload_ollama_model") as unload, \
             mock.patch.object(refiner.urllib.request, "urlopen") as urlopen:
            refiner._unload_after_run(
                "http://127.0.0.1:11434",
                "test-model",
                30,
                False,
            )
        unload.assert_not_called()
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
