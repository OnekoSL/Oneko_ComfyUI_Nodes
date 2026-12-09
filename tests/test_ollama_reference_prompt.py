import base64
import io
import json
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from Oneko_ComfyUI_Nodes.nodes import ollama_reference_prompt as ref


def image(channel):
    pixels = np.zeros((12, 12, 3), dtype=np.float32)
    pixels[..., channel] = 1
    return pixels


def test_default_model_and_paired_image_inputs(monkeypatch):
    monkeypatch.setattr(ref, "_ollama_model_names", lambda: ["creative:e2b", ref.DEFAULT_MODEL])
    inputs = ref.OnekoOllamaReferencePrompt.INPUT_TYPES()
    schema = inputs["required"]
    assert schema["ollama_model"][1]["default"].endswith(":Q6_K_P")
    assert schema["ollama_model"][1]["options"] == [ref.DEFAULT_MODEL, "creative:e2b"]
    assert set(schema["target_profile"][1]["options"]) == set(ref.PROFILE_STYLE) == set(ref.TARGET_PROFILES)
    pair = schema["references"][1]["options"][0]
    assert pair["key"] == "2 Bilder"
    assert list(pair["inputs"]["optional"]) == ["image_1", "role_1", "image_2", "role_2"]
    optional = inputs["optional"]
    assert {key: optional[key][1]["default"] for key in ("temperature", "top_p", "top_k", "detail_level")} == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 64, "detail_level": "Ausführlich",
    }


def test_separate_images_batch_roles_and_final_prompt(monkeypatch):
    calls = []
    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append(body)
        msg = body["messages"][0]
        if "images" in msg:
            assert len(msg["images"]) == 1
            with Image.open(io.BytesIO(base64.b64decode(msg["images"][0]))) as im:
                channel = int(np.argmax(im.getpixel((4, 4))))
            assert set(body["format"]["required"]) == {"source_only", "details"}
            color = ("red", "green", "blue")[channel]
            details = ([{"seen_on": "source saucer", "attribute": color}]
                       if body["format"]["properties"]["details"]["type"] == "array" else color)
            answer = {"source_only": "unrelated object", "details": details}
        else:
            answer = {"prompt": "The finished prompt."}
        assert request.full_url == "http://127.0.0.1:11434/api/chat"
        return io.BytesIO(json.dumps({"done": True, "message": {"content": json.dumps(answer)}}).encode())
    unload = Mock()
    monkeypatch.setattr(ref.urllib.request, "urlopen", respond)
    monkeypatch.setattr(ref, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(ref, "_unload_ollama_model", unload)
    refs = {"image_10": image(1), "role_10": "Nur Lichtführung und Farbpalette übernehmen.", "role_4": "unconnected",
            "image_2": np.stack([image(0), image(2)]), "role_2": "Motiv links\nMotiv rechts"}
    sampling = {"temperature": 0.63, "top_p": 0.82, "top_k": 23}
    out = ref.OnekoOllamaReferencePrompt.execute("Papier", "selected:q6", "wan2_2_video", refs, seed=76,
                                                 detail_level="Sehr ausführlich", **sampling)
    assert out.result == ("The finished prompt.",)
    assert len(calls) == 4
    assert all(c["model"] == "selected:q6" and c["think"] is False and c["options"]["seed"] == 76 for c in calls)
    assert all({k: c["options"][k] for k in sampling} == sampling for c in calls)
    assert all("Papier" in c["messages"][0]["content"] for c in calls[:3])
    assert [c["messages"][0]["content"].rsplit("Assigned role: ", 1)[1] for c in calls[:3]] == [
        "Motiv links", "Motiv rechts", "Nur Lichtführung und Farbpalette übernehmen."]
    final = calls[-1]["messages"][0]
    assert "images" not in final and "unrelated object" not in final["content"]
    assert "source saucer" not in final["content"]
    assert ref.PROFILE_STYLE["wan2_2_video"] in final["content"]
    assert ref.DETAIL_GUIDANCE["Sehr ausführlich"]["prose"] in final["content"]
    source, _ = json.JSONDecoder().raw_decode(final["content"].split("observations:\n", 1)[1])
    assert source == {"instruction": "Papier", "references": [
        {"image": "image_2[1]", "role": "Motiv links", "details": "red"},
        {"image": "image_2[2]", "role": "Motiv rechts", "details": "blue"},
        {"image": "image_10", "role": "Nur Lichtführung und Farbpalette übernehmen.", "details": ["green"]},
    ]}
    unload.assert_called_once_with(ref.DEFAULT_OLLAMA_URL, "selected:q6")


def test_one_role_can_cover_a_batch_and_mismatched_lists_fail():
    batch = np.stack([image(0), image(1)])
    assert [role for _, role, _ in ref._reference_frames({"image_1": batch, "role_1": "Licht"})] == ["Licht", "Licht"]
    with pytest.raises(ValueError, match="role_1"):
        list(ref._reference_frames({"image_1": batch, "role_1": "a\nb\nc"}))


def test_uncertain_transcriptions_do_not_reach_synthesis(monkeypatch):
    observed = ('A round patch (likely including "NAME") on the sleeve. A second badge with fine lettering, '
                'partially readable as "MISSION". The sign clearly reads "OPEN".')
    monkeypatch.setattr(ref, "_post_chat", lambda *args: {"done": True, "message": {"content": json.dumps(
        {"details": observed, "source_only": ""})}})
    value = ref._chat_text(ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {"role": "user"}, "details", {})
    assert value == 'A round patch on the sleeve. A second badge with fine lettering. The sign clearly reads "OPEN".'


def test_color_assignments_select_only_attributes_and_mixed_roles_keep_their_subject():
    assert ref._light_color_only("Lighting and colour palette only")
    assert ref._light_color_only("Nur die Farbe der Jacke")
    assert ref._light_color_only("Farbe des Kreises links")
    assert not ref._light_color_only("Farbe der Jacke und Gesichtsausdruck")
    assert not ref._light_color_only("Person, Kleidung, Licht")


def test_uniform_color_reference_uses_actual_pixels(monkeypatch):
    chat = Mock(return_value="Red circle.")
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    ref.OnekoOllamaReferencePrompt.execute("Druck", "model", "z_image",
                                           {"image_1": image(0), "role_1": "Farbe des Kreises links"})
    assert chat.call_count == 1
    content = chat.call_args.args[2]["content"]
    assert "red (exact sRGB #FF0000)" in content and "Farbe des Kreises links" in content
    assert '"placement": "left"' in content
    patterned = image(0)
    patterned[2, 1, 2] = 1
    assert ref._solid_swatch(patterned) is None


def test_single_sentence_preserves_abbreviations_numbers_and_quoted_text():
    first = 'Dr. Jones holds a 2.5 cm badge reading “Go! Go!” against the suit.'
    assert ref._opening_sentence(first + " The model added another sentence.") == first


@pytest.mark.parametrize(("brief", "expected"), [
    ("Genau einen kurzen englischen Satz bitte.", "A red lantern."),
    ("Schreibe mehr als einen Satz.", "A red lantern. Rain falls."),
])
def test_target_heading_and_single_sentence_output(monkeypatch, brief, expected):
    monkeypatch.setattr(ref, "_chat_text", Mock(return_value="Anima: A red lantern. Rain falls."))
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    out = ref.OnekoOllamaReferencePrompt.execute(brief, "model", "anima", {})
    assert out.result == (expected,)


def test_text_only_works_with_a_text_model(monkeypatch):
    chat = Mock(return_value="graphic illustration")
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    out = ref.OnekoOllamaReferencePrompt.execute("Zeichnung", "text:local", "illustrious", {"references": "0 Bilder"})
    assert out.result == ("graphic illustration",)
    message = chat.call_args.args[2]
    assert "images" not in message and ref.PROFILE_STYLE["illustrious"] in message["content"]
    assert ref.DETAIL_GUIDANCE["Ausführlich"]["tags"] in message["content"]
    options = chat.call_args.args[4]
    assert (options["temperature"], options["top_p"], options["top_k"]) == (1.0, 0.95, 64)


@pytest.mark.parametrize(("level", "target", "form"), [
    ("Kompakt", "moss_image", "prose"), ("Sehr ausführlich", "pony_v6", "tags"),
    ("Ausführlich", "anima", "prose"), ("Kompakt", "illustrious", "tags"),
])
def test_detail_guidance_follows_target_and_preserves_user_request(monkeypatch, level, target, form):
    chat = Mock(return_value="prompt")
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    instruction = "Ein Teich im Abendlicht."
    ref.OnekoOllamaReferencePrompt.execute(instruction, "text:local", target, {}, detail_level=level)
    message = chat.call_args.args[2]["content"]
    assert ref.DETAIL_GUIDANCE[level][form] in message
    assert instruction in message


@pytest.mark.parametrize("brief", ["Schreibe genau einen kurzen englischen Satz.", "Use no more than 24 words.",
                                   "Einen kurzen Bildprompt bitte."])
def test_requested_length_replaces_the_default_word_target(monkeypatch, brief):
    chat = Mock(return_value="One short sentence.")
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    ref.OnekoOllamaReferencePrompt.execute(brief, "text:local", "moss_image", {}, detail_level="Sehr ausführlich")
    assert brief in chat.call_args.args[2]["content"]
    assert "190–260" not in chat.call_args.args[2]["content"]
    assert chat.call_args.kwargs["system"] and chat.call_args.kwargs["max_chars"] is None


def test_input_errors_do_not_start_inference(monkeypatch):
    chat = Mock()
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_ollama_model_capabilities", lambda *args: {"completion"})
    with pytest.raises(ValueError, match="instruction or connect"):
        ref.OnekoOllamaReferencePrompt.execute(" ", "model", "z_image", {})
    with pytest.raises(ValueError, match="vision model"):
        ref.OnekoOllamaReferencePrompt.execute("", "model", "z_image", {"image_2": image(0)})
    chat.assert_not_called()


def test_cleanup_after_inference_failure_keeps_original_error(monkeypatch):
    monkeypatch.setattr(ref, "_chat_text", Mock(side_effect=RuntimeError("inference failed")))
    unload = Mock(side_effect=RuntimeError("unload failed"))
    monkeypatch.setattr(ref, "_unload_ollama_model", unload)
    with pytest.raises(RuntimeError, match="inference failed"):
        ref.OnekoOllamaReferencePrompt.execute("Idee", "model", "moss_image", {})
    unload.assert_called_once()


@pytest.mark.parametrize("answer", [
    {"done": True, "done_reason": "length", "message": {"content": "{}"}},
    {"done": True, "message": {"content": "{}"}},
    {"done": True, "message": {"content": "not JSON"}},
    {"done": True, "message": {"content": '{"prompt": "  "}'}},
])
def test_truncated_or_malformed_prompt_is_rejected(monkeypatch, answer):
    monkeypatch.setattr(ref.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(answer).encode()))
    with pytest.raises(RuntimeError, match="Ollama"):
        ref._chat_text(ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {"role": "user", "content": "test"}, "prompt",
                       {"num_ctx": 4096, "num_predict": 256})


def test_truncated_visual_answer_retries_with_room_for_reasoning(monkeypatch):
    attempts = []
    def post(url, payload):
        attempts.append(payload["options"].copy())
        if len(attempts) == 1:
            return {"done": True, "done_reason": "length", "prompt_eval_count": 420, "message": {"content": ""}}
        return {"done": True, "message": {"content": '{"details":"red circle","source_only":""}'}}
    monkeypatch.setattr(ref, "_post_chat", post)
    options = {"num_ctx": 2048, "num_predict": 1024, "temperature": 0.0, "top_p": 0.77, "top_k": 0}
    value = ref._chat_text(ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {"role": "user", "content": "test"}, "details",
                           options)
    assert value == "red circle"
    assert attempts == [options, {**options, "num_predict": 1628}]
