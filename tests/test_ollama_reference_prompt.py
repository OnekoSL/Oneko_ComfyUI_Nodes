import base64
import io
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pytest
from comfy_execution.graph_utils import ExecutionBlocker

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
    assert list(pair["inputs"]["optional"]) == [
        "image_1", "role_1", "position_1", "image_2", "role_2", "position_2"]
    for group in schema["references"][1]["options"]:
        for number in range(1, int(group["key"].split()[0]) + 1):
            fields = group["inputs"]["optional"]
            socket, widget = fields[f"role_{number}"]
            assert socket == "STRING" and widget["widgetType"] == "COMBO"
            assert widget["display_name"] == f"Rolle für Bild {number}"
            assert widget["default"] == ("Hintergrund" if number == 2 else "Motiv")
            assert set(widget["options"]) == set(ref.ROLE_GUIDANCE)
            assert {"Hintergrund", "Style", "Szene", "Person", "Farbpalette", "Gesichtsausdruck"} <= set(widget["options"])
            assert len(widget["options"]) == 13
            kind, config = fields[f"position_{number}"]
            assert kind == "COMBO" and config["default"] == "Automatisch"
            assert config["options"] == ["Automatisch", "Links", "Rechts", "Oben", "Unten", "Mitte"]
    assert schema["instruction"][1]["display_name"] == "Gewünschte Szene"
    optional = inputs["optional"]
    assert optional["protect_expression"][1]["default"] is True
    assert optional["output_mode"][1]["default"] == "Prompt"
    assert optional["fill_mode"][1]["default"] == "Nur Vorgaben"
    assert tuple(ref.OnekoOllamaReferencePrompt.RETURN_NAMES) == (
        "prompt", "word_salad", "style_anchor", "left", "right", "top", "bottom")
    assert {key: optional[key][1]["default"] for key in ("temperature", "top_p", "top_k", "detail_level")} == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 64, "detail_level": "Ausführlich",
    }


def test_separate_images_batch_roles_and_final_prompt(monkeypatch):
    calls = []
    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append(body)
        msg = body["messages"][-1]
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
    assert out.result[0] == "The finished prompt."
    assert len(out.result) == 7 and all(isinstance(v, ExecutionBlocker) for v in out.result[1:])
    assert len(calls) == 4
    assert all(c["model"] == "selected:q6" and c["think"] is False and c["options"]["seed"] == 76 for c in calls)
    assert all({k: c["options"][k] for k in sampling} == sampling for c in calls)
    assert all("Papier" in c["messages"][0]["content"] for c in calls[:3])
    assert [c["messages"][0]["content"].rsplit("Assigned role: ", 1)[1] for c in calls[:3]] == [
        "Motiv links", "Motiv rechts", "Nur Lichtführung und Farbpalette übernehmen."]
    system, final = calls[-1]["messages"]
    assert system["role"] == "system" and final["role"] == "user"
    assert "images" not in final and "unrelated object" not in final["content"]
    assert "source saucer" not in final["content"]
    assert ref.PROFILE_STYLE["wan2_2_video"] in final["content"]
    assert ref.DETAIL_GUIDANCE["Sehr ausführlich"]["prose"] in final["content"]
    source, _ = json.JSONDecoder().raw_decode(final["content"].split("observations:\n", 1)[1])
    assert final["content"].endswith("Requested scene:\nPapier")
    assert source == [
        {"image": "image_2[1]", "role": "Motiv links", "details": "red"},
        {"image": "image_2[2]", "role": "Motiv rechts", "details": "blue"},
        {"image": "image_10", "role": "Nur Lichtführung und Farbpalette übernehmen.", "details": ["green"]},
    ]
    unload.assert_called_once_with(ref.DEFAULT_OLLAMA_URL, "selected:q6")


def test_one_role_can_cover_a_batch_and_mismatched_lists_fail():
    batch = np.stack([image(0), image(1)])
    defaults = {"image_1": image(1), "image_2": image(0)}
    assert [role for _, role, _, _ in ref._reference_frames(defaults)] == ["Motiv", "Hintergrund"]
    assert [role for _, role, _, _ in ref._reference_frames({"image_1": batch, "role_1": "Licht"})] == ["Licht", "Licht"]
    with pytest.raises(ValueError, match="role_1"):
        list(ref._reference_frames({"image_1": batch, "role_1": "a\nb\nc"}))


def test_people_follow_assigned_sides_and_written_scene(monkeypatch):
    chat = Mock(side_effect=[{"hair": "short gray hair"}, {"hair": "long red hair"},
                             "The woman on the left hands over a hat."])
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    refs = {"image_1": image(1), "role_1": "Person rechts", "image_2": image(0), "role_2": "Person links"}
    scene = "Die Frau links reicht der Frau rechts einen blauen Hut."
    out = ref.OnekoOllamaReferencePrompt.execute(scene, "test", "moss_image", refs)
    assert out.result[0] == "The woman on the left hands over a hat."
    observation1, observation2, synthesis = chat.call_args_list
    assert observation1.args[3] == observation2.args[3] == "portrait"
    assert scene not in observation1.args[2]["content"]
    assert observation1.args[2]["content"] == observation2.args[2]["content"]
    assert observation1.args[2]["content"].endswith("Assigned role: portrait")
    content = synthesis.args[2]["content"]
    evidence, _ = json.JSONDecoder().raw_decode(content.split("observations:\n", 1)[1])
    assert [(n["placement"], n["details"]["hair"]) for n in evidence] == [
        ("right", "short gray hair"), ("left", "long red hair")]
    assert [n["role"] for n in evidence] == ["person", "person"]
    assert "Requested scene:\n" + scene in content
    assert "conflicts, use the written scene" in content


@pytest.mark.parametrize("role", list(ref.ROLE_GUIDANCE))
def test_selected_role_limits_evidence_and_supports_image_only_prompts(monkeypatch, role):
    chat = Mock(return_value="visible detail")
    monkeypatch.setattr(ref, "_chat_text", chat)
    frame = image(1)
    frame[0, 0, 1] = 0.4
    note = ref._observe_reference("image_1", role, frame, "", ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {})
    assert note["use_only"] == ref.ROLE_GUIDANCE[role]
    assert note["role"] == ("person" if role == "Person" else role)
    if role in ref.PORTRAIT_ROLES:
        assert chat.call_args.args[3] == "portrait"
    else:
        assert note["use_only"] in chat.call_args.args[2]["content"]
    if role == "Style":
        assert chat.call_args.args[3] == "style"
    if role == "Gesichtsausdruck":
        assert chat.call_args.args[3] == "expression"
    if role == "Pose":
        assert chat.call_args.args[3] == "pose"
    if role in {"Licht", "Farbpalette", "Kameraperspektive", "Bildaufbau"}:
        assert chat.call_args.args[3] == "attributes"
    message = ref._scene_message("", [note], "z_image", "Use natural prose.")
    assert "Requested scene:" not in message["content"]
    assert "visible detail" in message["content"]
    assert ("Replace palette references with actual colors" in message["content"]) == (role == "Farbpalette")


def test_source_uniform_and_inscription_are_not_part_of_the_portrait(monkeypatch):
    observed = {"face": "oval face", "hair": "short brown hair",
                "outfit": "orange jumpsuit", "inscription": "Name on patch"}
    post = Mock(return_value={"done": True, "message": {"content": json.dumps(observed)}})
    monkeypatch.setattr(ref, "_post_chat", post)
    result = ref._chat_text(ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {"role": "user"}, "portrait", {})
    assert set(post.call_args.args[1]["format"]["required"]) == {"face", "hair", "facial_hair"}
    assert result == {"face": "oval face", "hair": "short brown hair"}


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
def test_target_heading_and_single_sentence_output(offline, brief, expected):
    offline.return_value = _response({"prompt": "Anima: A red lantern. Rain falls."})
    out = ref.OnekoOllamaReferencePrompt.execute(brief, "model", "anima", {})
    assert out.result[0] == expected


def test_text_only_works_with_a_text_model(monkeypatch):
    chat = Mock(return_value="graphic illustration")
    monkeypatch.setattr(ref, "_chat_text", chat)
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    out = ref.OnekoOllamaReferencePrompt.execute("Zeichnung", "text:local", "illustrious", {"references": "0 Bilder"})
    assert out.result[0] == "graphic illustration"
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


@pytest.mark.parametrize("failure", [
    {"message": {"content": "not JSON"}},
    {"message": {"content": "{}"}},
    {"message": {"content": '{"prompt": ""}'}},
    {"done_reason": "length", "prompt_eval_count": 420},
    RuntimeError("prediction aborted, token repeat limit reached"),
])
def test_text_retry_advances_only_its_own_seed_and_preserves_budget(offline, failure):
    options = dict(seed=0x7FFFFFFFFFFFFFFF, num_ctx=2048, num_predict=1024, temperature=0.7, top_p=0.8)
    original = options.copy()
    offline.side_effect = [failure, _response({"prompt": "A forest."})]
    answer = ref._chat_text(ref.DEFAULT_OLLAMA_URL, "test", {"role": "user", "content": "Forest"},
                            "prompt", options)
    first, retry = [call.args[1] for call in offline.call_args_list]
    assert answer == "A forest." and first["options"] == options == original
    truncated = isinstance(failure, dict) and failure.get("done_reason") == "length"
    assert retry["options"] == {**original, "seed": 0, "num_predict": 1628 if truncated else 1024}


def test_truncated_visual_answer_retries_with_room_for_reasoning(monkeypatch):
    attempts = []
    def post(url, payload, timeout_seconds):
        assert timeout_seconds == ref.TIMEOUT_SECONDS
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


def test_legacy_batch_positions_and_manual_position_override():
    refs = {"image_1": np.stack([image(0), image(1), image(2)]),
            "role_1": "Person rechts\nPerson mittig\nPerson links"}
    assert [(role, placement) for _, role, _, placement in ref._reference_frames(refs)] == [
        ("Person", "right"), ("Person", "center"), ("Person", "left")]
    refs["position_1"] = "Oben"
    assert [placement for *_, placement in ref._reference_frames(refs)] == ["top"] * 3
    refs["position_1"] = "unknown"
    with pytest.raises(ValueError, match="Position"):
        list(ref._reference_frames(refs))


def _response(values):
    return {"done": True, "message": {"content": json.dumps(values)}}


@pytest.fixture
def offline(monkeypatch):
    chat = Mock()
    monkeypatch.setattr(ref, "_post_chat", chat)
    monkeypatch.setattr(ref, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(ref, "_unload_ollama_model", Mock())
    return chat


def _notes(**changes):
    values = dict(word_salad="Two people exchange a letter at a station.", style_anchor="Watercolor",
                  left="red hair", right="short gray hair, green coat", top="", bottom="")
    return {**values, **changes}


_WINK = dict(expression="wink", intensity="clear", eyes_and_brows="one green iris",
             mouth_and_cheeks="smile showing teeth", eye_left="closed", eye_right="open",
             brows="one raised", lips="parted", teeth="visible", corners="both raised")
_SMIRK = dict(expression="smirk", intensity="subtle", eyes_and_brows="green irises",
              mouth_and_cheeks="closed lips", eye_left="open", eye_right="open",
              brows="lowered", lips="closed", teeth="hidden", corners="one raised")


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image", "z_image"])
@pytest.mark.parametrize("level", ["Kompakt", "Ausführlich"])
def test_structured_faces_survive_an_indifferent_writer_in_both_outputs(offline, profile, level):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Rechts",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Links"}
    caption = ("2girls, outdoors\n" if profile == "anima" else "") + "Two sisters sit together on a bench."
    answer = _notes(prompt=caption, word_salad="Two sisters.", left="Black glasses.", right="Star hair clip.")
    offline.side_effect = [_response(x) for x in (_WINK, _SMIRK, answer)]
    output = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Schwestern auf einer Bank.", "vision", profile, refs, output_mode="Beides", detail_level=level)
    prompt, central, style, left, right, top, bottom = output.result
    assert offline.call_count == 3 and not output.ui["reference_warnings"]
    assert all("eye_left" in c.args[1]["format"]["required"] for c in offline.call_args_list[:2])
    assert "green iris" not in offline.call_args.args[1]["messages"][-1]["content"] + prompt
    assert "on the right shows a clear wink" in prompt and "on the left shows a subtle closed-lip smirk" in prompt
    assert "one mouth corner raised" in left and "both eyes open" in left and "wink" not in left
    assert "toothy smile" in right and "one eye firmly closed" in right and "smirk" not in right
    assert "Black glasses" in left and "Star hair clip" in right
    assert (central, style, top, bottom) == (answer["word_salad"], answer["style_anchor"], "", "")
    if profile == "anima":
        assert prompt.startswith("2girls, outdoors\n")


@pytest.mark.parametrize("position,slot", [("Automatisch", 1), ("Mitte", 1), ("Oben", 5), ("Unten", 6)])
def test_one_expression_only_goes_to_its_active_note(offline, position, slot):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": position}
    notes = _notes(word_salad="A young elf.", left="", right="", top="An elf.", bottom="An elf.")
    offline.side_effect = [_response(_WINK), _response(notes)]
    output = ref.OnekoOllamaReferencePrompt.execute("Eine Elfe.", "vision", "krea2", refs, output_mode="Präprompt")
    assert isinstance(output.result[0], ExecutionBlocker)
    assert [i for i in range(1, 7) if "wink" in output.result[i]] == [slot]


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
def test_face_scene_checks_compact_prompt_even_with_complete_notes(offline, profile):
    refs = dict(image_1=image(1), role_1="Gesichtsausdruck", position_1="Rechts",
                image_2=image(0), role_2="Gesichtsausdruck", position_2="Links")
    scene = ("Zwei erwachsene Schwestern sitzen auf einer Gartenbank. "
             "Links trägt eine die runde schwarze Brille, rechts trägt die andere eine Sternspange.")
    base = "Two adult sisters sit on a garden bench."
    left = "The sister on the left wears round black-framed glasses."
    right = "The sister on the right wears a star-shaped hairpin."
    draft = _notes(prompt=base, word_salad=base, left=left, right=right)
    correct = dict(draft, prompt=f"{base} {left} {right}", left=f"{left} {right}")
    offline.side_effect = [_response(x) for x in (_WINK, _SMIRK, draft, correct)]
    out = ref.OnekoOllamaReferencePrompt.execute(
        scene, "vision", profile, refs, output_mode="Beides", detail_level="Kompakt", seed=193)
    prompt, central, style, a, b, _, _ = out.result
    assert prompt.startswith(correct["prompt"]) and prompt.count("glasses") == prompt.count("hairpin") == 1
    assert a.startswith(left) and "hairpin" not in a and "smirk" in a
    assert b.startswith(right) and "glasses" not in b and "wink" in b
    assert (central, style) == (base, "Watercolor")
    assert not out.ui["reference_warnings"] and offline.call_count == 4
    for seed, call in enumerate(offline.call_args_list[2:], start=193):
        message = call.args[1]["messages"][-1]["content"]
        assert "image_1" not in message and "green iris" not in message
        assert "star hair clip" in message and call.args[1]["options"]["seed"] == seed


def test_face_scene_restores_only_missing_worn_accessories_after_bad_retry(offline):
    refs = dict(image_1=image(1), role_1="Gesichtsausdruck", position_1="Rechts")
    base = "Two women sit together."
    offline.side_effect = [_response(_WINK), _response(dict(prompt=base)), RuntimeError("offline")]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Frauen. Links trägt sie eine rote Brille, rechts trägt sie eine Sternspange.",
        "vision", "moss_image", refs, detail_level="Kompakt")
    prompt = out.result[0]
    assert prompt.startswith(base) and "on the left wears red glasses" in prompt
    assert "on the right wears a star hair clip" in prompt and "on the right shows a clear wink" in prompt
    assert isinstance(out.result[1], ExecutionBlocker) and not out.ui["reference_warnings"]


def test_face_scene_ignores_negative_and_quoted_outfits(offline):
    refs = dict(image_1=image(1), role_1="Gesichtsausdruck", position_1="Links")
    base = 'Two sisters near a sign reading "Sternspange".'
    offline.side_effect = [_response(_WINK), _response(dict(prompt=base))]
    out = ref.OnekoOllamaReferencePrompt.execute(
        'Zwei Schwestern vor einem Schild mit "Sternspange". Links trägt sie keine Brille.',
        "vision", "krea2", refs, detail_level="Kompakt")
    assert out.result[0].startswith(base) and "glasses" not in out.result[0]
    assert "hair clip" not in out.result[0] and offline.call_count == 2


def test_face_scene_retries_swapped_owners_without_duplicating_accessories(offline):
    refs = dict(image_1=image(1), role_1="Gesichtsausdruck", position_1="Links")
    swapped = "Two elves, left wears a star hair clip, right wears glasses."
    offline.side_effect = [_response(_SMIRK), _response(dict(prompt=swapped)), _response(dict(prompt=swapped))]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Two elves. Left wears glasses, right wears a star hair clip.",
        "vision", "anima", refs, detail_level="Kompakt")
    assert offline.call_count == 3 and out.ui["reference_warnings"]
    assert out.result[0].count("glasses") == out.result[0].count("hair clip") == 1


@pytest.mark.parametrize("scene,expected", [("Zwei Frauen. Links schaut sie ernst.", False),
                                            ("Zwei Frauen. Rechts schaut sie ernst.", True),
                                            ("Beide lächeln.", False)])
def test_expression_respects_written_scene_and_protects_only_its_subject(offline, scene, expected):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Links"}
    offline.side_effect = [_response(_WINK), _response({"prompt": "Two women sit together."})]
    output = ref.OnekoOllamaReferencePrompt.execute(scene, "vision", "krea2", refs)
    assert ("wink" in output.result[0]) is expected
    assert "green iris" not in offline.call_args.args[1]["messages"][-1]["content"]


@pytest.mark.parametrize("profile,scene,answer", [
    ("moss_image", "Ein Satz über eine Elfe.", "An elf winks."),
    ("pony_v6", "Eine Elfe.", "score_9, elf, one eye closed"),
    ("illustrious", "Eine Elfe.", "elf, one eye closed"),
    ("wan2_2_video", "Eine Elfe.", "The elf winks, then looks up."),
])
def test_writer_uses_cleaned_cues_for_constrained_formats(offline, profile, scene, answer):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck"}
    offline.side_effect = [_response(_WINK), _response({"prompt": answer})]
    output = ref.OnekoOllamaReferencePrompt.execute(scene, "vision", profile, refs)
    assert output.result[0] == answer
    message = offline.call_args.args[1]["messages"][-1]["content"]
    assert "one eye firmly closed" in message and "green iris" not in message


def test_ambiguous_faces_are_left_to_the_writer(offline):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Links",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Links"}
    offline.side_effect = [_response(x) for x in (_WINK, _SMIRK, {"prompt": "An elf."})]
    output = ref.OnekoOllamaReferencePrompt.execute("Eine Elfe.", "vision", "krea2", refs)
    assert output.result[0] == "An elf."
    content = offline.call_args.args[1]["messages"][-1]["content"]
    assert "one eye firmly closed" in content and "smirk" in content and "green iris" not in content


def test_reference_expression_switch_restores_original_schema_and_writer(offline):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck"}
    offline.side_effect = [_response(_WINK), _response({"prompt": "An elf with a clear wink."})]
    output = ref.OnekoOllamaReferencePrompt.execute(
        "Eine Elfe.", "vision", "krea2", refs, protect_expression=False, detail_level="Kompakt")
    assert "eye_left" not in offline.call_args_list[0].args[1]["format"]["required"]
    assert output.result[0] == "An elf with a clear wink."


@pytest.mark.parametrize("side,other", [("Links", "Rechts"), ("Rechts", "Links")])
def test_expressions_follow_positions_independently_of_identity(offline, side, other):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": side,
            "image_2": image(0), "role_2": "Person", "position_2": side,
            "image_3": image(2), "role_3": "Gesichtsausdruck", "position_3": other}
    smile = dict(expression="joyful grin", eyes_and_brows="crinkled eyes", mouth_and_cheeks="raised cheeks")
    scowl = dict(expression="angry scowl", eyes_and_brows="knitted brows", mouth_and_cheeks="pressed lips")
    a, b = ref.POSITIONS[side], ref.POSITIONS[other]
    caption = f"Two people on stage. The musician on the {a} grins. The musician on the {b} scowls."
    answer = _notes(prompt=caption, word_salad="Two people on stage.",
                    **{a: "Gray hair, joyful grin", b: "Angry scowl"})
    offline.side_effect = [
        _response(dict(smile, face="oval", hair="red curls", pose="kneeling")),
        _response({"face": "freckles", "hair": "gray hair"}),
        _response(scowl), _response(answer),
    ]
    result = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen auf der Bühne.", "vision", "krea2", refs, output_mode="Beides", seed=42)
    first, portrait, second, final = [call.args[1] for call in offline.call_args_list]
    assert first["format"] == second["format"]
    assert set(first["format"]["properties"]) == set(smile) | {
        "intensity", "face_marks", "anime_eyes", "anime_mouth", "anime_symbol",
        "eye_left", "eye_right", "brows", "lips", "teeth", "corners"}
    assert set(portrait["format"]["properties"]) == {"face", "hair", "facial_hair"}
    assert "Bühne" not in first["messages"][0]["content"]
    assert first["messages"][0]["content"] == second["messages"][0]["content"]
    content = final["messages"][-1]["content"]
    evidence, _ = json.JSONDecoder().raw_decode(content.split("observations:\n")[1])
    assert [(n["placement"], n["details"]) for n in evidence] == [
        (a, smile), (a, {"face": "freckles", "hair": "gray hair"}), (b, scowl)]
    assert "red curls" not in content and "kneeling" not in content
    for pos, expression in ((a, smile), (b, scowl)):
        assigned, _ = json.JSONDecoder().raw_decode(content.split(f"Required {pos} person's facial expression: ")[1])
        assert assigned == expression
    assert result.result == tuple(answer[key] for key in ref.OUTPUT_KEYS)


def test_expression_does_not_add_a_portrait_or_change_pose_destinations(offline):
    refs = {"image_1": image(0), "role_1": "Person", "position_1": "Links",
            "image_2": image(1), "role_2": "Gesichtsausdruck", "position_2": "Mitte",
            "image_3": image(2), "role_3": "Pose"}
    offline.side_effect = [
        _response({"face": "glasses", "hair": "gray hair"}),
        _response({"expression": "surprised", "eyes_and_brows": "raised brows", "mouth_and_cheeks": ""}),
        _response({"details": [{"seen_on": "hand", "attribute": "waves"}]}),
        _response(_notes(word_salad="A surprised visitor in the center.", left="A visitor waves.")),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute("Museum", "vision", "moss_image", refs, output_mode="Präprompt")
    pose, final = [call.args[1] for call in offline.call_args_list[-2:]]
    assert "gestures" not in pose["format"]["properties"]
    assert "Identity at center" not in final["messages"][-1]["content"]
    assert "Required center person's facial expression" in final["messages"][-1]["content"]
    assert out.result[1] == "A surprised visitor in the center."
    assert out.result[3:] == ("A visitor waves.", "", "", "")


@pytest.mark.parametrize("instruction", ["A park bench.", ""])
def test_unreadable_expression_warns_without_inventing_a_subject(offline, instruction):
    refs = {"image_4": image(0), "role_4": "Gesichtsausdruck", "position_4": "Rechts"}
    offline.side_effect = [
        _response({"expression": "unknown", "eyes_and_brows": "", "mouth_and_cheeks": "not visible"}),
        _response(_notes(word_salad=instruction)),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(instruction, "vision", "krea2", refs, output_mode="Präprompt")
    assert out.ui["reference_warnings"] == ["Bild 4 übersprungen – keine Mimik erkennbar"]
    if instruction:
        assert "Gesichtsausdruck" not in offline.call_args.args[1]["messages"][-1]["content"]
        assert out.result[1] == instruction and out.result[4] == ""
    else:
        assert offline.call_count == 1
        assert all(isinstance(value, ExecutionBlocker) and value.message is None for value in out.result)
    ref._unload_ollama_model.assert_called_once()


@pytest.mark.parametrize("mode", ref.OUTPUT_MODES)
def test_krea2_global_style_keeps_technique_separate_from_scene(offline, mode):
    refs = {"image_6": image(1), "role_6": "Style"}
    technique = {"medium": "Hand-pulled woodcut", "rendering": "tapered cuts, ink grain, broken outlines"}
    scene = 'A bicycle beside a sign reading "WALD_07".'
    caption = scene + " Tapered cuts and broken outlines define the wheels in this woodcut."
    answer = {}
    if mode != "Präprompt":
        answer["prompt"] = caption
    if mode != "Prompt":
        answer.update(_notes(word_salad=scene, style_anchor="woodcut, tapered cuts, ink grain", left="", right=""))
    offline.side_effect = [_response({**technique, "subjects": "boats in a harbor"}), _response(answer)]
    out = ref.OnekoOllamaReferencePrompt.execute(
        'Ein Fahrrad am Schild "WALD_07". fluid pour painting', "vision", "krea2", refs,
        output_mode=mode, detail_level="Automatisch").result
    analysis, synthesis = (call.args[1] for call in offline.call_args_list)
    # A server returning the older two-field response must still work with the new request.
    assert set(analysis["format"]["properties"]) == {
        "source_only", "style_label", "medium", "technique", "ornaments", "shape_language"}
    assert "Fahrrad" not in analysis["messages"][0]["content"]
    content = synthesis["messages"][-1]["content"]
    styles, _ = json.JSONDecoder().raw_decode(content.split("Global style:\n")[1])
    assert styles == [technique] and "boats" not in content
    assert "fluid pour painting" not in content
    assert 'Ein Fahrrad am Schild "WALD_07".' in content
    assert "images" not in synthesis["messages"][-1]
    if mode != "Präprompt":
        assert ref.krea2.STYLE_CAPTION in content and ref.krea2.CAPTION not in content
        assert out[0] == caption
    if mode != "Prompt":
        assert synthesis["format"]["properties"]["style_anchor"]["minLength"] == 1
        assert out[2] == answer["style_anchor"]


@pytest.mark.parametrize("profile", ["krea2", "anima", "moss_image"])
def test_role_repair_reuses_all_observations_and_separates_style_vocabulary(offline, profile):
    refs = {"image_1": image(1), "role_1": "Hintergrund",
            "image_2": image(0), "role_2": "Person", "position_2": "Rechts",
            "image_3": image(2), "role_3": "Style",
            "image_4": image(0), "role_4": "Gesichtsausdruck", "position_4": "Rechts"}
    scene = "Im Wald links hockt eine Elfe und rechts ist eine Frau"
    instruction = scene + " fluid pour painting volumetric lighting vivid colors skin detail"
    corrected = ("Two figures in a forest at night, beside glowing mushrooms. An elf crouches on the left. "
                 "On the right, a woman with dark hair shows intense fear, her eyes wide.")
    offline.side_effect = [
        _response(dict(details="misty forest", landmark="glowing mushrooms", time_of_day="night")),
        _response(dict(face="high cheekbones", hair="dark hair", facial_hair="black moustache")),
        _response(dict(medium="ink illustration", rendering="fine outlines, sharp shadows")),
        _response(dict(expression="fear", intensity="intense", eyes_and_brows="wide eyes",
                       mouth_and_cheeks="parted lips")),
        _response(dict(prompt="An elf crouches on the left. A woman smiles on the right in a forest.")),
        _response(dict(prompt=corrected)),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(instruction, "vision", profile, refs, seed=76)
    assert out.result[0] == corrected and out.ui["reference_warnings"] == []
    assert offline.call_count == 6
    for seed, call in enumerate(offline.call_args_list[-2:], start=76):
        msg = call.args[1]["messages"][-1]
        assert "images" not in msg and call.args[1]["options"]["seed"] == seed
        assert "fluid pour painting" not in msg["content"] and "moustache" not in msg["content"]
        assert "high cheekbones" in msg["content"] and "dark hair" in msg["content"]
        assert "volumetric lighting, vivid colors, skin detail" in msg["content"]
        assert "Requested scene:\n" + scene in msg["content"]
    repair = offline.call_args.args[1]["messages"][-1]["content"].split("Correct the previous error")[1]
    assert 'prompt (right) "intense fear"' in repair and "glowing mushrooms" in repair and "night" in repair


@pytest.mark.parametrize("retry", [_response(dict(prompt="A forest.")), {"done_reason": "length"},
                                   RuntimeError("model unavailable")])
def test_missing_background_keeps_valid_output_on_failed_optional_repair(offline, retry):
    refs = {"image_2": image(0), "role_2": "Hintergrund"}
    offline.side_effect = [
        _response(dict(details="pine forest", landmark="glowing mushrooms", time_of_day="night")),
        _response(dict(prompt="A pine forest at night.")), retry,
    ]
    out = ref.OnekoOllamaReferencePrompt.execute("Wald", "vision", "krea2", refs)
    assert out.result[0] == "A pine forest at night."
    assert "glowing mushrooms" in out.ui["reference_warnings"][0]
    assert "night" not in out.ui["reference_warnings"][0]
    assert offline.call_count == 3


def test_expression_checked_in_the_assigned_refiner_region(offline):
    refs = {"image_1": image(0), "role_1": "Gesichtsausdruck", "position_1": "Rechts"}
    caption = "Two people stand together. The woman on the right shows clear fear."
    corrected = _notes(prompt=caption, left="A man", right="A woman showing clear fear")
    offline.side_effect = [
        _response(dict(expression="fear", intensity="clear", eyes_and_brows="raised brows", mouth_and_cheeks="")),
        _response(dict(corrected, left="A man showing clear fear", right="A woman")),
        _response(corrected),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute("Links ein Mann, rechts eine Frau", "vision", "moss_image",
                                                 refs, output_mode="Beides")
    assert out.result[4] == corrected["right"] and out.ui["reference_warnings"] == []
    assert 'right "clear fear"' in offline.call_args.args[1]["messages"][-1]["content"]


def test_swapped_expressions_in_caption_are_detected_in_either_order():
    phrases = [("left", "intense anger"), ("right", "clear fear")]
    wrong = "On the left, a look of clear fear. On the right, a face showing intense anger."
    right = "On the right is a look of clear fear. On the left is a face showing intense anger."
    assert len(ref._missing_phrases(wrong, phrases)) == 2
    assert not ref._missing_phrases(right, phrases)
    trailing = "A figure showing intense anger sits on the left, while a woman showing clear fear stands on the right."
    assert not ref._missing_phrases(trailing, phrases)


def test_background_check_allows_connecting_words_but_requires_distinctive_details():
    phrase = "Glowing fungi in dark forest path"
    assert ref._contains_phrase("At dusk, glowing fungi dotting the dark forest path.", phrase)
    assert not ref._contains_phrase("Fungi dot the dark forest path.", phrase)
    assert not ref._contains_phrase("The sky is glowing. Fungi dot the dark forest path.", phrase)
    assert ref._contains_phrase("She shows an intense look of fear.", "intense fear")
    assert not ref._contains_phrase("Her expression suggests subtle fear.", "intense fear")


@pytest.mark.parametrize("marks,eyes,emotion,expected", [
    ("sweat", "Open eyes, raised inner brows", "Sadness", "fear"),
    ("tears", "Open eyes, raised inner brows", "sadness", "sadness"),
    ("sweat", "Drooping lids, raised inner brows", "sadness", "sadness"),
    ("sweat", "Wide eyes, lifted brows", "surprise", "surprise"),
    ("", "Wide eyes, lifted brows", "concern", "concern"),
])
def test_facial_marks_are_considered_with_eyes_and_lips(marks, eyes, emotion, expected):
    observed = dict(face_marks=marks, eyes_and_brows=eyes, mouth_and_cheeks="parted lips",
                    intensity="clear", expression=emotion)
    evidence = ref._read_response(_response(observed), "expression", ())
    assert evidence["expression"] == expected
    assert evidence["intensity"] == "clear"
    assert evidence["eyes_and_brows"] == eyes


_SHOCK = dict(expression="shock", intensity="intense", eyes_and_brows="round", mouth_and_cheeks="slightly parted",
              anime_eyes="blank white circular eyes", anime_symbol="blue forehead shading with vertical shock lines")
_POUT = dict(expression="anger", intensity="clear", eyes_and_brows="narrowed", mouth_and_cheeks="pursed lips",
             anime_mouth="balloon-like puffed cheeks", anime_symbol="steam puffs beside the head")


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
def test_missing_graphic_features_stay_with_each_face_after_text_retry(offline, profile):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Links",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Rechts"}
    caption = "On the right, a woman shows clear anger. On the left, an elf shows intense shock."
    answer = _notes(prompt=caption, word_salad="An elf and a woman face each other.", style_anchor="",
                    left="An elf in intense shock.", right="A woman showing clear anger.")
    offline.side_effect = [_response(_SHOCK), _response(_POUT), _response(answer), RuntimeError("unavailable")]
    output = ref.OnekoOllamaReferencePrompt.execute(
        "Links zeigt eine Elfe auf die Frau rechts.", "vision", profile, refs, output_mode="Beides", seed=77)
    prompt, summary, style, left, right, top, bottom = output.result
    assert (summary, style, top, bottom) == (answer["word_salad"], "", "", "")
    assert not output.ui["reference_warnings"]
    assert offline.call_count == 4
    assert all("images" not in c.args[1]["messages"][-1] for c in offline.call_args_list[2:])
    correction = offline.call_args.args[1]["messages"][-1]["content"].split("Correct the previous error")[1]
    for pos, details, own, other in [("left", _SHOCK, left, right), ("right", _POUT, right, left)]:
        for key in ("anime_eyes", "anime_mouth", "anime_symbol"):
            if key in details:
                phrase = details[key]
                assert f'prompt ({pos}) "{phrase}"' in correction and f'{pos} "{phrase}"' in correction
                assert prompt.count(phrase) == own.count(phrase) == 1 and phrase not in other
                assert any(f"The {pos} figure" in part and phrase in part for part in prompt.split("."))


@pytest.mark.parametrize("key,phrase", [
    ("anime_eyes", "heart-shaped eyes"), ("anime_eyes", "spiral eyes"),
    ("anime_eyes", "white triangular eyes"), ("anime_mouth", "tiny W-shaped cat mouth"),
    ("anime_mouth", "oversized jagged teeth"), ("anime_symbol", "red cross-shaped anger mark on the forehead"),
    ("anime_symbol", "twin waterfalls of tears"), ("anime_symbol", "oversized sweat drop at the temple"),
])
def test_visible_symbol_alone_survives_without_guessed_emotion(key, phrase):
    data = dict(expression="", eyes_and_brows="", mouth_and_cheeks="", intensity="intense",
                hair="red", **{key: phrase.swapcase()})
    evidence = ref._read_response(_response(data), "expression", ())
    assert evidence == {key: phrase}
    notes = [dict(role="Gesichtsausdruck", details=evidence, placement="center")]
    assert list(ref._reference_phrases("", notes)) == [("center", phrase)]


def test_natural_face_ignores_unknown_comic_fields_and_tears_override_sweat():
    natural = dict(eyes_and_brows="open", mouth_and_cheeks="parted", expression="fear")
    response = _response(dict(natural, anime_eyes="none", anime_mouth=["invented"], anime_symbol="blue hat"))
    assert ref._read_response(response, "expression", ()) == natural
    tears = _response(dict(natural, face_marks="sweat", anime_symbol="twin waterfalls of tears"))
    assert ref._read_response(tears, "expression", ()) == dict(natural, anime_symbol="twin waterfalls of tears")
    sad = dict(eyes_and_brows="drooping eyelids", mouth_and_cheeks="slight downturn",
               expression="sadness", intensity="clear")
    ordinary = _response(dict(sad, face_marks="none", anime_symbol="twin waterfalls of tears"))
    assert ref._read_response(ordinary, "expression", ()) == dict(sad, face_marks="tears")


def test_synthesis_corrects_swapped_anime_eyes_without_repeating_the_analysis(offline):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Links",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Rechts"}
    eye = dict(expression="", eyes_and_brows="", mouth_and_cheeks="")
    caption = "On the left, a woman with spiral eyes. On the right, a woman with heart-shaped eyes."
    offline.side_effect = [
        _response(dict(eye, anime_eyes="spiral eyes")), _response(dict(eye, anime_eyes="heart-shaped eyes")),
        _response(dict(prompt=caption.replace("left", "other").replace("right", "left").replace("other", "right"))),
        _response(dict(prompt=caption)),
    ]
    output = ref.OnekoOllamaReferencePrompt.execute("Zwei Frauen.", "vision", "anima", refs)
    assert output.result[0] == caption and not output.ui["reference_warnings"]
    assert offline.call_count == 4


def test_bad_expression_json_skips_only_that_reference(offline):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Links"}
    offline.side_effect = [_response({}), {"done_reason": "length"}, _response(dict(prompt="An elf in a forest."))]
    output = ref.OnekoOllamaReferencePrompt.execute("Eine Elfe im Wald.", "vision", "anima", refs)
    assert output.result[0] == "An elf in a forest."
    assert "Bild 1" in output.ui["reference_warnings"][0]


@pytest.mark.parametrize("features,expected", [
    (_SHOCK, "shock"),
    (dict(anime_mouth="oversized jagged teeth", anime_symbol="red cross-shaped anger mark on the forehead"), "anger"),
])
def test_distinctive_graphics_correct_weak_label(features, expected):
    observed = dict(features, expression="concern", intensity="subtle", eyes_and_brows="tense", mouth_and_cheeks="")
    evidence = ref._read_response(_response(observed), "expression", ())
    assert (evidence["intensity"], evidence["expression"]) == ("intense", expected)


def test_puffed_cheeks_are_used_only_with_graphic_evidence():
    natural = dict(eyes_and_brows="narrowed", mouth_and_cheeks="noticeably puffed cheeks", expression="anger")
    response = _response(dict(natural, anime_mouth="none", anime_eyes="none", anime_symbol="none"))
    assert ref._read_response(response, "expression", ()) == natural
    with_steam = _response(dict(natural, anime_mouth="none", anime_symbol=_POUT["anime_symbol"]))
    assert ref._read_response(with_steam, "expression", ())["anime_mouth"] == _POUT["anime_mouth"]


def test_spiral_eyes_do_not_imply_a_cat_mouth():
    dizzy = dict(eyes_and_brows="wide", mouth_and_cheeks="slightly parted", expression="surprise",
                 anime_eyes="spiral eyes", anime_symbol="stars circling the head", anime_mouth="tiny W-shaped cat mouth")
    observed = ref._read_response(_response(dizzy), "expression", ())
    assert "anime_mouth" not in observed and observed["mouth_and_cheeks"] == "slightly parted"
    assert observed["anime_eyes"] == "spiral eyes" and observed["anime_symbol"] == "stars circling the head"


def test_geometry_requires_paired_shapes_and_whiskers():
    # Synthetic masks only. No user photos, filenames or model downloads.
    detect = ref.reference_face_shapes.inspect_face
    portrait = Image.new("RGB", (192, 192), "tan")
    draw = ImageDraw.Draw(portrait)
    draw.ellipse((50, 67, 72, 89), "black")
    draw.ellipse((54, 71, 68, 85), "white")
    assert not detect(portrait)
    draw.ellipse((120, 67, 142, 89), "black")
    draw.ellipse((124, 71, 138, 85), "white")
    assert detect(portrait) == {"anime_eyes": "blank white circular eyes"}

    portrait = Image.new("RGB", (192, 192), "tan")
    draw = ImageDraw.Draw(portrait)
    draw.line([(84, 105), (90, 114), (96, 106), (102, 114), (108, 105)], "black", width=3)
    assert not detect(portrait)
    for x in (51, 128):
        for y in (101, 109, 117):
            draw.rectangle((x, y, x + 12, y + 2), "black")
    for view in (portrait, ImageOps.mirror(portrait)):
        assert detect(view) == {"anime_mouth": "tiny W-shaped cat mouth", "anime_symbol": "drawn whisker marks"}


def test_portrait_graphic_replaces_wrong_symbol_before_synthesis(offline):
    portrait = Image.new("RGB", (192, 192), "tan")
    ImageDraw.Draw(portrait).polygon([(152, 20), (162, 51), (152, 60), (142, 51)], "deepskyblue")
    pixels = np.asarray(portrait, dtype=np.float32) / 255
    refs = {"image_1": pixels, "role_1": "Gesichtsausdruck", "position_1": "Rechts"}
    answer = "On the right, a woman shows clear joy with an oversized sweat drop at the temple."
    offline.side_effect = [
        _response(dict(anime_symbol="drool at the lip", face_marks="tears", eyes_and_brows="smiling",
                       mouth_and_cheeks="wide grin", expression="joy", intensity="clear")),
        _response(dict(prompt=answer)),
    ]
    output = ref.OnekoOllamaReferencePrompt.execute("Rechts eine Frau.", "vision", "moss_image", refs)
    assert output.result[0] == answer and not output.ui["reference_warnings"]
    synthesis = offline.call_args.args[1]["messages"][-1]["content"]
    assert "oversized sweat drop at the temple" in synthesis and "drool" not in synthesis
    assert "face_marks" not in synthesis


@pytest.mark.parametrize("scene", ["Links lächelt die Frau.", "Links die Frau ohne Anime-Symbole.",
                                  "On the left, a woman without tears."])
def test_user_expression_override_does_not_leak_into_other_side(scene):
    tears = dict(expression="grief", intensity="intense", anime_symbol="twin waterfalls of tears")
    notes = [dict(role="Gesichtsausdruck", details=detail, placement=pos)
             for pos, detail in [("left", tears), ("right", _SHOCK)]]
    scene += " Rechts steht die Elfe."
    left, right = ref.scene_text.prioritize_text(scene, notes)
    assert "anime_symbol" not in left["details"] and right == notes[1]
    assert ("left", tears["anime_symbol"]) not in ref._reference_phrases(scene, (left, right))


def test_explicit_length_wins_over_graphic_effect_repair(offline):
    refs = {"image_1": image(1), "role_1": "Gesichtsausdruck", "position_1": "Rechts"}
    offline.side_effect = [_response(_SHOCK), _response(dict(prompt="An elf steps back."))]
    result = ref.OnekoOllamaReferencePrompt.execute("Ein Satz über eine Elfe.", "vision", "moss_image", refs)
    assert offline.call_count == 2 and result.result[0] == "An elf steps back."


def test_scene_can_override_both_expression_and_background(offline):
    refs = {"image_1": image(1), "role_1": "Hintergrund",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Rechts"}
    caption = "A laughing woman on the right in a sunny forest."
    offline.side_effect = [
        _response(dict(details="forest", landmark="red flowers", time_of_day="night")),
        _response(dict(expression="fear", intensity="intense", eyes_and_brows="wide eyes", mouth_and_cheeks="")),
        _response(dict(prompt=caption)),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Die Frau rechts lacht am Tag im Wald ohne Blumen.", "vision", "krea2", refs)
    assert out.result[0] == caption and out.ui["reference_warnings"] == []


FOREST = (
    "Mitten in einem dunklen, verwunschenen Wald hockt links eine blonde Elfe mit spitzen Ohren. "
    "Rechts steht eine Frau mit dunklen Haaren.\n"
    "Die Elfe ist außer sich vor Wut und schreit die Frau an. Sie zeigt mit dem Zeigefinger auf die Frau.\n"
    "Die Frau weicht voller Angst zurück. Ihre Augen sind weit aufgerissen. "
    "Mit beiden Händen hält sie einen großen goldenen Schlüssel vor ihrer Brust.\n"
    "Es ist Mitternacht. Beide Figuren sind vollständig sichtbar."
)
FOREST_CAPTION = (
    "A full-body view in a forest at midnight with glowing mushrooms. "
    "On the left, a blonde elf with pointed ears crouches in intense anger while pointing her index finger. "
    "On the right, a terrified woman holds a large gold key against her chest with both hands."
)


@pytest.mark.parametrize("profile", ["anima", "moss_image", "krea2"])
def test_written_scene_overrides_later_conflicting_observations(offline, profile):
    refs = {"image_1": image(1), "role_1": "Hintergrund",
            "image_2": image(0), "role_2": "Gesichtsausdruck", "position_2": "Rechts",
            "image_3": image(2), "role_3": "Gesichtsausdruck", "position_3": "Links"}
    weak = dict(expression="sadness", intensity="subtle", eyes_and_brows="downcast eyes",
                mouth_and_cheeks="drooping lips", face_marks="tears")
    offline.side_effect = [
        _response(dict(details="misty woods at dusk", time_of_day="dusk", landmark="glowing mushrooms")),
        _response(weak), _response(dict(weak, expression="joy")),
        _response(dict(prompt="On the left, a blonde elf stands. On the right, a worried woman stands at dusk.")),
        _response(dict(prompt=FOREST_CAPTION)),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(FOREST, "vision", profile, refs, seed=92)
    assert out.result[0] == FOREST_CAPTION and not out.ui["reference_warnings"]
    assert offline.call_count == 5
    for seed, call in enumerate(offline.call_args_list[-2:], start=92):
        msg = call.args[1]["messages"][-1]
        assert "images" not in msg and call.args[1]["options"]["seed"] == seed
        evidence, _ = json.JSONDecoder().raw_decode(msg["content"].split("observations:\n")[1])
        assert [n["details"] for n in evidence] == [
            {"details": "misty woods at midnight", "time_of_day": "midnight", "landmark": "glowing mushrooms"},
            {"expression": "fear", "intensity": "intense"},
            {"expression": "anger", "intensity": "intense"},
        ]
        assert all(term not in msg["content"] for term in ("dusk", "sadness", "downcast", "drooping", "joy"))
    repair = msg["content"].split("Correct the previous error")[1]
    for cue in ('(left) "crouching', '(left) "pointed ears', '(left) "intense anger', '(right) "intense fear',
                '(right) "holding a large golden key with both hands at chest level', "full-body"):
        assert cue in repair


@pytest.mark.parametrize("first,second", [("links", "rechts"), ("rechts", "links")])
def test_followup_only_overrides_the_named_person(first, second):
    text = f"Hier steht {first} ein Musiker. Eine Frau wartet {second}. Der Musiker lächelt."
    notes = [dict(role="Gesichtsausdruck", placement=ref.PLACEMENTS[p],
                  details=dict(expression="sadness", intensity="clear")) for p in (first, second)]
    kept = list(ref.scene_text.prioritize_text(text, notes))
    assert not kept[0]["details"] and kept[1] == notes[1]
    assert list(ref._reference_phrases(text, kept)) == [(ref.PLACEMENTS[second], "clear sadness")]
    assert notes[0]["details"]["expression"] == "sadness"


@pytest.mark.parametrize("verb,expected", [("hocks", "crouches"), ("is hocking", "is crouching"),
                                          ("is hocked", "is crouched")])
def test_translation_repairs_are_contextual_and_protect_printed_words(verb, expected):
    source = "Eine Elfe mit spitzen Ohren hockt links. Es ist Mitternacht."
    caption = f'The elf with spitzen ears {verb} in the left at dusk. A sign reads "hocks, dusk, spit ear".'
    clean = ref.scene_text.clean_translation(caption, source)
    assert clean == f'The elf with pointed ears {expected} on the left at midnight. A sign reads "hocks, dusk, spit ear".'
    assert ref.scene_text.clean_translation(caption, 'Ein Schild sagt „Mitternacht, hockt, spitze Ohren“.') == caption
    assert ref.scene_text.clean_translation("A horse's hocks at dusk.", "Ein Pferd am Abend.") == "A horse's hocks at dusk."


def test_optional_omissions_keep_output_and_restore_unambiguous_prop_and_framing(offline):
    source = ("Links steht ein Mann. Rechts eine Frau. Die Frau hält mit beiden Händen eine Laterne. "
              "Beide Figuren sind vollständig sichtbar.")
    first = "On the left, a man waits. On the right, a woman looks back."
    offline.side_effect = [_response(dict(prompt=first)), RuntimeError("no second answer")]
    out = ref.OnekoOllamaReferencePrompt.execute(source, "text", "anima", {})
    assert out.result[0].startswith(first) and "head to toe" in out.result[0]
    assert "right figure is holding a lantern with both hands" in out.result[0]
    assert not out.ui["reference_warnings"]
    assert offline.call_count == 2


def test_translation_and_object_owner_are_checked_in_each_branch(offline):
    answer = _notes(prompt=FOREST_CAPTION, style_anchor="", word_salad="Both figures fully visible at dusk.",
                    left="A blonde elf with spit ear is hocking in intense anger, pointing.",
                    right="A woman in intense fear holds a large gold key with both hands against her chest.")
    offline.side_effect = [
        _response(dict(answer, left=answer["left"] + " " + answer["right"], right="A terrified woman.")),
        _response(answer),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(FOREST, "text", "anima", {}, output_mode="Beides")
    assert out.result[0] == FOREST_CAPTION and out.result[4] == answer["right"]
    assert "midnight" in out.result[1] and "pointed ears is crouching" in out.result[3]
    assert 'right "holding a large golden key' in offline.call_args.args[1]["messages"][-1]["content"]
    assert not out.ui["reference_warnings"]


def test_ambiguous_or_excluded_details_do_not_add_scene_requirements():
    source = 'Ein Schild „Mitternacht. Sie hockt mit spitzen Ohren.“ Kein Ganzkörperbild. Rechts hält sie keinen Schlüssel.'
    assert not list(ref.scene_text.written_cues(source))
    assert not list(ref.scene_text.written_cues("From dusk to midnight, no full-body shot."))
    assert not list(ref.scene_text.written_cues("A full-length dress. A horse with dark hocks."))
    assert not list(ref.scene_text.written_cues("She holds a key role in the play."))


def test_scene_cues_respect_a_requested_sentence_limit(offline):
    caption = "The elf waits at night."
    offline.side_effect = [_response(dict(prompt=caption + " A woman watches."))]
    result = ref.OnekoOllamaReferencePrompt.execute("In einem Satz. " + FOREST, "text", "krea2", {})
    assert result.result[0] == caption.replace("night", "midnight")
    assert offline.call_count == 1


def test_repeated_omissions_are_repaired_only_with_unambiguous_owners(offline):
    caption = ("At dusk, a forest. On the left, a blonde elf with a subtle anger expression "
               "points her index finger, while on the right, a woman shows subtle sadness. "
               "scene: dusk; scene: pine trees; left: subtle anger; right: subtle sadness")
    offline.return_value = _response(dict(prompt=caption))
    out = ref.OnekoOllamaReferencePrompt.execute(FOREST, "text", "krea2", {})
    prompt = out.result[0]
    assert "scene:" not in prompt and "dusk" not in prompt
    assert "a crouching blonde elf with pointed ears and an intense anger expression" in prompt
    assert "intense anger" in prompt and "woman shows intense fear" in prompt
    assert prompt.count("key") == 1 and "right figure is holding a large golden key with both hands" in prompt
    assert not out.ui["reference_warnings"] and offline.call_count == 2


def test_unresolved_request_preserves_valid_draft_and_does_not_duplicate_a_prop(offline):
    source = "Links hockt ein Mann. Rechts hält eine Frau mit beiden Händen einen großen goldenen Schlüssel."
    caption = "On the left, a man stands. On the right, a woman carries a golden key in one hand."
    offline.side_effect = [_response(dict(prompt=caption)), _response(dict(prompt="An empty room."))]
    out = ref.OnekoOllamaReferencePrompt.execute(source, "text", "moss_image", {})
    assert out.result[0] == caption
    assert "crouching" in out.ui["reference_warnings"][0]
    assert offline.call_count == 2


@pytest.mark.parametrize("grip", ["against her chest", "in both hands"])
def test_missing_grip_is_completed_on_the_same_object(offline, grip):
    source = "Links wartet ein Mann. Rechts hält die Frau mit beiden Händen einen goldenen Schlüssel vor ihrer Brust."
    caption = f"On the left, a man waits. On the right, a woman holds a gold key {grip}."
    offline.return_value = _response(dict(prompt=caption))
    out = ref.OnekoOllamaReferencePrompt.execute(source, "text", "krea2", {})
    assert out.result[0].count("key") == out.result[0].count("chest") == out.result[0].count("both hands") == 1
    assert not out.ui["reference_warnings"] and offline.call_count == 2


def test_pointing_does_not_split_a_subject_description():
    text = ("On the left, a woman sweats; this woman is pointing towards the right figure, "
            "while on the right, a man waits.")
    sections = ref.scene_text.caption_sections(text)
    assert "pointing" in sections["left"] and sections["right"].startswith("on the right")
    assert not ref.scene_text.caption_sections('A sign reads "On the left. On the right."')


def test_written_requests_outrank_reference_wording_on_retry(offline):
    refs = {"image_1": image(1), "role_1": "Hintergrund"}
    good = "A crouching musician holds a lantern."
    offline.side_effect = [
        _response(dict(time_of_day="morning", landmark="clock tower", details="a square")),
        _response(dict(prompt=good)),
        _response(dict(prompt="A musician holds a lantern at the clock tower in the morning.")),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute("Ein Musiker hockt und hält eine Laterne.", "vision", "anima", refs)
    assert out.result[0] == good
    assert out.ui["reference_warnings"] and offline.call_count == 3


def test_clean_translation_never_strips_quoted_notes_or_ambiguous_times():
    literal = 'The sign says "One. scene: dusk; scene: dusk".'
    assert ref.scene_text.clean_translation(literal, "Um Mitternacht.") == literal
    assert ref.scene_text.clean_translation("At dusk.", "Ein Mantel in midnight blue.") == "At dusk."
    assert ref.scene_text.clean_translation("At dusk.", "Kurz vor Mitternacht.") == "At dusk."


def test_optional_reference_check_leaves_a_skipped_anima_prompt_alone(offline):
    refs = {"image_1": image(1), "role_1": "Hintergrund"}
    offline.side_effect = [
        _response(dict(details="town square", landmark="clock tower", time_of_day="night")),
        _response(dict(prompt="A store window faces the street.")),
        _response(dict(prompt="A store window faces the street.")),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute("A shop window displaying a dress.", "vision", "anima", refs)
    assert all(isinstance(value, ExecutionBlocker) and value.message is None for value in out.result)
    assert len(out.ui["reference_warnings"]) == 1 and "dress" in out.ui["reference_warnings"][0]
    assert offline.call_count == 3


@pytest.mark.parametrize("scene,pos,omit", [
    ("Links ein Mann mit Schnurrbart und rechts eine Frau", "right", True),
    ("Links ein Mann mit Schnurrbart und rechts eine Frau", "left", False),
    ("In der Mitte eine Frau mit Bart", "center", False),
    ('A clean-shaven actor with a sign reading "beard"', None, True),
    ("Eine Person steht im Park", None, False),
])
def test_facial_hair_override_is_local_and_respects_explicit_requests(scene, pos, omit):
    assert ref._omit_source_beard(scene, pos) is omit


def test_style_suffix_does_not_consume_an_explicit_action_or_lettering():
    for text in ('A sign says "fluid pour painting"', 'A visitor looks at a digital painting',
                 'A woman pours water into a bowl.', 'Render this as watercolor painting vivid colors'):
        assert ref._separate_rendering(text, True) == (text, [])
    text = 'A woman pours water into a bowl. fluid pour painting vivid colors'
    assert ref._separate_rendering(text, False) == ('A woman pours water into a bowl.',
                                                    ['fluid pour painting', 'vivid colors'])


STYLE = dict(source_only="red hair, armor, sailboat", style_label="Art Nouveau illustration",
             medium="ink on textured paper, floral vines", technique="gold outlines, soft gradients",
             ornaments="ornate border", shape_language="curved forms, long red hair, exaggerated eyes")


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
@pytest.mark.parametrize("mode", ref.OUTPUT_MODES)
def test_style_is_added_once_to_each_active_output_without_sending_the_subject_to_the_writer(offline, profile, mode):
    refs = dict(image_1=image(1), role_1="Style")
    scene = 'A bicycle beside a sign reading "WALD_07".'
    anchor = "Art Nouveau illustration. Ink on textured paper. Gold outlines, soft gradients."
    answer = {} if mode == "Präprompt" else {"prompt": scene}
    if mode != "Prompt":
        answer.update(_notes(word_salad=scene, style_anchor="added by an incompatible server", left="", right=""))
    offline.side_effect = [_response(STYLE), _response(answer)]
    out = ref.OnekoOllamaReferencePrompt.execute('Fahrrad am Schild "WALD_07". fluid pour painting',
                                                "vision", profile, refs, output_mode=mode, seed=193)
    assert offline.call_count == 2
    observation, writer = (call.args[1] for call in offline.call_args_list)
    assert observation["options"]["seed"] == writer["options"]["seed"] == 193
    request = writer["messages"][-1]
    assert "images" not in request and "Fahrrad" in request["content"]
    for word in ("sailboat", "gold outlines", "floral", "long red hair", "fluid pour painting"):
        assert word not in request["content"]
    prompt, content, style, *areas = out.result
    if mode == "Präprompt":
        assert isinstance(prompt, ExecutionBlocker)
    else:
        assert prompt == anchor + " " + scene
    if mode == "Prompt":
        assert all(isinstance(v, ExecutionBlocker) for v in out.result[1:])
    else:
        assert style == anchor and content == scene and areas == [""] * 4
        assert writer["format"]["properties"]["style_anchor"]["enum"] == [""]
    ref._unload_ollama_model.assert_called_once()


@pytest.mark.parametrize("flags, expected", [
    ({}, "Ink on textured paper. Gold outlines, soft gradients."),
    (dict(style_medium=False, style_technique=False), ""),
    (dict(style_medium=False, style_ornaments=True), "Gold outlines, soft gradients. Floral vines, ornate border."),
    (dict(style_technique=False, style_shape_language=True), "Ink on textured paper. Curved forms, exaggerated eyes."),
])
def test_style_only_is_one_seeded_observation_with_independent_switches_and_no_invented_scene(offline, flags, expected):
    offline.return_value = {"response": json.dumps(STYLE)}
    out = ref.OnekoOllamaReferencePrompt.execute("", "qwen3-vl:4b", "krea2",
                                                dict(image_1=image(0), role_1="Style"), output_mode="Beides", **flags)
    expected = ("Art Nouveau illustration. " + expected).strip()
    assert out.result == (expected, "", expected, "", "", "", "")
    assert offline.call_count == 1
    url, payload, _ = offline.call_args.args
    assert url.endswith("/api/generate") and payload["raw"] and "[img-0]" in payload["prompt"]
    assert len(payload["images"]) == 1
    assert set(payload["format"]["properties"]) == set(STYLE)


def test_style_uses_raw_qwen_with_system_message_preserves_local_scope_and_quoted_words(offline):
    refs = dict(image_1=image(0), role_1="Style", position_1="Links")
    caption = 'Two women beside a sign reading "A round black glasses". The woman on the left wears a round black glasses.'
    notes = _notes(prompt=caption, word_salad=caption, style_anchor="", left="A woman.", right="Another woman.")
    offline.side_effect = [{"response": json.dumps(reply)} for reply in (STYLE, notes)]
    out = ref.OnekoOllamaReferencePrompt.execute(
        'Links eine Frau, rechts eine Frau. Aufschrift "A round black glasses".', "qwen3-vl:4b", "krea2",
        refs, output_mode="Beides", style_ornaments=True).result
    assert "On the left, Art Nouveau" in out[0] and "ornate border" in out[0]
    assert '"A round black glasses"' in out[0] and "wears round black glasses" in out[0]
    assert out[3].startswith("Art Nouveau") and out[4] == notes["right"] and not out[2]
    assert "Art Nouveau" not in out[1]
    prompt = offline.call_args.args[1]["prompt"]
    assert prompt.startswith("<|im_start|>system\n") and "[img-0]" not in prompt


def test_style_retries_an_invalid_label_and_drops_source_motifs(offline):
    reply = dict(STYLE, style_label="Art Nouveau Armor Portrait", medium="textured paper background, halftone dots",
                 technique="shading on sailboat, metallic ink, gold filigree, large eyes")
    offline.side_effect = [_response(dict(STYLE, style_label="")), _response(reply)]
    result = ref.OnekoOllamaReferencePrompt.execute("", "vision", "moss_image",
                                                   dict(image_1=image(1), role_1="Style")).result
    assert result[0] == "Art Nouveau illustration. Textured paper. Halftone dots, metallic ink."
    assert offline.call_count == 2
    ref._unload_ollama_model.assert_called_once()


def test_one_sentence_style_uses_only_selected_observations_without_an_extra_prefix(offline):
    caption = "An ink illustration with gold outlines depicts an apple."
    offline.side_effect = [_response(STYLE), _response(dict(prompt=caption))]
    result = ref.OnekoOllamaReferencePrompt.execute("Ein Apfel in einem Satz", "vision", "krea2",
                                                   dict(image_1=image(0), role_1="Style")).result
    assert result[0] == caption
    request = offline.call_args.args[1]["messages"][-1]["content"]
    assert "gold outlines" in request and "curved forms" not in request and "ornate border" not in request


def test_translation_hint_for_similarity_ignores_negative_requests_and_lettering():
    hints = ref.scene_text.translation_hints
    assert hints("Zwei fast identische Bäume.") == ["Translate fast identisch as nearly identical."]
    assert hints('Ein Schild mit „fast identisch“. Die Bäume sind nicht fast identisch.') == []


def test_repeat_limit_in_combined_output_reuses_image_and_keeps_complete_sentences(offline):
    complete = "Two fast identical adult sisters embrace. The sister on the left wears black glasses."
    clipped = complete + " " + "x" * (360 - len(complete) - 1)
    summary = complete + " " + "x" * (480 - len(complete) - 1)
    offline.side_effect = [
        _response(STYLE), RuntimeError('HTTP 500: prediction aborted, token repeat limit reached'),
        _response(_notes(style_anchor="", word_salad=summary)), _response({"prompt": clipped})]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei fast identische erwachsene Schwestern umarmen sich. Links eine Brille.", "vision", "anima",
        dict(image_1=image(0), role_1="Style"), output_mode="Beides", seed=193, detail_level="Kompakt")
    expected = complete.replace("fast identical", "nearly identical")
    assert out.result[0] == out.result[2] + " " + expected
    assert out.result[1] == expected
    assert offline.call_count == 4
    assert [len(c.args[1]["messages"][-1].get("images", [])) for c in offline.call_args_list] == [1, 0, 0, 0]
    assert [c.args[1]["options"]["seed"] for c in offline.call_args_list] == [193, 193, 194, 194]


def test_vision_repeat_retries_once_but_does_not_mask_server_errors(offline):
    refs = dict(image_1=image(0), role_1="Style")
    offline.side_effect = [RuntimeError("token repeat limit reached"), _response(STYLE)]
    ref.OnekoOllamaReferencePrompt.execute("", "vision", "anima", refs, seed=52)
    assert [c.args[1]["options"]["seed"] for c in offline.call_args_list] == [52, 53]
    first, second = [c.args[1]["messages"][0] for c in offline.call_args_list]
    assert first["images"] == second["images"] and first["content"] != second["content"]
    offline.side_effect = [RuntimeError("model missing")]
    with pytest.raises(RuntimeError, match="model missing"):
        ref.OnekoOllamaReferencePrompt.execute("", "vision", "anima", refs)
    assert offline.call_count == 3


def test_placed_style_is_never_promoted_to_global_style():
    local = {"image": "image_1", "role": "Style", "placement": "left",
             "details": {"medium": "Ink", "rendering": "crosshatching"}}
    global_style = {"image": "image_2", "role": "Style",
                    "details": {"medium": "Watercolor", "rendering": "soft washes"}}
    empty = ref._scene_message("Trees", [], "krea2", "brief")["content"]
    assert ref.krea2.CAPTION in empty and "Global style:" not in empty
    local_only = ref._scene_message("Trees", [local], "krea2", "brief")["content"]
    assert "Global style:" not in local_only and "Fixed left: image_1 (Style)" in local_only
    assert ref._note_requirements("Trees", [local], "Nur Vorgaben")[0] == ("left",)
    both = ref._scene_message("Trees", [local, global_style], "krea2", "brief")["content"]
    styles, _ = json.JSONDecoder().raw_decode(both.split("Global style:\n")[1])
    assert styles == [global_style["details"]]
    assert "Fixed left: image_1 (Style)" in both


def test_clothing_truncation_retries_only_that_image_with_compact_schema(offline):
    refs = {"image_1": image(0), "role_1": "Pose",
            "image_2": image(1), "role_2": "Person",
            "image_3": image(2), "role_3": "Kleidung", "position_3": "Links",
            "image_4": image(0), "role_4": "Style",
            "image_5": image(1), "role_5": "Hintergrund"}
    offline.side_effect = [
        _response({"details": [{"seen_on": "hand", "attribute": "raised hand"}], "source_only": ""}),
        _response({"face": "oval", "hair": "red"}),
        {"done_reason": "length", "prompt_eval_count": 512, "message": {"content": '{"details":"partial'}},
        _response({"details": "blue linen jacket", "source_only": ""}),
        _response({"medium": "Watercolor", "rendering": "wet on wet"}),
        _response({"details": "station", "source_only": ""}),
        _response({"prompt": "A person in a blue linen jacket at the station.",
                   **_notes(word_salad="A person waves at the station.", left="blue linen jacket",
                            right="train", top="roof", bottom="platform")}),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Am Bahnhof", "vision", "anima", refs, seed=845520898635326, context_length="32768",
        output_mode="Beides", fill_mode="Alle Felder ergänzen")
    assert out.result[3] == "blue linen jacket"
    assert offline.call_count == 7
    _, _, first, retry, _, background, final = [call.args[1] for call in offline.call_args_list]
    assert first["messages"][0]["images"] == retry["messages"][0]["images"]
    assert retry["messages"][0]["content"] != first["messages"][0]["content"]
    assert "Kleidung" in retry["messages"][0]["content"]
    assert retry["options"] == {**first["options"], "num_predict": 3072, "seed": 845520898635327}
    assert all(c.args[1]["options"]["seed"] == 845520898635326
               for i, c in enumerate(offline.call_args_list) if i != 3)
    assert retry["format"]["properties"]["source_only"]["enum"] == [""]
    assert retry["format"]["properties"]["details"]["maxLength"] == 240
    assert first["format"]["properties"]["details"]["maxLength"] == 768
    assert set(background["format"]["properties"]) == {"time_of_day", "landmark", "details"}
    assert "blue linen jacket" in final["messages"][-1]["content"]
    assert "partial" not in final["messages"][-1]["content"]


def test_repeated_truncation_identifies_reference_and_unloads_model(offline):
    offline.return_value = {"done_reason": "length", "prompt_eval_count": 1024}
    refs = {"image_3": image(2), "role_3": "Kleidung"}
    with pytest.raises(RuntimeError, match=r"Bild 3 \(Kleidung\).*Tokenlimit"):
        ref.OnekoOllamaReferencePrompt.execute("", "vision", "anima", refs, context_length="2048")
    assert offline.call_count == 2
    assert offline.call_args.args[1]["format"]["properties"]["source_only"]["enum"] == [""]
    ref._unload_ollama_model.assert_called_once()


def test_moss_checks_the_finished_sentence_without_repeating_image_analysis(offline):
    caption = 'A close-up shows one sign reading „Los!  Los!\nCafé_7“ in the snow.'
    offline.side_effect = [
        _response({"details": "pink snow", "source_only": ""}),
        _response({"prompt": "Pink snow lies on the ground. " + caption}),
        _response({"prompt": "MOSS-Image: " + caption + " Another sign stands nearby."}),
    ]
    result = ref.OnekoOllamaReferencePrompt.execute(
        'In einem Satz. Ein Schild mit der Aufschrift „Los!  Los!\nCafé_7“.',
        "vision", "moss_image", {"image_1": image(1)}).result
    assert result[0] == caption
    assert offline.call_count == 3
    retry = offline.call_args.args[1]["messages"][-1]
    assert "images" not in retry and "visible text" in retry["content"]
    ref._unload_ollama_model.assert_called_once()


@pytest.mark.parametrize("profile", ["moss_image", "anima", "krea2"])
def test_clear_subject_count_change_triggers_correction(offline, profile):
    correct = "One woman stands on the left in a snowy forest."
    offline.side_effect = [_response({"prompt": "Two women stand in a snowy forest."}),
                           _response({"prompt": correct})]
    result = ref.OnekoOllamaReferencePrompt.execute(
        "Eine einzige Frau links im verschneiten Wald.", "text", profile, {}, seed=43).result
    assert result[0] == correct
    assert offline.call_count == 2
    assert [call.args[1]["options"]["seed"] for call in offline.call_args_list] == [43, 44]


@pytest.mark.parametrize("role", ["Elfe", "Geigerin"])
def test_krea2_two_fixed_people_are_not_a_single_woman(offline, role):
    refs = {"image_1": image(1), "role_1": "Person", "position_1": "Links",
            "image_2": image(0), "role_2": "Kleidung", "position_2": "Links",
            "image_3": image(2), "role_3": "Person", "position_3": "Rechts"}
    caption = "Two women stand in a clearing, one on the left and one on the right."
    offline.side_effect = [
        _response({"face": "oval", "hair": "red"}),
        _response({"details": "blue coat", "source_only": ""}),
        _response({"face": "round", "hair": "gray"}),
        _response(_notes(prompt=caption, word_salad=caption)),
    ]
    result = ref.OnekoOllamaReferencePrompt.execute(
        f"Im Wald links steht eine {role} und rechts eine Frau.", "vision", "krea2", refs,
        output_mode="Beides").result
    assert result[:2] == (caption, caption)
    assert offline.call_count == 4


def test_krea2_partial_count_in_text_only_scene():
    caption = "Two women stand together under an oak tree."
    assert ref._finish_scene(caption, "krea2", "Eine Elfe und eine Frau am Baum.", False) == caption


@pytest.mark.parametrize("second_role,position", [("Person", "Links"), ("Kleidung", "Rechts"),
                                                    ("Person", "Automatisch")])
def test_krea2_only_distinct_fixed_people_count(offline, second_role, position):
    refs = {"image_1": image(0), "role_1": "Person", "position_1": "Links",
            "image_2": image(1), "role_2": second_role, "position_2": position}
    portrait = _response({"face": "oval", "hair": "red"})
    detail = _response({"details": "blue coat", "source_only": ""})
    offline.side_effect = [portrait, portrait if second_role == "Person" else detail,
                           _response({"prompt": "Two women stand in a forest."}),
                           _response({"prompt": "One woman stands in a forest."})]
    result = ref.OnekoOllamaReferencePrompt.execute("Eine Frau im Wald.", "vision", "krea2", refs)
    assert result.result[0] == "One woman stands in a forest."
    assert offline.call_count == 4


def test_anima_german_location_does_not_skip_the_prompt(offline):
    source = "anime save Mitten in einem dunklen, verwunschenen Wald hockt links eine blonde Elfe. Rechts steht eine Frau."
    caption = "A blonde elf crouches on the left in a dark forest. A woman stands on the right."
    offline.return_value = _response({"prompt": caption})
    out = ref.OnekoOllamaReferencePrompt.execute(source, "vision", "anima", {})
    assert out.result[0] == caption
    assert out.ui["reference_warnings"] == []
    assert offline.call_count == 1


def test_anima_detail_repair_preserves_the_corrected_prompt(offline):
    complete = "A red dress hangs in the window."
    offline.side_effect = [_response({"prompt": "Red fabric hangs in the window."}),
                           _response({"prompt": complete})]
    output = ref.OnekoOllamaReferencePrompt.execute(complete, "text", "anima", {}, seed=42)
    assert output.result[0] == complete
    assert not output.ui["reference_warnings"]
    assert offline.call_count == 2
    assert "dress" in offline.call_args.args[1]["messages"][-1]["content"]
    assert [call.args[1]["options"]["seed"] for call in offline.call_args_list] == [42, 43]


@pytest.mark.parametrize("detail", ["dress", "leather"])
def test_anima_repeated_omission_skips_output_with_warning(offline, caplog, detail):
    offline.return_value = _response({"prompt": "A store window faces the street."})
    result = ref.OnekoOllamaReferencePrompt.execute(f"A store window displaying {detail}.", "text", "anima", {})
    assert all(isinstance(out, ExecutionBlocker) and out.message is None for out in result.result)
    warning, = result.ui["reference_warnings"]
    assert "Prompt übersprungen" in warning and detail in warning and warning in caplog.text
    assert offline.call_count == 2
    ref._unload_ollama_model.assert_called_once()


@pytest.mark.parametrize("missing", ["prompt", "word_salad"])
def test_anima_missing_details_skip_only_incomplete_branch(offline, missing):
    scene = "A leather bag rests on a bench."
    fields = _notes(prompt=scene, word_salad=scene, left="", right="")
    fields[missing] = "A bag rests on a bench."
    offline.return_value = _response(fields)
    output = ref.OnekoOllamaReferencePrompt.execute(scene, "text", "anima", {}, output_mode="Beides")
    if missing == "prompt":
        assert isinstance(output.result[0], ExecutionBlocker)
        assert output.result[1:] == tuple(fields[k] for k in ref.REFINER_KEYS)
    else:
        assert output.result[0] == scene
        assert all(isinstance(out, ExecutionBlocker) for out in output.result[1:])
    assert len(output.ui["reference_warnings"]) == 1
    assert "leather" in output.ui["reference_warnings"][0]


def test_anima_missing_detail_does_not_hide_invalid_correction(offline):
    offline.side_effect = [_response({"prompt": "A shop window."}),
                           _response({"prompt": "solo, flowers, rain, shop, window, sky"})]
    with pytest.raises(RuntimeError, match="English sentences"):
        ref.OnekoOllamaReferencePrompt.execute("A leather bag in the window.", "text", "anima", {})
    ref._unload_ollama_model.assert_called_once()


def test_moss_reference_removes_redundant_introduction_from_both_outputs(offline):
    repeated = "A portrait of one woman. One woman wears a pink coat."
    expected = "A portrait. One woman wears a pink coat."
    offline.side_effect = [_response({**_notes(word_salad=repeated), "prompt": repeated})]
    result = ref.OnekoOllamaReferencePrompt.execute(
        "Eine Frau im rosa Mantel.", "text", "moss_image", {}, output_mode="Beides").result
    assert result[:2] == (expected, expected)


@pytest.mark.parametrize("profile", ["moss_image", "anima"])
def test_preprompt_checks_global_count_independently_of_position_details(offline, profile):
    correct = "Two people wait at the station."
    offline.side_effect = [_response(_notes(word_salad="Three people wait at the station.")),
                           _response(_notes(word_salad=correct))]
    result = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen am Bahnhof", "text", profile, {}, output_mode="Präprompt").result
    assert result[1] == correct
    assert offline.call_count == 2


@pytest.mark.parametrize("bad_branch", ["prompt", "notes"])
def test_moss_both_outputs_must_retain_lettering_independently(offline, bad_branch):
    scene = 'Two people wait beside a sign reading "Gleis 7".'
    good = _notes(prompt=scene, word_salad=scene, left="", right="")
    bad = dict(good)
    if bad_branch == "prompt":
        bad["prompt"] = scene.replace("Gleis", "Platform")
    else:
        bad["word_salad"] = "Two people wait."
        bad["top"] = scene  # Removed by the empty-region policy before validation.
    offline.side_effect = [_response(bad), _response(good)]
    result = ref.OnekoOllamaReferencePrompt.execute(
        'Zwei Personen am Schild "Gleis 7".', "text", "moss_image", {}, output_mode="Beides").result
    assert result[:2] == (scene, scene)
    assert offline.call_count == 2


def test_moss_regional_lettering_stays_in_its_assigned_note(offline):
    offline.return_value = _response(_notes(left='A sign reads "A_B".', right=""))
    result = ref.OnekoOllamaReferencePrompt.execute(
        'Two people at a station. A sign on the left reads "A_B".', "text", "moss_image", {},
        output_mode="Präprompt").result
    assert result[3] == 'A sign reads "A_B".'
    assert "A_B" not in result[1]
    assert offline.call_count == 1


def test_moss_wrong_lettering_stops_after_one_correction(offline):
    offline.return_value = _response({"prompt": 'A sign reads "GO".'})
    with pytest.raises(RuntimeError, match="Korrektur.*STOP"):
        ref.OnekoOllamaReferencePrompt.execute('A sign reads "STOP".', "text", "moss_image", {})
    assert offline.call_count == 2
    ref._unload_ollama_model.assert_called_once()


def test_moss_literal_is_not_a_length_instruction(offline):
    prompt = 'A brass sign hangs on the wall. It reads "One sentence".'
    offline.return_value = _response({"prompt": prompt})
    result = ref.OnekoOllamaReferencePrompt.execute(
        'A sign reads "One sentence".', "text", "moss_image", {}, detail_level="Kompakt").result
    assert result[0] == prompt
    schema = offline.call_args.args[1]["format"]["properties"]["prompt"]
    assert schema["maxLength"] == 360 + len('"One sentence"')


def test_anima_hybrid_preserves_requested_controls_and_leaves_prose_intact(offline):
    caption = 'An empty platform lies in the snow. The sign reads "Café_7".'
    notes = _notes(prompt="Anima: score_8_up, score_9, @invented, ink_wash\n" + caption,
                   word_salad=caption, style_anchor="@night owl, ink wash", left="", right="")
    offline.return_value = _response(notes)
    result = ref.OnekoOllamaReferencePrompt.execute(
        '@night_owl, score_7, empty platform with a sign reading "Café_7".',
        "text", "anima", {}, output_mode="Beides").result
    assert result[0] == "score_7, @night owl, ink wash\n" + caption
    assert result[1:] == tuple(notes[key] for key in ref.REFINER_KEYS)
    assert offline.call_count == 1


@pytest.mark.parametrize("caption", [
    "Above the river, rain falls.\nThe sky is dark.",
    "Two lights glow under the bridge.",
])
def test_anima_plain_caption_is_not_rewritten_as_tags(offline, caption):
    offline.return_value = _response({"prompt": caption})
    result = ref.OnekoOllamaReferencePrompt.execute("A river in the rain.", "text", "anima", {}).result
    assert result[0] == caption


@pytest.mark.parametrize("mode", ["Präprompt", "Beides"])
def test_one_synthesis_for_all_active_fields_and_combined_references(offline, mode):
    inputs = {}
    for i, (role, position) in enumerate([("Hintergrund", "Automatisch"), ("Person", "Rechts"), ("Person", "Links"),
                                           ("Kleidung", "Rechts"), ("Style", "Automatisch")], 1):
        inputs.update({f"image_{i}": image(i % 3), f"role_{i}": role, f"position_{i}": position})
    result = _notes()
    if mode == "Beides":
        result["prompt"] = "MOSS-Image: The two people exchange a letter."
    offline.side_effect = [
        _response({"details": "station", "source_only": ""}),
        _response({"face": "oval", "hair": "gray"}),
        _response({"face": "round", "hair": "red"}),
        _response({"details": "green coat", "source_only": ""}),
        _response({"medium": "Watercolor", "rendering": "wet on wet"}),
        _response(result),
    ]
    text = "Die Person aus Bild 2 steht links. Sie reicht der anderen einen Brief."
    out = ref.OnekoOllamaReferencePrompt.execute(text, "vision", "moss_image", inputs, seed=907,
                                                detail_level="Kompakt", output_mode=mode).result
    assert len(out) == 7
    assert tuple(result[k] for k in ref.REFINER_KEYS) == out[1:]
    if mode == "Beides":
        assert out[0] == "The two people exchange a letter."
    else:
        assert isinstance(out[0], ExecutionBlocker) and out[0].message is None
    assert offline.call_count == 6
    for call in offline.call_args_list[:-1]:
        assert len(call.args[1]["messages"][0]["images"]) == 1
    data = offline.call_args.args[1]
    assert data["options"]["seed"] == 907
    assert set(data["format"]["properties"]) == set(result)
    assert set(data["format"]["required"]) == set(result)
    assert data["format"]["properties"]["word_salad"]["maxLength"] == 480
    for name in ("left", "right", "style_anchor"):
        assert data["format"]["properties"][name]["minLength"] == 1
        assert data["format"]["properties"][name]["maxLength"] == 240
        assert "minLength" not in ref.RESPONSE_FIELDS["preprompt"][name]
    msg = data["messages"][-1]
    assert "images" not in msg and text in msg["content"]
    evidence, _ = json.JSONDecoder().raw_decode(msg["content"].split("observations:\n", 1)[1])
    assert [e.get("placement") for e in evidence] == [None, "right", "left", "right", None]
    assert evidence[4]["details"] == {"medium": "Watercolor", "rendering": "wet on wet"}
    assert "override conflicting position" in msg["content"]
    assert 'right person\'s clothes and accessories: "green coat"' in msg["content"]
    assert msg["content"].index(text) < msg["content"].index("Fixed right:")
    assert all(text not in call.args[1]["messages"][0]["content"] for call in offline.call_args_list[:-1])
    assert ref.NOTE_DETAIL["Kompakt"] in msg["content"]


@pytest.mark.parametrize("detail", ["Ausführlich", "Kompakt"])
def test_truncated_combined_output_reuses_observations_and_matches_notes(offline, detail):
    notes = _notes(top="clouds", bottom="platform")
    offline.side_effect = [
        _response({"source_only": "", "details": [{"seen_on": "tracks", "attribute": "low horizon"}]}),
        _response({"face": "oval", "hair": "red"}),
        {"done": True, "done_reason": "length", "prompt_eval_count": 856,
         "eval_count": 2600, "message": {"content": '{"prompt":"unfinished'}},
        _response(notes),
        _response({"prompt": "MOSS-Image: Two people exchange a letter."}),
    ]
    refs = {"image_1": image(1), "role_1": "Bildaufbau", "image_2": image(2), "role_2": "Person"}
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen am Bahnhof", "vision", "moss_image", refs, seed=907, context_length="32768",
        detail_level=detail, output_mode="Beides", fill_mode="Alle Felder ergänzen").result
    assert out == ("Two people exchange a letter.", *(notes[key] for key in ref.REFINER_KEYS))
    assert offline.call_count == 5
    combined, preprompt, prompt = [call.args[1] for call in offline.call_args_list[2:]]
    assert combined["format"]["required"] == list(ref.OUTPUT_KEYS)
    assert preprompt["format"]["required"] == list(ref.REFINER_KEYS)
    assert set(preprompt["format"]["properties"]) == set(ref.REFINER_KEYS)
    assert all(prop["minLength"] == 1 for prop in preprompt["format"]["properties"].values())
    assert prompt["format"]["required"] == ["prompt"]
    assert prompt["format"]["properties"]["prompt"] == combined["format"]["properties"]["prompt"]
    for payload in (preprompt, prompt):
        assert payload["options"]["seed"] == 908
        message = payload["messages"][-1]
        assert "images" not in message and "unfinished" not in message["content"]
        assert "low horizon" in message["content"] and "oval" in message["content"]
    assert all(value in prompt["messages"][-1]["content"] for value in notes.values())
    ref._unload_ollama_model.assert_called_once()


def test_split_after_truncated_repair_advances_from_failed_seed(offline):
    offline.side_effect = [
        _response({}), {"done_reason": "length"}, _response(_notes()), _response({"prompt": "A forest."}),
    ]
    ref.OnekoOllamaReferencePrompt.execute("Forest", "test", "moss_image", {}, output_mode="Beides", seed=41)
    assert [call.args[1]["options"]["seed"] for call in offline.call_args_list] == [41, 42, 43, 43]


@pytest.mark.parametrize("fill_mode", ref.FILL_MODES)
def test_truncated_preprompt_shortens_notes_without_repeating_vision(offline, fill_mode):
    refs = {"image_1": image(1), "role_1": "Person", "position_1": "Links"}
    notes = _notes(word_salad="One person at the station.", top="roof", bottom="platform", right="train")
    offline.side_effect = [
        _response({"face": "oval", "hair": "red"}),
        {"done_reason": "length", "prompt_eval_count": 900, "message": {"content": '{"left":"unfinished'}},
        _response(notes),
    ]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Eine Person am Bahnhof", "vision", "moss_image", refs, seed=121, context_length="32768",
        output_mode="Präprompt", fill_mode=fill_mode).result
    assert offline.call_count == 3
    _, first, retry = [call.args[1] for call in offline.call_args_list]
    assert retry["options"] == {**first["options"], "num_predict": 5200, "seed": 122}
    assert retry["messages"][-1]["content"].startswith(first["messages"][-1]["content"])
    assert "two short sentences" in retry["messages"][-1]["content"]
    assert "unfinished" not in retry["messages"][-1]["content"]
    assert "maxLength" not in first["format"]["properties"]["word_salad"]
    props = retry["format"]["properties"]
    assert props["word_salad"]["maxLength"] == 768
    assert props["left"]["minLength"] == 1 and props["left"]["maxLength"] == 320
    assert out[3] == notes["left"]
    if fill_mode == "Nur Vorgaben":
        assert props["right"]["enum"] == [""]
        assert out[4:] == ("", "", "")
    else:
        assert all(spec["minLength"] == 1 for spec in props.values())
        assert out[4:] == ("train", "roof", "platform")


def test_compact_notes_do_not_limit_requested_lettering(offline):
    caption = 'A sign reads "Museum".'
    offline.return_value = _response(_notes(word_salad=caption, left="", right=""))
    ref.OnekoOllamaReferencePrompt.execute(caption, "text", "moss_image", {}, output_mode="Präprompt",
                                          detail_level="Kompakt")
    props = offline.call_args.args[1]["format"]["properties"]
    assert "maxLength" not in props["word_salad"]
    assert props["left"]["enum"] == [""]


def test_compact_museum_output_uses_complete_sentence_at_json_limit(offline):
    summary = "Two adults visit a museum. Left, one points to an exhibit."
    complete = "Two adults visit a museum, the left visitor points and the right holds a brochure."
    notes = _notes(left="pointing", right="brochure", prompt=summary.ljust(359, "x") + ",",
                   word_salad=(complete + " The exhibit is ").ljust(480, "x"))
    offline.return_value = _response(notes)
    result = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen im Museum, links und rechts.", "test", "moss_image", {},
        detail_level="Kompakt", output_mode="Beides").result
    assert result[:2] == (complete, complete)
    assert result[3:5] == ("pointing", "brochure")


def test_compact_museum_prompt_preserves_the_two_regional_actions():
    fields = _notes(prompt="A museum visitor".ljust(360, "x"),
                    word_salad="Two adults visit a museum; both look at a sculpture.",
                    left="The visitor in orange points at the sculpture.",
                    right="The visitor in blue holds a brochure")
    ref._finish_compact_moss_notes(fields, 360)
    assert fields["prompt"] == (
        "Two adults visit a museum. On the left, the visitor in orange points at the sculpture. "
        "On the right, the visitor in blue holds a brochure.")


def test_truncated_combined_output_never_returns_incomplete_notes(offline):
    offline.side_effect = [
        {"done": True, "done_reason": "length"},
        _response(_notes()), _response(_notes()),
    ]
    with pytest.raises(RuntimeError, match="preprompt.*top"):
        ref.OnekoOllamaReferencePrompt.execute(
            "Bahnhof", "model", "anima", {}, output_mode="Beides", fill_mode="Alle Felder ergänzen")
    assert offline.call_count == 3
    ref._unload_ollama_model.assert_called_once()


@pytest.mark.parametrize("swap", [False, True])
def test_museum_scene_keeps_portraits_outfits_and_gestures_together(offline, swap):
    a, b = ("Rechts", "Links") if swap else ("Links", "Rechts")
    refs = {}
    for i, (role, side) in enumerate([("Pose", "Automatisch"), ("Person", b), ("Person", a),
                                      ("Kleidung", a), ("Kleidung", b)], 1):
        refs.update({f"image_{i}": image(i % 3), f"role_{i}": role, f"position_{i}": side})
    poses = {"right": "stands upright", "left": "leans forward",
             "gestures": [{"owner": "right", "gesture": "holds a brochure"},
                          {"owner": "left", "gesture": "points at the exhibit"}]}
    offline.side_effect = [
        _response(poses),
        _response({"face": "glasses", "hair": "gray"}),
        _response({"face": "freckles", "hair": "brown"}),
        _response({"details": "orange jacket", "source_only": ""}),
        _response({"details": "blue coat", "source_only": ""}),
        _response(_notes(word_salad="Two adults visit a museum.", left="pointing", right="standing")),
    ]
    ref.OnekoOllamaReferencePrompt.execute("Zwei Erwachsene im Museum.", "vision", "moss_image", refs,
                                          output_mode="Präprompt", seed=421)
    assert offline.call_count == 6
    pose_request = offline.call_args_list[0].args[1]
    assert pose_request["format"]["required"] == ["gestures", "left", "right"]
    assert "Museum" not in pose_request["messages"][0]["content"]
    text = offline.call_args.args[1]["messages"][-1]["content"]
    observations, _ = json.JSONDecoder().raw_decode(text.split("observations:\n", 1)[1])
    for location, hair, coat in [(a, "brown", "orange jacket"), (b, "gray", "blue coat")]:
        pos = ref.POSITIONS[location]
        group = {n["role"]: n["details"] for n in observations if n["placement"] == pos}
        assert group["person"]["hair"] == hair
        assert group["Kleidung"] == coat
        expected = "leans forward; points at the exhibit" if pos == "left" else "stands upright; holds a brochure"
        assert group["Pose"] == [expected]
        assert f"Identity at {pos}" in text
    assert "style_anchor" in offline.call_args.args[1]["format"]["properties"]


def test_shared_pose_respects_fixed_override_and_empty_regions(offline):
    frames = [("image_1", "Pose", image(0), None), ("image_2", "Person", image(1), "bottom"),
              ("image_3", "Person", image(2), "top"), ("image_4", "Pose", image(0), "top")]
    offline.side_effect = [
        _response({"left": "incorrect axis", "right": ""}),
        _response({"gestures": [], "top": "waves", "bottom": ""}),
        _response({"face": "round", "hair": "brown"}),
        _response({"face": "oval", "hair": "white"}),
        _response({"source_only": "", "details": [{"seen_on": "hands", "attribute": "folded arms"}]}),
    ]
    notes = ref._observe_scene(frames, "", ref.DEFAULT_OLLAMA_URL, "vision", {})
    assert offline.call_count == 5
    assert offline.call_args_list[0].args[1]["format"]["required"] == ["gestures", "top", "bottom"]
    assert [(n["placement"], n["details"]) for n in notes if n["role"] == "Pose"] == [
        ("top", ["folded arms"])]
    assert ref._note_requirements("", notes, "Nur Vorgaben") == (("top", "bottom"), ("left", "right"))


def test_unknown_gesture_owner_retries_instead_of_guessing(offline):
    offline.side_effect = [
        _response({"left": "standing", "right": "sitting",
                   "gestures": [{"owner": "center", "gesture": "holds the map"}]}),
        _response({"left": "standing", "right": "sitting",
                   "gestures": [{"owner": "right", "gesture": "holds the map"}]}),
    ]
    note = ref._observe_reference("image_1", "Pose", image(0), "", ref.DEFAULT_OLLAMA_URL, "vision",
                                  {"seed": 421}, pose_positions=("left", "right"))
    assert note["details"] == {"left": "standing", "right": "sitting; holds the map"}
    assert offline.call_count == 2
    assert "owner" in offline.call_args.args[1]["messages"][0]["content"]


def test_pose_gestures_keep_their_owners_on_different_levels():
    pose = {"top": "sitting", "bottom": "standing", "gestures": [
        {"owner": "bottom", "gesture": "waves up"},
        {"owner": "top", "gesture": "holds a book"},
        {"owner": "bottom", "gesture": "waves up"},
    ]}
    stances, gestures = ref._read_poses(pose, ("top", "bottom"))
    assert stances == {"top": "sitting", "bottom": "standing"}
    assert gestures == {"waves up": ["bottom"], "holds a book": ["top"]}


@pytest.mark.parametrize("confirmation, expected", [
    (_response({"action_0": "left"}), {"left": "leaning; pointing", "right": "standing"}),
    (_response({"action_0": "unclear"}), {"left": "leaning", "right": "standing"}),
    ({"done_reason": "length"}, {"left": "leaning", "right": "standing"}),
])
def test_duplicate_action_triggers_one_owner_check(offline, confirmation, expected):
    observed = {"left": "leaning", "right": "standing", "gestures": [
        {"owner": "left", "gesture": "[ ]"}, {"owner": "left", "gesture": "Pointing"},
        {"owner": "right", "gesture": "pointing."}]}
    offline.side_effect = [_response(observed), confirmation]
    note = ref._observe_reference("image_1", "Pose", image(0), "", ref.DEFAULT_OLLAMA_URL, "vision",
                                  {"seed": 421}, pose_positions=("left", "right"))
    assert note["details"] == expected
    first, check = [c.args[1] for c in offline.call_args_list]
    assert check["messages"][0]["images"] == first["messages"][0]["images"]
    assert check["options"]["seed"] == 421
    assert check["format"]["required"] == ["action_0"]


def test_center_pose_and_clothes_share_their_subject_without_moving_other_figures():
    rules = ref._placement_instructions([
        {"role": "person", "placement": "center", "image": "image_1"},
        {"role": "person", "placement": "right", "image": "image_2"},
        {"role": "Pose", "placement": "center", "image": "image_3", "details": ["kneeling"]},
        {"role": "Kleidung", "placement": "center", "image": "image_4", "details": "blue jacket"},
    ])
    assert "center person's pose" in rules and "center person's clothes" in rules
    assert "right person's clothes" not in rules
    assert "Fixed right: image_2" in rules


@pytest.mark.parametrize("profile", ["pony_v6", "illustrious"])
def test_tag_profiles_include_spatial_evidence_in_global_text(offline, profile):
    result = _notes(top="white clouds", bottom="a pair of boots")
    offline.return_value = _response(result)
    out = ref.OnekoOllamaReferencePrompt.execute("Brief", "model", profile, {}, output_mode="Präprompt",
                                                fill_mode="Alle Felder ergänzen").result
    message = offline.call_args.args[1]["messages"][-1]["content"]
    assert "upper background" in message and "foreground, surface or shadows" in message
    for key in ref.SPATIAL_INPUT_KEYS:
        assert result[key] in out[1]
    assert out[2:] == tuple(result[k] for k in ref.REFINER_KEYS[1:])


@pytest.mark.parametrize("bad", [
    {"word_salad": "incomplete"}, _notes(left=22), _notes(word_salad=" "), _notes(extra="unwanted"),
    _notes(top="none", bottom="sand"), _notes(top="clouds", bottom=""),
])
def test_bad_notes_are_corrected_once_and_do_not_repeat_image_analysis(offline, bad):
    repaired = _notes(top="sky", bottom="grass")
    offline.side_effect = [_response({"face": "oval", "hair": "red"}), _response(bad), _response(repaired)]
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen", "test", "moss_image", {"image_1": image(1), "role_1": "Person", "position_1": "Links"},
        output_mode="Präprompt", fill_mode="Alle Felder ergänzen").result
    assert out[1:] == tuple(repaired[k] for k in ref.REFINER_KEYS)
    assert offline.call_count == 3
    assert "Correct the previous error" in offline.call_args.args[1]["messages"][-1]["content"]


def test_empty_assigned_position_is_an_error_after_one_correction(offline):
    offline.side_effect = [_response({"face": "oval", "hair": "red"}), _response(_notes(left="")), _response(_notes(left=""))]
    with pytest.raises(RuntimeError, match="Korrektur.*left"):
        ref.OnekoOllamaReferencePrompt.execute(
            "Zwei Personen", "model", "moss_image", {"image_1": image(1), "role_1": "Person", "position_1": "Links"},
            output_mode="Präprompt")
    assert offline.call_count == 3
    ref._unload_ollama_model.assert_called_once()


def test_unassigned_regions_stay_empty_even_when_the_model_fills_the_frame(offline):
    offline.return_value = _response(_notes(top="Invented upper wall", bottom="Invented floor"))
    out = ref.OnekoOllamaReferencePrompt.execute(
        "Zwei Personen, eine links, eine rechts, vor einer Mauer.", "test", "moss_image", {},
        output_mode="Präprompt").result
    assert out[3:5] == ("red hair", "short gray hair, green coat")
    assert out[5:] == ("", "")
    properties = offline.call_args.args[1]["format"]["properties"]
    assert properties["top"]["enum"] == properties["bottom"]["enum"] == [""]
    assert "enum" not in properties["right"]
    assert "enum" not in ref.RESPONSE_FIELDS["preprompt"]["top"]


def test_automatic_scene_legacy_positions_and_fill_policy():
    notes = [
        {"role": "Kleidung", "placement": "right"},
        {"role": "Hintergrund", "details": "brick texture extending to the bottom"},
        {"role": "Szene", "details": "a white balloon floating overhead"},
        {"role": "Baum auf der linken Seite"},
        {"role": "Style", "details": ["ink"]},
    ]
    assert ref._note_requirements("", notes, "Nur Vorgaben") == (("style_anchor", "right"), ("bottom",))
    assert ref._note_requirements("Am unteren Rand Gras", notes, "Nur Vorgaben")[1] == ()
    assert ref._note_requirements("", [], "Alle Felder ergänzen") == (ref.REFINER_KEYS, ())
    assert ref._note_requirements("Ein Tisch in der Mitte.", [], "Nur Vorgaben")[1] == ref.SPATIAL_INPUT_KEYS


def test_explicit_swatch_position_wins_over_legacy_role(offline):
    note = ref._observe_reference("image_2", "Farbe des Kreises links", image(0), "",
                                  ref.DEFAULT_OLLAMA_URL, ref.DEFAULT_MODEL, {}, "bottom")
    assert note["placement"] == "bottom" and "#FF0000" in note["details"][0]
    offline.assert_not_called()


def test_refiner_example_connects_all_six_strings_and_previews():
    filename = Path(__file__).resolve().parents[1] / "examples" / "oneko_ollama_reference_refiner.json"
    graph = json.loads(filename.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in graph["nodes"]}
    source = next(n for n in nodes.values() if n["type"] == "OnekoOllamaReferencePrompt")
    target = next(n for n in nodes.values() if n["type"] == "OnekoOllamaPromptRefiner")
    assert source["widgets_values_named"]["output_mode"] == "Beides"
    for node in (source, target):
        assert node["widgets_values_named"]["target_profile"] == "moss_image"
        assert node["widgets_values"] == list(node["widgets_values_named"].values())
    attached = []
    for link, start, output, end, socket, kind in graph["links"]:
        origin = nodes[start]["outputs"][output]
        dest = nodes[end]["inputs"][socket]
        assert link in origin["links"] and dest["link"] == link
        if end == target["id"]:
            assert start == source["id"] and kind == "STRING"
            assert origin["name"] == dest["name"] == ref.OUTPUT_KEYS[output]
            attached.append(dest["name"])
    assert tuple(attached) == ref.REFINER_KEYS
