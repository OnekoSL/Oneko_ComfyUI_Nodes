import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import comfy.sampler_helpers
import comfy.samplers
from comfy_api.latest import _io
from comfy.text_encoders.anima import AnimaTokenizer
from comfy.text_encoders.krea2 import Krea2Tokenizer
from comfy.text_encoders.moss_image import MOSSImageTokenizer
from comfy_execution.graph_utils import ExecutionBlocker
from Oneko_ComfyUI_Nodes.nodes import ollama_reference_prompt as reference
from Oneko_ComfyUI_Nodes.nodes import ollama_regional_sculpt as sculpt
from Oneko_ComfyUI_Nodes.nodes.clip_sculpt_text_encode import OnekoCLIPSculptTextEncode
from Oneko_ComfyUI_Nodes.nodes.conditioning_context import CONDITIONING_CONTEXT_KEY, conditioning_fingerprint
from Oneko_ComfyUI_Nodes.nodes.conditioning_tools import OnekoConditioningAdjust
from Oneko_ComfyUI_Nodes.nodes.ollama_regional_conditioning import OnekoOllamaRegionalConditioning as Regional


class RecordingClip:
    """Use the installed tokenizers and stand in only for the large encoder weights."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.encoded = []

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)

    def encode_from_tokens_scheduled(self, tokens):
        self.encoded.append(tokens)
        metadata = {}
        if "t5xxl" in tokens:
            ids, weights = zip(*tokens["t5xxl"][0])
            metadata = {"t5xxl_ids": torch.tensor(ids), "t5xxl_weights": torch.tensor(weights)}
        n = len(next(iter(tokens.values()))[0])
        return [[torch.full((1, n, 8), float(len(self.encoded))), metadata]]


@pytest.fixture(scope="module")
def tokenizers():
    return {"anima": AnimaTokenizer(), "krea2": Krea2Tokenizer(), "moss_image": MOSSImageTokenizer()}


def external(clip, **options):
    kwargs = dict(scene_prompt="A city park with two trees.", region_1_prompt="Pink blossoms",
                  region_2_prompt="Golden leaves", negative_prompt="fog", width=64, height=32)
    return Regional.execute(clip, "", "unused", {}, **{**kwargs, **options})


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
@pytest.mark.parametrize("orientation, keys", [("Links / Rechts", ("left", "right")),
                                                ("Oben / Unten", ("top", "bottom"))])
def test_ollama_scene_profile_masks_and_metadata(monkeypatch, tokenizers, profile, orientation, keys):
    clip = RecordingClip(tokenizers[profile])
    fields = dict(prompt="A forest glade.", word_salad="Trees.", style_anchor="Watercolor.",
                  left="A pine tree.", right="A birch.", top="Blue sky.", bottom="A stream.")
    if profile == "anima":
        fields["prompt"] = "forest, trees\nA forest glade."
    calls = []

    def respond(url, payload, timeout):
        calls.append(payload)
        return {"done": True, "message": {"content": json.dumps(fields)}}

    unload = Mock()
    monkeypatch.setattr(reference, "_post_chat", respond)
    monkeypatch.setattr(reference, "_unload_ollama_model", unload)
    out = Regional.execute(clip, "Wald", "model", {}, orientation=orientation, width=64, height=32,
                           split=0.25, feather=0, strength_1=0.4, strength_2=1.5, start_percent=0.1,
                           end_percent=0.65, seed=82, temperature=0.42)
    positive, negative, m1, m2, prompt, a, b, report = out.result
    assert len(calls) == 1
    assert calls[0]["options"]["seed"] == 82 and calls[0]["options"]["temperature"] == 0.42
    assert reference.PROFILE_STYLE[profile] in calls[0]["messages"][-1]["content"]
    unload.assert_called_once_with(reference.DEFAULT_OLLAMA_URL, "model")
    assert (a, b) == tuple(fields[k] for k in keys)
    assert prompt and report.startswith(profile) and out.ui["reference_warnings"] == []
    assert len(positive) == 3 and len(negative) == 1
    assert "mask" not in positive[0][1] and "mask" not in negative[0][1]
    assert m1.shape == m2.shape == (1, 32, 64)
    assert torch.all(m1 + m2 == 1) and m1.sum() == 512
    assert torch.all(m1[:, :, :16] == 1) if keys[0] == "left" else torch.all(m1[:, :8, :] == 1)
    for (_, meta), mask, strength in zip(positive[1:], (m1, m2), (0.4, 1.5)):
        assert meta["mask"] is mask and not meta["set_area_to_bounds"]
        assert meta["mask_strength"] == strength
        assert (meta["start_percent"], meta["end_percent"]) == (0.1, 0.65)
    if profile == "anima":
        for (_, meta), source in zip([positive[0], negative[0], *positive[1:]], clip.encoded):
            assert meta["t5xxl_ids"].tolist() == [t[0] for t in source["t5xxl"][0]]
            assert meta["t5xxl_weights"].tolist() == [t[1] for t in source["t5xxl"][0]]
    if profile == "moss_image":
        for tensor, meta in positive + negative:
            ctx = meta[CONDITIONING_CONTEXT_KEY]
            assert ctx["source_fingerprint"] == conditioning_fingerprint(tensor)
            assert ctx["token_count"] == tensor.shape[1]
        adjusted, _ = OnekoConditioningAdjust().adjust(positive, "literal_detail", 0.6, True, True)
        assert torch.equal(adjusted[2][1]["mask"], m2)


@pytest.mark.parametrize("orientation, positions", [("Links / Rechts", ["left", "right"]),
                                                     ("Oben / Unten", ["top", "bottom"])])
def test_two_image_roles_reach_ollama_and_stay_assigned(monkeypatch, tokenizers, orientation, positions):
    fields = dict(prompt="Red and blue tiles.", word_salad="Two tiles.", style_anchor="Flat.",
                  left="Red tile.", right="Blue tile.", top="Red tile above.", bottom="Blue tile below.")
    calls = []

    def respond(url, payload, timeout):
        message = payload["messages"][-1]
        calls.append(message)
        reply = fields
        if "images" in message:
            reply = {"details": "red" if len(calls) == 1 else "blue", "source_only": ""}
        return {"done": True, "message": {"content": json.dumps(reply)}}

    monkeypatch.setattr(reference, "_post_chat", respond)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    options = Regional.INPUT_TYPES()["required"]["references"][1]["options"]
    defaults = next(o for o in options if o["key"] == "2 Bilder")["inputs"]["optional"]
    refs = {name: spec[1]["default"] for name, spec in defaults.items() if not name.startswith("image_")}
    assert refs["role_1"] == refs["role_2"] == "Motiv"
    refs.update(image_1=torch.rand(1, 8, 8, 3), image_2=torch.rand(1, 8, 8, 3))
    out = Regional.execute(RecordingClip(tokenizers["moss_image"]), "Fliesen", "vision", refs,
                           orientation=orientation, width=32, height=32)
    assert [len(c.get("images", [])) for c in calls] == [1, 1, 0]
    observations, _ = json.JSONDecoder().raw_decode(calls[-1]["content"].split("observations:\n", 1)[1])
    assert [o["placement"] for o in observations] == positions
    assert out.result[5:7] == tuple(fields[pos] for pos in positions)
    assert (refs["position_1"], refs["position_2"]) == ("Region 1", "Region 2")


def test_swatch_annotations_do_not_become_lettering(monkeypatch, tokenizers):
    fields = dict(prompt="Red (#E5232A) and blue.", left="A red boat (exact sRGB #E5232A).",
                  right="A blue boat (#184ED8) with a flag.", word_salad="", style_anchor="", top="", bottom="")
    result = reference.io.NodeOutput(*(fields[key] for key in reference.OUTPUT_KEYS), ui={"reference_warnings": []})
    monkeypatch.setattr(reference.OnekoOllamaReferencePrompt, "execute", Mock(return_value=result))
    clip = RecordingClip(tokenizers["krea2"])
    out = Regional.execute(clip, "Flagge mit (#184ed8)", "vision", {"role_1": "Farbpalette"}, width=32, height=32)
    assert out.result[4:7] == ("Red and blue.", "A red boat.", fields["right"])
    assert clip.encoded[2] == clip.tokenize("A red boat.")
    assert external(clip, region_1_prompt=fields["left"]).result[5] == fields["left"]


def test_external_prompts_skip_ollama_and_feather_is_complementary(monkeypatch, tokenizers):
    call = Mock(side_effect=AssertionError("Ollama execution"))
    monkeypatch.setattr(reference.OnekoOllamaReferencePrompt, "execute", call)
    clip = RecordingClip(tokenizers["krea2"])
    out = external(clip, feather=0.25)
    first, second = out.result[2:4]
    torch.testing.assert_close(first + second, torch.ones_like(first))
    assert torch.all(first[..., :24] == 1) and torch.all(second[..., 40:] == 1)
    assert torch.all(torch.diff(first[..., 24:40]) < 0)
    assert clip.encoded[1] == clip.tokenize("fog")
    assert "Externe Texte" in out.result[-1]
    call.assert_not_called()


@pytest.mark.parametrize("name", ["mask_1", "mask_2"])
def test_single_mask_is_resized_without_mutation_and_complemented(tokenizers, name):
    source = torch.full((4, 6), 0.25)
    a, b = external(RecordingClip(tokenizers["anima"]), **{name: source}).result[2:4]
    assert a.shape == b.shape == (1, 32, 64)
    assert torch.allclose(a, torch.full_like(a, 0.25 if name == "mask_1" else 0.75))
    assert torch.allclose(a + b, torch.ones_like(a)) and torch.all(source == 0.25)


def test_two_masks_preserve_gaps_overlaps_and_base(tokenizers):
    a, b = torch.zeros(1, 32, 64), torch.zeros(1, 32, 64)
    a[..., :28], b[..., 20:48] = 1, 1
    pos, _, m1, m2, *_ = external(RecordingClip(tokenizers["moss_image"]), mask_1=a, mask_2=b).result
    assert torch.equal(m1, a) and torch.equal(m2, b)
    assert "mask" not in pos[0][1] and "start_percent" not in pos[0][1]


@pytest.mark.parametrize("profile,dims", [("anima", (16, 1, 8, 16)), ("krea2", (16, 1, 8, 16)),
                                          ("moss_image", (128, 4, 8))])
def test_native_sampler_resolves_masks_and_window(profile, dims, tokenizers):
    positive = external(RecordingClip(tokenizers[profile]), start_percent=0.2, end_percent=0.7,
                        strength_1=0.5, feather=0).result[0]
    cond = comfy.sampler_helpers.convert_cond(positive)
    comfy.samplers.resolve_areas_and_cond_masks_multidim(cond, dims[1:], torch.device("cpu"))
    sampling = Mock()
    sampling.model_sampling.percent_to_sigma.side_effect = lambda pct: 1 - pct
    comfy.samplers.calculate_start_end_timesteps(sampling, cond)
    x = torch.zeros(1, *dims)
    for sigma, count in [(0.9, 1), (0.5, 3), (0.1, 1)]:
        active = [comfy.samplers.get_area_and_mult(c, x, torch.tensor([sigma])) for c in cond]
        assert len([a for a in active if a is not None]) == count
        if count == 3:
            assert active[1].area is None and active[1].mult.shape == x.shape
            assert torch.all(active[1].mult[..., :dims[-1] // 2] == 0.5)
            assert torch.all(active[2].mult[..., dims[-1] // 2:] == 1)


def test_inactive_or_missing_regions_do_not_reencode_global(tokenizers):
    clip = RecordingClip(tokenizers["moss_image"])
    out = external(clip, strength_1=0, region_2_prompt="")
    assert len(out.result[0]) == 1 and len(clip.encoded) == 2
    assert "Region 2" in out.ui["reference_warnings"][0]
    out = external(clip, start_percent=0.4, end_percent=0.4)
    assert len(out.result[0]) == 1 and len(clip.encoded) == 4
    with pytest.raises(ValueError, match="Regionen ab"):
        external(clip, start_percent=0.7, end_percent=0.5)
    with pytest.raises(ValueError, match="scene_prompt"):
        external(clip, region_2_prompt=None)
    with pytest.raises(ValueError, match="CLIP"):
        external(Mock(tokenize=lambda _: {"clip_l": []}))


def test_incomplete_anima_output_is_actionable(monkeypatch, tokenizers):
    out = reference.io.NodeOutput(ExecutionBlocker(None), *(["entry"] * 6),
                                  ui={"reference_warnings": ["Fehlende Details"]})
    monkeypatch.setattr(reference.OnekoOllamaReferencePrompt, "execute", Mock(return_value=out))
    with pytest.raises(ValueError, match="Fehlende Details"):
        Regional.execute(RecordingClip(tokenizers["anima"]), "Szene", "vision", {})


@pytest.mark.parametrize("profile,dims", [("anima", (16, 1, 8, 16)), ("krea2", (16, 1, 8, 16)),
                                          ("moss_image", (128, 4, 8))])
def test_pair_matches_four_mask_workflow_in_native_sampler(tokenizers, profile, dims):
    clip = RecordingClip(tokenizers[profile])
    masks = [torch.full((1, 32, 64), value) for value in (0.25, 0.50, 0.75, 1.0)]
    out = external(clip, regional_mode="Zwei Motive", mask_1=masks[0], mask_2=masks[1],
                   detail_mask_1=masks[2], detail_mask_2=masks[3],
                   detail_1_prompt="Glasses.", detail_2_prompt="Hair clip.")
    pos, neg, a, b, _, first, second, report = out.result
    assert len(clip.encoded) == 6 and len(pos) == 13 and len(neg) == 1
    assert "mask" not in neg[0][1] and "start_percent" not in pos[0][1]
    assert torch.equal(a, masks[0]) and torch.equal(b, masks[1])
    assert (first, second) == ("Pink blossoms", "Golden leaves")
    assert "Detail 1\nGlasses." in report and "Detail 2\nHair clip." in report
    assert "0.75 / 0.4 / 0.75" in report
    for i, mask in enumerate(masks):
        windows = pos[1 + i * 3:4 + i * 3]
        assert all(t is windows[0][0] and torch.equal(meta["mask"], mask) for t, meta in windows)
        if profile == "moss_image":
            assert all(CONDITIONING_CONTEXT_KEY in meta for _, meta in windows)
        if profile == "anima":
            assert all("t5xxl_ids" in meta for _, meta in windows)
    cond = comfy.sampler_helpers.convert_cond(pos)
    comfy.samplers.resolve_areas_and_cond_masks_multidim(cond, dims[1:], torch.device("cpu"))
    sampling = Mock()
    sampling.model_sampling.percent_to_sigma.side_effect = lambda pct: 1 - pct
    comfy.samplers.calculate_start_end_timesteps(sampling, cond)
    for sigma, strength in [(1., 0.75), (0.7, 0.4), (0.5, 0.4), (0.3, 0.4), (0.1, 0.75)]:
        active = [comfy.samplers.get_area_and_mult(c, torch.zeros(1, *dims), torch.tensor([sigma])) for c in cond]
        active = [a for a in active if a is not None]
        assert len(active) == 5
        for item, mask in zip(active[1:], masks):
            assert torch.allclose(item.mult, mask[0, 0, 0] * strength)


def test_curve_scales_each_subject_and_clips_existing_schedule(tokenizers):
    clip = RecordingClip(tokenizers["krea2"])
    out = external(clip, strength_curve="Drei Stufen", start_percent=0.1, end_percent=0.6,
                   strength_1=0, strength_2=2, detail_1_prompt="Off.", detail_2_prompt="On.",
                   detail_mask_1=torch.ones(5, 6), detail_mask_2=torch.full((5, 6), 0.25))
    pos = out.result[0]
    assert len(clip.encoded) == 4 and len(pos) == 7
    for entries in [pos[1:4], pos[4:]]:
        assert [m["mask_strength"] for _, m in entries] == [1.5, 0.8, 1.5]
        assert entries[0][1]["start_percent"] == 0.1 and entries[2][1]["end_percent"] == 0.6
        assert entries[1][1]["start_percent"] == pytest.approx(0.25)
        assert entries[1][1]["end_percent"] == pytest.approx(0.45)
    assert pos[4][1]["mask"].shape == (1, 32, 64)
    assert torch.all(pos[4][1]["mask"] == 0.25)
    meta = {"start_percent": 0.36, "end_percent": 0.55}
    clip.encode_from_tokens_scheduled = Mock(return_value=[[torch.ones(1, 2, 8), meta]])
    pos = external(clip, regional_mode="Zwei Motive", strength_2=0).result[0]
    assert len(pos) == 2 and pos[1][1]["mask_strength"] == 0.4
    assert (pos[1][1]["start_percent"], pos[1][1]["end_percent"]) == (0.36, 0.55)
    assert meta == {"start_percent": 0.36, "end_percent": 0.55}


@pytest.mark.parametrize("local_colors", [False, True])
def test_pair_shared_pose_and_local_details(monkeypatch, tokenizers, local_colors):
    calls = []

    def respond(url, payload, timeout):
        calls.append(payload)
        if "images" in payload["messages"][-1]:
            data = {"source_only": "", "details": "They embrace."}
        else:
            data = dict(scene="Two adults embrace.", garment_1="long-sleeved shirt", garment_2="red jacket",
                        colors_1="Blue and white", colors_2="red", pattern_1="stripes", pattern_2="solid",
                        body_1="One wears glasses and a striped blue and white shirt.", body_2="The other wears a jacket.",
                        head_1="Glasses.", head_2="Gold hair clip.")
        return {"message": {"content": json.dumps(data)}}

    monkeypatch.setattr(reference, "_post_chat", respond)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    unload = Mock()
    monkeypatch.setattr(reference, "_unload_ollama_model", unload)
    refs = {"image_1": torch.rand(1, 8, 8, 3), "role_1": "Pose", "position_1": "Automatisch"}
    mode = "Zwei Motive · Farben nur regional" if local_colors else "Zwei Motive"
    out = Regional.execute(RecordingClip(tokenizers["moss_image"]), "Zwei Personen", "vision", refs,
                           regional_mode=mode, seed=82, strength_curve="Konstant", orientation="Oben / Unten",
                           detail_mask_2=torch.ones(8, 8), width=64, height=32)
    assert len(calls) == 2 and all(c["options"]["seed"] == 82 for c in calls)
    assert "interaction" in calls[0]["messages"][-1]["content"]
    assert "They embrace." in calls[1]["messages"][-1]["content"]
    assert "viewer's top" in calls[1]["messages"][0]["content"]
    assert "viewer's bottom" in calls[1]["messages"][0]["content"]
    assert ("Blue, white, red." in out.result[4]) is not local_colors
    assert "One wears a long-sleeved striped shirt and the other wears a jacket." in out.result[4]
    assert "One wears glasses but no hair clip. The other wears a hair clip but no glasses." in out.result[4]
    assert "Only one outfit has stripes." in out.result[4]
    assert out.result[5:7] == ("One wears a striped blue and white shirt. Glasses.",
                               "The other wears a jacket. The jacket is solid red.")
    assert "Detail 2\nGold hair clip." in out.result[7] and len(out.result[0]) == 4
    unload.assert_called_once_with(reference.DEFAULT_OLLAMA_URL, "vision")


def test_pair_keeps_similarity_in_the_shared_caption(monkeypatch, tokenizers):
    reply = {key: "" for key in reference.RESPONSE_FIELDS["regional"]}
    reply.update(scene="Two fast identical adult sisters embrace.", body_1="A striped shirt.", body_2="A cardigan.")
    post = Mock(return_value={"message": {"content": json.dumps(reply)}})
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    out = Regional.execute(RecordingClip(tokenizers["anima"]), "Zwei fast identische erwachsene Schwestern.",
                           "model", {}, regional_mode="Zwei Motive", width=64, height=32)
    assert "Translate fast identisch as nearly identical." in post.call_args.args[1]["messages"][-1]["content"]
    assert out.result[4:7] == ("Two nearly identical adult sisters embrace.", "A striped shirt.", "A cardigan.")


def test_pair_rejects_missing_subject_and_releases_model(monkeypatch, tokenizers):
    unload = Mock()
    monkeypatch.setattr(reference, "_unload_ollama_model", unload)
    reply = {key: "" for key in reference.RESPONSE_FIELDS["regional"]}
    reply.update(scene="Two trees.", body_1="Linden tree.")
    monkeypatch.setattr(reference, "_post_chat", Mock(return_value={"message": {"content": json.dumps(reply)}}))
    with pytest.raises(RuntimeError, match="body_2"):
        Regional.execute(RecordingClip(tokenizers["anima"]), "Wald", "model", {}, regional_mode="Zwei Motive")
    unload.assert_called_once_with(reference.DEFAULT_OLLAMA_URL, "model")


def test_qwen_pair_uses_raw_vision_and_preserves_shared_items(monkeypatch, tokenizers):
    calls = []

    def respond(url, payload, timeout):
        assert url.endswith("/api/generate") and payload["raw"] and "messages" not in payload
        calls.append(payload)
        if "images" in payload:
            data = {"source_only": "", "details": "They embrace."}
        else:
            data = {key: "" for key in reference.RESPONSE_FIELDS["regional"]}
            data.update(scene="They embrace.", body_1="One wears glasses and a striped shirt.",
                        body_2="The other wears a jacket.", head_2="Round glasses.")
        return {"response": json.dumps(data)}

    monkeypatch.setattr(reference, "_post_chat", respond)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    refs = {"image_1": torch.rand(1, 8, 8, 3), "role_1": "Pose"}
    result = Regional.execute(RecordingClip(tokenizers["krea2"]), "Paar", "qwen3-vl:4b", refs,
                              regional_mode="Zwei Motive", width=64, height=32, detail_mask_1=torch.ones(8, 8))
    assert "[img-0]" in calls[0]["prompt"] and len(calls[0]["images"]) == 1
    assert "They embrace." in calls[1]["prompt"] and "[img-0]" not in calls[1]["prompt"]
    assert result.result[4] == "They embrace."
    assert result.result[5] == "One wears a striped shirt."
    assert "Detail 1\nOne wears glasses." in result.result[-1]
    assert result.result[6].endswith("Round glasses.")


def test_detail_overrides_and_empty_mask_do_not_change_external_scene(tokenizers):
    out = external(RecordingClip(tokenizers["anima"]), regional_mode="Zwei Motive · Farben nur regional",
                   scene_prompt="Red and blue.", detail_1_prompt="Blue (#1111FF).", detail_mask_2=torch.ones(6, 8))
    assert out.result[4:7] == ("Red and blue.", "Pink blossoms Blue (#1111FF).", "Golden leaves")
    assert len(out.result[0]) == 7
    assert "Detailmaske 2" in out.ui["reference_warnings"][0]


def test_style_widgets_are_optional_and_appended_in_both_schemas(monkeypatch):
    monkeypatch.setattr(reference, "_ollama_model_names", lambda: [])
    for node in (Regional, reference.OnekoOllamaReferencePrompt):
        opts = node.INPUT_TYPES()["optional"]
        keys = ["style_medium", "style_technique", "style_ornaments", "style_shape_language"]
        tail = keys + (["sculpt", "target_profile", "protect_expression"] if node is Regional else [])
        assert list(opts)[-len(tail):] == tail
        assert [opts[key][1]["default"] for key in keys] == [True, True, False, False]
    assert Regional.INPUT_TYPES()["optional"]["protect_expression"][1]["default"] is True


def test_sculpt_is_optional_and_dynamic_with_two_distinct_defaults():
    schema = Regional.INPUT_TYPES()
    options = schema["optional"]["sculpt"][1]["options"]
    assert [o["key"] for o in options] == ["Aus", sculpt.PERSONAL, "Manuell"]
    live = {"references": "2 Bilder", "references.role_1": "Style", "sculpt": "Manuell",
            "sculpt.positive_enabled": False, "sculpt.negative_intensity": 2.25}
    fields, _, dynamic = _io.get_finalized_class_inputs(schema, live)
    defaults = {k[7:]: v[1]["default"] for k, v in fields["optional"].items() if k.startswith("sculpt.")}
    assert defaults == dict(positive_enabled=True, positive_target="Kleidung und Accessoires",
                            positive_intensity=3., positive_method="backward", positive_normalization="mean * attention",
                            negative_enabled=True, negative_intensity=1., negative_method="forward",
                            negative_normalization="mean", top_k=64)
    nested = _io.build_nested_inputs(live, dynamic)
    assert nested["references"]["role_1"] == "Style"
    assert nested["sculpt"]["positive_enabled"] is False
    assert nested["sculpt"]["negative_intensity"] == 2.25
    assert nested["sculpt"]["sculpt"] == "Manuell"


@pytest.fixture(scope="module")
def table():
    return SimpleNamespace(weight=torch.randn(249000, 8, generator=torch.Generator().manual_seed(7)))


def sculpt_clip(tokenizers, table, profile="anima"):
    clip = RecordingClip(tokenizers[profile])
    stream = next(key for key in clip.tokenize("") if key.startswith("qwen"))
    model = SimpleNamespace(special_tokens={"pad": 248044 if profile == "moss_image" else 151643},
                            transformer=SimpleNamespace(get_input_embeddings=lambda: table))
    clip.cond_stage_model = SimpleNamespace(**{stream: model})
    clip.stream = stream
    return clip


def changed_words(clip, position, source):
    original = clip.tokenize(source)
    result = clip.encoded[position]
    stream = clip.stream
    assert result.get("t5xxl") == original.get("t5xxl")
    assert len(result[stream][0]) == len(original[stream][0])
    edited = []
    for (before, w1), (after, w2) in zip(original[stream][0], result[stream][0]):
        assert w1 == w2
        if torch.is_tensor(after):
            assert torch.isfinite(after).all()
            edited.append(before)
        else:
            assert before == after
    return getattr(clip.tokenizer, stream).tokenizer.decode(edited).strip()


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
def test_sculpt_preset_only_changes_worn_items_and_matches_negative_encoder(tokenizers, table, profile):
    clip = sculpt_clip(tokenizers, table, profile)
    scene = "Two sisters wearing glasses embrace in blue light."
    left = ("The sister on the left wears a blue-white striped long-sleeve shirt with stripes down both sleeves. "
            "She has brown hair and wears round black glasses.")
    right = ("The sister on the right wears a solid red knitted cardigan with gold buttons. "
             "She wears a single gold star hair clip in her hair.")
    negative = "duplicate accessories, mixed clothing patterns"
    live = {"sculpt": sculpt.PERSONAL}
    _, _, paths = _io.get_finalized_class_inputs(Regional.INPUT_TYPES(), live)
    cfg = _io.build_nested_inputs(live, paths)["sculpt"]
    out = external(clip, scene_prompt=scene, region_1_prompt=left, region_2_prompt=right, negative_prompt=negative,
                   regional_mode="Zwei Motive", sculpt=cfg)
    pos, neg, a, b, *texts, report = out.result
    assert texts == [scene, left, right] and "Top K 64" in report
    assert "blue-white striped long-sleeve shirt with stripes down both sleeves · round black glasses" in report
    assert len(pos) == 7 and len(neg) == 1
    assert pos[1][1]["mask"] is a and pos[4][1]["mask"] is b
    assert clip.encoded[0] == clip.tokenize(scene)
    assert changed_words(clip, 2, left) == (
        "blue-white striped long-sleeve shirt with stripes down both sleeves round black glasses")
    assert changed_words(clip, 3, right) == "solid red knitted cardigan with gold buttons single gold star hair clip"
    assert changed_words(clip, 1, negative) == negative
    OnekoCLIPSculptTextEncode().encode(clip, negative, 1., "forward", "mean", 64)
    for x, y in zip(clip.encoded[1][clip.stream][0], clip.encoded[4][clip.stream][0]):
        assert torch.equal(x[0], y[0]) if torch.is_tensor(x[0]) else x == y
    if profile == "moss_image":
        for tensor, meta in pos + neg:
            ctx = meta[CONDITIONING_CONTEXT_KEY]
            assert ctx["source_fingerprint"] == conditioning_fingerprint(tensor)
            assert ctx["token_mask"] and not all(ctx["token_mask"])


@pytest.mark.parametrize("positive,negative", [(True, False), (False, True), (True, True), (False, False)])
def test_sculpt_manual_branches_and_search_limits_are_independent(monkeypatch, tokenizers, table, positive, negative):
    clip = sculpt_clip(tokenizers, table)
    call = Mock(wraps=sculpt.sculpt_clip_token_sets)
    monkeypatch.setattr(sculpt, "sculpt_clip_token_sets", call)
    config = dict(sculpt=sculpt.MANUAL, positive_enabled=positive, positive_intensity=1.5,
                  positive_method="maximum_absolute", positive_normalization="set at 1", positive_target="Nur Szene",
                  negative_enabled=negative, negative_intensity=2.5, negative_method="backward",
                  negative_normalization="none", top_k=7)
    external(clip, sculpt=config)
    expected = []
    if positive:
        expected.append((1.5, "maximum_absolute", "set at 1", 7))
    if negative:
        expected.append((2.5, "backward", "none", 7))
    assert [args[2:] for args, _ in call.call_args_list] == expected
    assert bool(changed_words(clip, 0, "A city park with two trees.")) == positive
    assert bool(changed_words(clip, 1, "fog")) == negative
    assert clip.encoded[2:] == [clip.tokenize("Pink blossoms"), clip.tokenize("Golden leaves")]


@pytest.mark.parametrize("target,expected", [
    ("Nur Regionen", ("A brown coat.", "A white hat.", "")),
    ("Nur Details", ("Brown hair.", "", "A gold necklace.")),
    ("Nur Kleidung", ("brown coat", "", "")),
    ("Nur Accessoires", ("", "white hat", "gold necklace")),
])
def test_sculpt_keeps_body_and_detail_distinct_with_and_without_masks(tokenizers, table, target, expected):
    clip = sculpt_clip(tokenizers, table, "krea2")
    result = external(clip, region_1_prompt="A brown coat.", region_2_prompt="A white hat.",
                      detail_1_prompt="Brown hair.", detail_2_prompt="A gold necklace.",
                      detail_mask_2=torch.ones(8, 8), negative_prompt="",
                      sculpt=dict(sculpt=sculpt.PERSONAL, positive_target=target))
    assert "Negativprompt leer" in result.ui["reference_warnings"][0]
    assert clip.encoded[1] == clip.tokenize("")
    assert len(result.result[0]) == 4 and len(clip.encoded) == 5
    texts = ["A brown coat. Brown hair.", "A white hat.", "A gold necklace."]
    assert tuple(changed_words(clip, i, t) for i, t in enumerate(texts, 2)) == expected


def test_sculpt_off_empty_windows_and_unmatched_regions_do_not_change_tokens(tokenizers, table, monkeypatch):
    clip = RecordingClip(tokenizers["anima"])
    baseline = external(clip)
    off = external(clip, sculpt={"sculpt": "Aus", "positive_enabled": True})
    assert off.result[4:] == baseline.result[4:] and off.ui == baseline.ui
    assert clip.encoded[:4] == clip.encoded[4:]
    clip = sculpt_clip(tokenizers, table)
    cfg = dict(sculpt=sculpt.PERSONAL, negative_enabled=False)
    out = external(clip, strength_2=0., region_2_prompt="red coat", sculpt=cfg)
    assert "keine passenden Tokens" in out.result[-1]
    assert len(clip.encoded) == 3 and clip.encoded[2] == clip.tokenize("Pink blossoms")
    monkeypatch.setattr(sculpt, "sculpt_clip_token_sets", Mock(side_effect=AssertionError("unexpected Sculpt")))
    out = external(clip, start_percent=.3, end_percent=.3, region_1_prompt="red coat", sculpt=cfg)
    assert len(out.result[0]) == 1 and len(clip.encoded) == 5


@pytest.mark.parametrize("text,expected", [
    ("She has brown hair and wears a brown coat and round black glasses.", ["brown coat", "round black glasses"]),
    ("The person on top watches a brown dog on a rock.", []),
    ("The jacket is solid green. Red dress with narrow white stripes.",
     ["jacket is solid green", "Red dress with narrow white stripes"]),
    ("Sie trägt ein blau-weiß gestreiftes Langarmshirt und eine runde schwarze Brille.",
     ["blau-weiß gestreiftes Langarmshirt", "runde schwarze Brille"]),
])
def test_sculpt_word_groups_exclude_other_uses_of_a_color(text, expected):
    assert [text[a:b] for a, b in sculpt._outfit_spans(text, sculpt.OUTFIT)] == expected


def test_sculpt_uses_generated_pair_after_prompt_assembly(monkeypatch, tokenizers, table):
    data = {k: "" for k in reference.RESPONSE_FIELDS["regional"]}
    data.update(scene="They embrace.", body_1="She wears a black dress.", head_1="Her eyes are brown.",
                body_2="She has curly hair.", head_2="She wears round red glasses.")
    post = Mock(return_value={"message": {"content": json.dumps(data)}})
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    clip = sculpt_clip(tokenizers, table, "moss_image")
    out = Regional.execute(clip, "Umarmung", "model", {}, regional_mode="Zwei Motive", width=64, height=48,
                           sculpt=dict(sculpt=sculpt.PERSONAL, negative_enabled=False))
    assert post.call_count == 1 and out.ui["reference_warnings"] == []
    assert clip.encoded[0] == clip.tokenize(out.result[4])
    assert changed_words(clip, 2, out.result[5]) == "black dress"
    assert changed_words(clip, 3, out.result[6]) == "round red glasses"


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
@pytest.mark.parametrize("mode", ["Standard", "Zwei Motive", "Zwei Motive · Farben nur regional"])
def test_common_and_positioned_styles_follow_encoder_and_respect_masks(monkeypatch, tokenizers, profile, mode):
    global_style = dict(source_only="red armor", style_label="Watercolor illustration", medium="rough paper",
                        technique="subtle glazes", ornaments="gold filigree", shape_language="large eyes")
    local_style = dict(global_style, style_label="Comic illustration", medium="newsprint",
                       technique="bold ink", ornaments="decorative frame")
    fields = reference.RESPONSE_FIELDS["regional"]
    if mode == "Standard":
        answer = dict(prompt="Two trees.", word_salad="Two trees.", style_anchor="", left="Park.", right="Hill.",
                      top="An oak.", bottom="A pine.")
    else:
        answer = {k: "" for k in fields}
        answer.update(scene="Two trees.", body_1="An oak.", body_2="A pine.")
    post = Mock(side_effect=[{"message": {"content": json.dumps(q)}} for q in (global_style, local_style, answer)])
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    refs = dict(image_1=torch.rand(1, 8, 8, 3), role_1="Style", position_1="Automatisch",
                image_2=torch.rand(1, 8, 8, 3), role_2="Style", position_2="Region 2")
    clip = RecordingClip(tokenizers[profile])
    out = Regional.execute(clip, "Zwei Bäume", "vision", refs, regional_mode=mode, orientation="Oben / Unten",
                           width=32, height=32, negative_prompt="fog", style_ornaments=True)
    pos, neg, a, b, prompt, top, bottom, report = out.result
    assert prompt == "Watercolor illustration. Rough paper. Subtle glazes. Gold filigree. Two trees."
    assert top == "An oak." and bottom == "Comic illustration. Newsprint. Bold ink. Decorative frame. A pine."
    assert "Stilauswahl" in report and "Ornamentik" in report and "Formensprache" not in report
    assert clip.encoded == [clip.tokenize(t) for t in (prompt, "fog", top, bottom)]
    assert "mask" not in pos[0][1] and len(neg) == 1
    assert len(pos) == (3 if mode == "Standard" else 7)
    assert pos[1][1]["mask"] is a and pos[-1][1]["mask"] is b
    assert post.call_count == 3 and out.ui["reference_warnings"] == []
    assert "bold ink" not in post.call_args.args[1]["messages"][-1]["content"]
    assert refs["position_2"] == "Region 2"


def test_supplied_prompts_skip_style_observation_even_with_connected_images(monkeypatch, tokenizers):
    monkeypatch.setattr(reference, "_post_chat", Mock(side_effect=AssertionError("unexpected Ollama call")))
    supplied = ("A winter day.", "Red tower.", "White tower.")
    out = Regional.execute(RecordingClip(tokenizers["krea2"]), "", "vision",
                           dict(image_1=torch.rand(1, 8, 8, 3), role_1="Style"),
                           scene_prompt=supplied[0], region_1_prompt=supplied[1], region_2_prompt=supplied[2],
                           regional_mode="Zwei Motive", width=64, height=48, style_shape_language=True)
    assert out.result[4:7] == supplied and "Stilauswahl" not in out.result[7]


def test_a_repeated_accessory_stays_in_the_detail_mask(monkeypatch, tokenizers):
    data = {k: "" for k in reference.RESPONSE_FIELDS["regional"]}
    data.update(scene="Two sisters.", body_1="She wears a striped long-s0leeve shirt with a round black glasses.",
                head_1="She has a bob and wears a round black glasses.", body_2="She wears a jacket with gold buttons.")
    monkeypatch.setattr(reference, "_post_chat", Mock(return_value={"message": {"content": json.dumps(data)}}))
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    out = Regional.execute(RecordingClip(tokenizers["anima"]), "Zwei Schwestern", "vision", {},
                           regional_mode="Zwei Motive", detail_mask_1=torch.ones(8, 8), width=64, height=48)
    assert out.result[5:7] == ("She wears a striped long-sleeve shirt.", data["body_2"])
    assert "Detail 1\nShe has a bob and wears round black glasses." in out.result[-1]
