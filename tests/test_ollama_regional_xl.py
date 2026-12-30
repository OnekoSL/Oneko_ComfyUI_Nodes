import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from comfy.sdxl_clip import SDXLTokenizer

from Oneko_ComfyUI_Nodes.nodes import ollama_regional_conditioning as regional
from Oneko_ComfyUI_Nodes.nodes import ollama_reference_prompt as reference
from Oneko_ComfyUI_Nodes.nodes import ollama_regional_sculpt as sculpt
from Oneko_ComfyUI_Nodes.nodes.clip_sculpt_text_encode import OnekoCLIPSculptTextEncode
from tests.test_ollama_regional_conditioning import RecordingClip, external, tokenizers


Regional = regional.OnekoOllamaRegionalConditioning
PONY = "score_9, score_8_up, score_7_up, "


@pytest.fixture(scope="module")
def tokenizer():
    return SDXLTokenizer()


@pytest.fixture
def clip(tokenizer):
    clip = RecordingClip(tokenizer)
    generator = torch.Generator().manual_seed(7)

    def stream(pad):
        table = SimpleNamespace(weight=torch.randn(49408, 8, generator=generator))
        return SimpleNamespace(special_tokens={"start": 49406, "end": 49407, "pad": pad},
                               transformer=SimpleNamespace(get_input_embeddings=lambda: table))

    clip.cond_stage_model = SimpleNamespace(clip_l=stream(49407), clip_g=stream(0))
    return clip


def test_target_selector_is_optional_and_defaults_to_auto(clip, tokenizers):
    spec = Regional.INPUT_TYPES()["optional"]["target_profile"]
    assert spec[1]["display_name"] == "Zielmodell" and spec[1]["default"] == "Automatisch"
    assert spec[1]["options"] == ["Automatisch", "Anima", "Krea 2", "MOSS", "SDXL", "Pony V6", "Illustrious XL"]
    for profile, label in (("anima", "Anima"), ("krea2", "Krea 2"), ("moss_image", "MOSS")):
        native = RecordingClip(tokenizers[profile])
        assert regional._profile(native) == regional._profile(native, label) == profile
        with pytest.raises(ValueError, match="passt nicht"):
            external(native, target_profile="Pony V6")
        with pytest.raises(ValueError, match="passt nicht"):
            external(clip, target_profile=label)
    assert regional._profile(clip) == regional._profile(clip, "SDXL") == "sdxl"
    for streams in ({"l"}, {"g"}, {"l", "g", "t5xxl"}):
        with pytest.raises(ValueError, match="CLIP"):
            regional._profile(Mock(tokenize=lambda _: dict.fromkeys(streams)))
    with pytest.raises(ValueError, match="Unbekanntes Zielmodell"):
        external(clip, target_profile="Pony V7")


def response(**overrides):
    data = dict.fromkeys(reference.RESPONSE_FIELDS["regional"], "")
    data.update(scene="2women, sisters, hug, smile", body_1="blue striped shirt", body_2="red cardigan",
                garment_1="shirt", garment_2="cardigan", colors_1="blue", colors_2="red",
                pattern_1="stripes", pattern_2="solid", head_1="round black glasses", head_2="gold hair clip")
    data.update(overrides)
    return {"message": {"content": json.dumps(data)}}


@pytest.mark.parametrize("target", ["Automatisch", "SDXL", "Pony V6", "Illustrious XL"])
@pytest.mark.parametrize("mode", [regional.STANDARD, regional.PAIR, regional.LOCAL_COLORS])
def test_xl_profiles_generate_independent_scene_and_areas(monkeypatch, clip, target, mode):
    tagged = target in ("Pony V6", "Illustrious XL")
    if tagged:
        answer = response(scene="score_9, score_8_up, 2women, hug, hug, smile",
                          body_1="left, score_9, 1girl, blue_striped_shirt", head_1="round_black_glasses")
    else:
        answer = response(scene="Two adult sisters embrace.", body_1="A blue striped shirt.",
                          body_2="A red cardigan.", head_1="Round black glasses.", head_2="A gold hair clip.")
    post = Mock(return_value=answer)
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    result = Regional.execute(clip, "Schwestern", "test", {}, target_profile=target, regional_mode=mode,
                              orientation="Oben / Unten", width=64, height=48, seed=103, negative_prompt="fog",
                              detail_mask_2=torch.ones(8, 8))
    pos, neg, a, b, prompt, top, bottom, report = result.result
    assert post.call_count == 1 and post.call_args.args[1]["options"]["seed"] == 103
    message = post.call_args.args[1]["messages"][-1]["content"]
    assert "viewer's top" in message and "viewer's bottom" in message
    assert len(pos) == (4 if mode == regional.STANDARD else 10) and len(neg) == 1
    assert pos[1][1]["mask"] is a and ("CLIP-L + CLIP-G" in report)
    for _, meta in pos + neg:
        assert meta["width"] == meta["target_width"] == 64
        assert meta["height"] == meta["target_height"] == 48
        assert meta["crop_w"] == meta["crop_h"] == 0
    assert clip.encoded[1] == clip.tokenize("fog")
    assert all(set(entries) == {"l", "g"} for entries in clip.encoded)
    if tagged:
        assert reference.PROFILE_STYLE[regional.TARGETS[target]] in message
        assert prompt.startswith(PONY) == (target == "Pony V6")
        assert prompt.count("score_9") == int(target == "Pony V6") and prompt.count("hug") == 1
        assert top == "blue striped shirt, round black glasses"
        assert bottom == "red cardigan" and "Detail 2\ngold hair clip" in report
        assert "glasses" not in prompt and "red cardigan" not in prompt
        assert ("blue" in prompt) == (mode == regional.PAIR)
    else:
        assert "SDXL:" in message and prompt.startswith("Two adult sisters embrace.")
        assert top == "A blue striped shirt. Round black glasses."
        assert ("Automatisch → SDXL" in report) == (target == "Automatisch")


def test_xl_placed_styles_follow_scores_and_stay_local(monkeypatch, clip):
    common = dict(source_only="red armor", style_label="Art Nouveau", medium="ink on paper",
                  technique="fine contours", ornaments="gold filigree", shape_language="")
    local = dict(common, style_label="Watercolor", medium="canvas", technique="soft edges")
    replies = [{"message": {"content": json.dumps(q)}} for q in (common, local)] + [response()]
    monkeypatch.setattr(reference, "_post_chat", Mock(side_effect=replies))
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    refs = dict(image_1=torch.rand(1, 8, 8, 3), role_1="Style", position_1="Automatisch",
                image_2=torch.rand(1, 8, 8, 3), role_2="Style", position_2="Region 2")
    out = Regional.execute(clip, "Zwei Schwestern", "test", refs, width=64, height=48, target_profile="Pony V6")
    scene, left, right = out.result[4:7]
    assert scene.startswith(PONY + "Art Nouveau, Ink on paper, Fine contours, ")
    assert "Watercolor" not in scene + left and right.startswith("Watercolor, Canvas, Soft edges, ")
    assert "filigree" not in scene + left + right


def test_xl_synthesis_retries_prose_with_same_seed(monkeypatch, clip):
    post = Mock(side_effect=[response(body_1="She wears a black dress."), response()])
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    out = Regional.execute(clip, "Paar", "test", {}, width=64, height=48, target_profile="Illustrious XL", seed=41)
    assert out.result[5] == "blue striped shirt, round black glasses"
    assert [args[1]["options"]["seed"] for args, _ in post.call_args_list] == [41, 41]


def test_xl_dupes_are_removed_before_separate_masks_and_overrides(monkeypatch, clip):
    answer = response(scene="score_9, sisters, hug, round black glasses, red cardigan",
                      body_1="blue striped shirt, round_black_glasses",
                      body_2="red cardigan, gold hair clip", colors_1="blue striped")
    monkeypatch.setattr(reference, "_post_chat", Mock(return_value=answer))
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    out = Regional.execute(clip, "Paar", "test", {}, target_profile="Pony V6", width=64, height=48,
                           regional_mode=regional.LOCAL_COLORS, detail_mask_1=torch.ones(8, 8),
                           detail_2_prompt="pearl earrings")
    assert out.result[4:7] == (PONY + "sisters, hug, striped shirt, solid cardigan", "blue striped shirt",
                               "red cardigan, pearl earrings")
    assert "Detail 1\nround black glasses" in out.result[-1]
    assert "hair clip" not in out.result[-1]


def _wardrobe(monkeypatch, observations, answer):
    refs = {}
    replies = []
    for i, (side, role, details) in enumerate(observations, 1):
        refs[f"image_{i}"] = torch.zeros(1, 8, 8, 3)
        refs[f"role_{i}"] = role
        refs[f"position_{i}"] = side
        data = details if isinstance(details, dict) else {"source_only": "yellow scarf", "details": details}
        replies.append({"message": {"content": json.dumps(data)}})
    post = Mock(side_effect=[*replies, answer])
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    return refs, post


@pytest.mark.parametrize("target", ["Pony V6", "Illustrious XL"])
@pytest.mark.parametrize("reverse", [False, True])
def test_placed_outfits_survive_invented_matching_dresses(monkeypatch, clip, target, reverse):
    first, second = ("Region 2", "Region 1") if reverse else ("Region 1", "Region 2")
    answer = response(scene="2women, hug, long-sleeved dress, white headpiece",
                      body_1="blue solid long-sleeved dress", body_2="black solid long-sleeved dress",
                      garment_1="long-sleeved dress", garment_2="long-sleeved dress", colors_2="black",
                      head_1="red hair, white headpiece", head_2="black hair, helmet")
    refs, post = _wardrobe(monkeypatch, [
        (first, "Kleidung", "silver armor with gold trim, blue cloak, helmet in hand, leather belt"),
        (second, "Kleidung", "black dress with white ruffled apron, white lace collar, black bow tie, white headpiece")
    ], answer)
    out = Regional.execute(clip, "Beide umarmen sich. Kleidung der Referenzen beibehalten.", "test", refs,
                           regional_mode=regional.PAIR, target_profile=target, width=64, height=48, seed=193,
                           negative_prompt="duplicate outfits", sculpt={"sculpt": sculpt.PERSONAL})
    scene, left, right, report = out.result[4:]
    armor, dress = (right, left) if reverse else (left, right)
    assert scene.startswith(PONY) == (target == "Pony V6") and "hug" in scene
    assert "long-sleeved" not in report and "white headpiece" not in scene
    assert "silver armor with gold trim, blue cloak, helmet in hand, leather belt" in armor
    assert "headpiece" not in armor and armor.count("helmet") == 1
    assert "white ruffled apron" in dress and "black bow tie" in dress and "helmet" not in dress
    assert dress.count("white headpiece") == 1 and "yellow scarf" not in report
    selected = report.split("Szene\n")[0]
    assert "white ruffled apron" in selected and "white headpiece" in selected and "silver armor with gold trim" in selected
    assert "hair" not in selected and "Negativ · Negativprompt" in selected
    assert post.call_count == 3 and all(args[1]["options"]["seed"] == 193 for args, _ in post.call_args_list)


def test_placed_clothes_split_masks_skip_unplaced_and_respect_text(monkeypatch, clip):
    refs, _ = _wardrobe(monkeypatch, [
        ("Oben", "Kleidung", "green velvet jacket, pearl earrings, no scarf"),
        ("Unten", "Kleidung", "brown coat, black cap"),
        ("Automatisch", "Kleidung", "yellow boots"),
        ("Oben", "Pose", {"details": [{"seen_on": "person", "attribute": "red hat"}]}),
    ], response(body_2="red cardigan", head_1="brown hair", head_2="short hair"))
    out = Regional.execute(clip, "Unten trägt sie eine rote Strickjacke.", "test", refs, width=64, height=48,
                           target_profile="Illustrious XL", regional_mode=regional.LOCAL_COLORS,
                           orientation="Oben / Unten", detail_mask_1=torch.ones(8, 8), detail_2_prompt="pearl crown")
    scene, top, bottom, report = out.result[4:]
    assert "green" not in scene and "earrings" not in scene
    assert top == "green velvet jacket" and "Detail 1\nbrown hair, pearl earrings" in report
    assert bottom == "red cardigan, pearl crown"
    assert not any(word in report for word in ("cap", "coat", "hat", "boots", "scarf"))


def test_accessory_only_and_portrait_do_not_erase_clothing(monkeypatch, clip):
    refs, _ = _wardrobe(monkeypatch, [
        ("Links", "Kleidung", "gold brooch, gold brooch"),
        ("Links", "Person", {"face": "oval face, round glasses", "hair": "brown"}),
        ("Rechts", "Person", {"face": "oval face without glasses", "hair": "red"}),
    ], response(head_1="brown hair", head_2="red hair"))
    out = Regional.execute(clip, "Zwei Personen", "test", refs, width=64, height=48, target_profile="Pony V6")
    left, right = out.result[5:7]
    assert left.count("gold brooch") == 1 and "blue striped shirt" in left and "round glasses" in left
    assert "red cardigan" in right and "glasses" not in right


def test_complete_outfit_keeps_existing_tags_and_separates_when_masked(monkeypatch, clip):
    first = "black dress with white ruffled apron, white bonnet"
    second = "silver armor with gold trim, blue cloak"
    views = [("Links", "Kleidung", first), ("Rechts", "Kleidung", second)]
    answer = response(body_1=first, body_2=second, head_1="dark hair", head_2="red hair",
                      garment_1="dress, apron", garment_2="armor, cloak", colors_1="black, white",
                      colors_2="silver, gold, blue", pattern_1="", pattern_2="")
    original = json.loads(answer["message"]["content"])
    refs, _ = _wardrobe(monkeypatch, views, answer)
    options = dict(regional_mode=regional.PAIR, target_profile="Illustrious XL", width=64, height=48)
    out = Regional.execute(clip, "Paar", "test", refs, **options)
    assert out.result[4:7] == (regional.xl.tag_fields(original, True, False, (None, None))[0],
                               first + ", dress, apron, dark hair", second + ", armor, cloak, red hair")
    assert out.result[-1].count("vollständig") == 2
    refs, _ = _wardrobe(monkeypatch, views, answer)
    masked = Regional.execute(clip, "Paar", "test", refs, **options, detail_mask_1=torch.ones(8, 8))
    assert "bonnet" not in masked.result[5] and "Detail 1\ndark hair, white bonnet" in masked.result[7]


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
def test_paired_prose_keeps_clothing_and_detail_assignment(monkeypatch, tokenizers, profile):
    refs, _ = _wardrobe(monkeypatch, [
        ("Region 2", "Kleidung", "blue cloak, silver armor, helmet in hand"),
        ("Region 1", "Kleidung", "black dress with white apron, white bonnet"),
    ], response(scene="Two adults hug.", body_1="One wears a striped shirt.",
                body_2="The other wears a jacket.", head_1="Black hair.", head_2="Red hair."))
    out = Regional.execute(RecordingClip(tokenizers[profile]), "Zwei Erwachsene umarmen sich.", "test", refs,
                           regional_mode=regional.PAIR, width=64, height=48, detail_mask_1=torch.ones(8, 8))
    scene, left, right, report = out.result[4:]
    assert "Two adults hug." in scene and "shirt" not in scene and "cardigan" not in scene
    assert "black dress, white apron" in left and "bonnet" not in left
    assert "blue cloak, silver armor, helmet in hand" in right and "Red hair." in right
    assert "Detail 1\nBlack hair, white bonnet" in report


@pytest.mark.parametrize("target", ["SDXL", "Pony V6", "Illustrious XL"])
def test_xl_external_prompts_and_sculpt_use_both_native_streams(monkeypatch, clip, target):
    monkeypatch.setattr(reference, "_post_chat", Mock(side_effect=AssertionError("unexpected Ollama")))
    left = "brown hair, (brown_coat:1.3), round glasses"
    right = "green eyes, " * 28 + "gold hair clip"
    scene = "Two people"
    out = external(clip, target_profile=target, scene_prompt=scene, region_1_prompt=left, region_2_prompt=right,
                   negative_prompt="duplicate glasses", sculpt={"sculpt": sculpt.PERSONAL})
    assert out.result[4:7] == (scene, left, right)
    assert clip.encoded[0] == clip.tokenize(scene)
    assert out.result[-1].split("Szene\n")[0].count("round glasses") == 1
    OnekoCLIPSculptTextEncode().encode(clip, "duplicate glasses", 1., "forward", "mean", 64)
    for key in ("l", "g"):
        tokenizer = getattr(clip.tokenizer, "clip_" + key).tokenizer
        for i, original, wanted in ((2, left, "brown _ coat round glasses"), (3, right, "gold hair clip")):
            ids = []
            for native, result in zip(clip.tokenize(original)[key], clip.encoded[i][key]):
                assert len(native) == len(result) == 77
                for (before, w1), (after, w2) in zip(native, result):
                    assert w1 == w2
                    if torch.is_tensor(after):
                        ids.append(before)
                    else:
                        assert before == after
            assert tokenizer.decode(ids) == wanted
        for x, y in zip(clip.encoded[1][key][0], clip.encoded[-1][key][0]):
            assert torch.equal(x[0], y[0]) if torch.is_tensor(x[0]) else x == y
