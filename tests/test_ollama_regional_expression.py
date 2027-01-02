"""Vision -> regional prompts -> actual Anima, Krea and MOSS tokenizers."""

import json
from unittest.mock import Mock

import pytest
import torch

from Oneko_ComfyUI_Nodes.nodes import ollama_reference_prompt as reference
from Oneko_ComfyUI_Nodes.nodes.ollama_regional_conditioning import OnekoOllamaRegionalConditioning as Regional
from Oneko_ComfyUI_Nodes.nodes.ollama_regional_expression import RegionalExpressions
from tests.test_ollama_regional_conditioning import RecordingClip, tokenizers


SMIRK = dict(eyes_and_brows="green irises", mouth_and_cheeks="slight upward curve", expression="confident smirk",
             intensity="subtle", eye_left="open", eye_right="open", brows="lowered", lips="closed", teeth="hidden",
             corners="one raised")
WINK = dict(eyes_and_brows="iris on the right", mouth_and_cheeks="smile", expression="playful wink",
            intensity="clear", eye_left="closed", eye_right="wide open", brows="raised", lips="open", teeth="visible",
            corners="both raised")


def run(monkeypatch, clip, faces, mode="Zwei Motive", scene="Zwei Schwestern auf einer Bank.", style=False, **kwargs):
    if mode == "Standard":
        reply = dict(prompt="Two sisters on a bench.", left="Black glasses.", right="Star hair clip.",
                     word_salad="Two sisters.", style_anchor="Watercolor.", top="Sky.", bottom="A bench.")
    else:
        reply = dict.fromkeys(reference.RESPONSE_FIELDS["regional"], "")
        reply.update(scene="Two sisters on a bench.", body_1="Blue shirt.", body_2="Red cardigan.",
                     head_1="Black glasses.", head_2="Star hair clip.")
    refs = {}
    responses = []
    if style:
        refs.update(image_1=torch.zeros((1, 16, 16, 3)), role_1="Style", position_1="Automatisch")
        responses.append(dict(style_label="Watercolor", medium="rough paper", technique="soft edges",
                              ornaments="", shape_language="", source_only=""))
        reply["prompt" if mode == "Standard" else "scene"] = "Two sisters hug cheek to cheek."
    for i, (pos, features) in enumerate(faces, len(responses) + 1):
        refs.update({f"image_{i}": torch.zeros((1, 16, 16, 3)), f"role_{i}": "Gesichtsausdruck",
                     f"position_{i}": pos})
        responses.append(features)
    post = Mock(side_effect=[{"message": {"content": json.dumps(q)}} for q in (*responses, reply)])
    monkeypatch.setattr(reference, "_post_chat", post)
    monkeypatch.setattr(reference, "_ollama_model_capabilities", lambda *args: {"vision"})
    monkeypatch.setattr(reference, "_unload_ollama_model", Mock())
    out = Regional.execute(clip, scene, "vision", refs, regional_mode=mode, seed=193, width=64, height=32,
                           negative_prompt="fog", **kwargs)
    assert post.call_count == len(responses) + 1
    assert all(c.args[1]["options"]["seed"] == 193 for c in post.call_args_list)
    return out, [c.args[1] for c in post.call_args_list]


@pytest.mark.parametrize("profile", ["anima", "krea2", "moss_image"])
@pytest.mark.parametrize("mode", ["Standard", "Zwei Motive", "Zwei Motive · Farben nur regional"])
def test_fixed_expressions_survive_rewrite_and_reversed_socket_order(monkeypatch, tokenizers, profile, mode):
    clip = RecordingClip(tokenizers[profile])
    out, calls = run(monkeypatch, clip, [("Region 2", WINK), ("Links", SMIRK)], mode)
    pos, neg, a, b, scene, left, right, report = out.result
    assert all("eye_left" in c["format"]["required"] for c in calls[:-1])
    assert "iris on the right" not in calls[-1]["messages"][-1]["content"]
    if profile == "anima":
        assert "The one on the left keeps both eyes open" in scene and "Only the one on the right winks" in scene
        assert scene.index("Two sisters") < scene.index("winks") and "closed-lip smirk" in scene
    else:
        assert scene.startswith("Two sisters on a bench.")
        assert "On the right, a clear playful wink" in scene
        assert "On the left, a subtle confident closed-lip smirk" in scene
    assert "one mouth corner raised" in left and "both eyes open" in left and "lowered brows" in left
    assert "wink" not in left and "smirk" not in right and "green" not in scene + left + right
    assert "one eye firmly closed" in right and "other wide open" in right and "toothy smile" in right
    assert "Black glasses." in left and "Star hair clip." in right
    assert clip.encoded == [clip.tokenize(t) for t in (scene, "fog", left, right)]
    assert "Mimik · Region 1 · subtle" in report and "Mimik · Region 2 · clear" in report
    assert len(neg) == 1 and not out.ui["reference_warnings"]


@pytest.mark.parametrize("mode", ["Standard", "Zwei Motive", "Zwei Motive · Farben nur regional"])
def test_shared_action_precedes_style_and_both_expressions(monkeypatch, tokenizers, mode):
    clip = RecordingClip(tokenizers["anima"])
    blush = dict(SMIRK, expression="embarrassment", mouth_and_cheeks="flushed cheeks", corners="flat")
    out, _ = run(monkeypatch, clip, [("Links", SMIRK), ("Rechts", blush)], mode,
                 scene="Zwei Schwestern umarmen sich Wange an Wange.", style=True)
    scene, left, right, report = out.result[4:]
    assert scene.startswith("Two sisters hug cheek to cheek.")
    assert scene.count("Watercolor.") == 1
    assert scene.index("Watercolor.") < scene.index("The one on the left shows") < scene.index("while the other shows")
    assert scene.index("smirk") < scene.index("while the other shows") < scene.index("flushed cheeks")
    assert "smirk" in left and "smirk" not in right
    assert "flushed cheeks" in right and "flushed cheeks" not in left
    assert scene in report and clip.encoded[0] == clip.tokenize(scene)


def test_anima_groups_expressions_by_position_after_the_action():
    plan = RegionalExpressions(("top", "bottom"), (True, True), [])
    notes = [
        dict(role="Gesichtsausdruck", placement="bottom", details=SMIRK),
        dict(role="Gesichtsausdruck", placement="top", details=dict(SMIRK, mouth_and_cheeks="flushed cheeks")),
    ]
    assert plan.take(notes, "Zwei Personen reichen sich die Hand.") == []
    scene, heads = plan.apply("Two climbers shake hands", ["Cap.", "Glasses."], "anima")
    assert scene.startswith("Two climbers shake hands. The one at the top shows")
    first, second = scene.split("while the other shows")
    assert "flushed cheeks" in first and "flushed cheeks" not in second
    assert heads[0].startswith("At the top,") and heads[0].endswith("Cap.")
    assert heads[1].startswith("At the bottom,") and heads[1].endswith("Glasses.")


def test_vertical_assignment_and_separate_head_mask(monkeypatch, tokenizers):
    clip = RecordingClip(tokenizers["krea2"])
    out, _ = run(monkeypatch, clip, [("Region 1", WINK), ("Unten", SMIRK)],
                 orientation="Oben / Unten", detail_mask_1=torch.ones(8, 8))
    *_, scene, top, bottom, report = out.result
    assert "At the top, a clear playful wink" in scene and "At the bottom, a subtle confident" in scene
    assert top == "Blue shirt." and "smirk" in bottom and "wink" not in bottom
    assert "Detail 1\nAt the top, a clear playful wink" in report
    assert "Black glasses." in report.split("Detail 1\n")[1]


def test_standard_mode_owns_face_switch_when_calling_reference_internally(monkeypatch, tokenizers):
    out, calls = run(monkeypatch, RecordingClip(tokenizers["moss_image"]), [("Region 1", WINK)], "Standard",
                     protect_expression=False, detail_level="Kompakt")
    assert "eye_left" not in calls[0]["format"]["required"]
    assert "wink" not in out.result[4] + out.result[5]


@pytest.mark.parametrize("options", [dict(detail_1_prompt="A mask."), dict(strength_1=0),
                                    dict(scene="Links lächelt sie. Rechts sitzt ihre Schwester."),
                                    dict(scene="Die linke Schwester zwinkert, die rechte sitzt.")])
def test_local_priority_does_not_disable_second_face(monkeypatch, tokenizers, options):
    out, _ = run(monkeypatch, RecordingClip(tokenizers["moss_image"]), [("Links", SMIRK), ("Rechts", WINK)], **options)
    scene, left, right, report = out.result[4:]
    assert "smirk" not in scene + left + right and "wink" in scene and "wink" in right
    if "detail_1_prompt" in options:
        assert left.endswith("A mask.")


@pytest.mark.parametrize("options", [dict(protect_expression=False), dict(start_percent=.7, end_percent=.7),
                                    dict(scene="Beide lächeln. Links sitzt eine Frau. Rechts ihre Schwester.")])
def test_disable_window_or_text_takes_priority(monkeypatch, tokenizers, options):
    out, calls = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Links", SMIRK), ("Rechts", WINK)], **options)
    assert out.result[4] == ("Two sisters on a bench. One wears glasses but no hair clip. "
                             "The other wears a hair clip but no glasses.")
    assert out.result[5:7] == ("Blue shirt. Black glasses.", "Red cardigan. Star hair clip.")
    if "protect_expression" in options:
        assert "eye_left" not in calls[0]["format"]["properties"]
        assert "playful wink" in calls[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("faces", [[("Automatisch", WINK)], [("Oben", WINK)], [("Links", WINK), ("Links", SMIRK)]])
def test_no_guessing_ambiguous_region(monkeypatch, tokenizers, faces):
    out, _ = run(monkeypatch, RecordingClip(tokenizers["anima"]), faces)
    assert "wink" not in out.result[4] and "smirk" not in out.result[4]
    assert "On the" not in out.result[4] and "At the" not in out.result[4]


def test_unreadable_does_not_affect_other_side(monkeypatch, tokenizers):
    empty = dict(eyes_and_brows="", mouth_and_cheeks="", expression="")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Links", empty), ("Rechts", WINK)])
    assert "wink" in out.result[4] and "On the left" not in out.result[4]
    assert "keine Mimik" in out.ui["reference_warnings"][0]


def test_anima_header_and_illustrated_features_take_priority():
    plan = RegionalExpressions(("left", "right"), (True, True), [])
    note = dict(role="Gesichtsausdruck", placement="left",
                details=dict(WINK, anime_eyes="spiral eyes", anime_mouth="huge gaping mouth"))
    assert plan.take([note], "Zwei Figuren.") == []
    scene, heads = plan.apply("2girls, outdoors\nTwo adults.", ["", ""], "anima")
    assert scene.startswith("2girls, outdoors\nTwo adults. On the left, ") and "spiral eyes" in heads[0]
    assert "huge gaping mouth" in scene and "wink" not in scene and "teeth" not in scene and heads[1] == ""


def test_legacy_observations_and_unrelated_vision_text(monkeypatch, tokenizers):
    old = dict(expression="playful wink", eyes_and_brows="one eye winking, green iris",
               mouth_and_cheeks="warm smile showing teeth", brows="print this text", eye_left="invalid")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 1", old)])
    scene, left, right, report = out.result[4:]
    assert "playful wink" in scene and "toothy smile" in left and "wink" not in right
    assert "green iris" not in report and "print this text" not in report and "invalid" not in report


@pytest.mark.parametrize("a,b", [("closed", "open"), ("open", "closed")])
def test_wink_preserves_natural_opening_and_records_source_side(monkeypatch, tokenizers, a, b):
    observed = dict(WINK, eye_left=a, eye_right=b)
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 2", observed)])
    scene, left, right, report = out.result[4:]
    assert "naturally open" in scene and "naturally open" in right and "wide open" not in report
    assert f"Augen L/R {a} / {b}" in report and "wink" not in left


def test_wide_eyes_and_open_mouth_can_express_fear_without_a_smile(monkeypatch, tokenizers):
    fear = dict(expression="fear", intensity="intense", eyes_and_brows="", mouth_and_cheeks="",
                eye_left="wide open", eye_right="wide open", lips="open", brows="inner ends raised")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 1", fear)])
    scene, left, right, report = out.result[4:]
    assert "intense fear" in scene and "both eyes wide open" in left and "inner brows lifted" in left
    assert "an open mouth" in left and "smile" not in report and "fear" not in right


def test_anima_follow_swapped_expressions_without_inventing_exclusivity(monkeypatch, tokenizers):
    clip = RecordingClip(tokenizers["anima"])
    out, _ = run(monkeypatch, clip, [("Region 2", SMIRK), ("Region 1", WINK)])
    scene, left, right, _ = out.result[4:]
    assert "Only the one on the left winks" in scene and "The one on the right keeps both eyes open" in scene
    assert "wink" in left and "smirk" in right
    both, _ = run(monkeypatch, clip, [("Links", WINK), ("Rechts", WINK)])
    assert "Only the one" not in both.result[4] and both.result[4].count("wink") == 2


def test_written_exclusion_of_anime_signs_precedes_repair(monkeypatch, tokenizers):
    note = dict(WINK, anime_eyes="spiral eyes", anime_symbol="stars circling the head")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 2", note)],
                 scene="Zwei Frauen auf einer Bank. Rechts ohne Anime-Symbole.")
    assert "spiral eyes" not in out.result[7] and "stars circling" not in out.result[7]


@pytest.mark.parametrize("emotion, description, expected", [
    ("fear", "mouth slightly open with visible teeth, cheeks tense", "parted lips showing teeth"),
    ("surprise", "slightly parted lips, cheeks relaxed", "parted lips"),
    ("anger", "jaw tense, teeth visible", "parted lips showing teeth"),
])
def test_raised_corners_alone_do_not_make_fear_or_anger_smile(monkeypatch, tokenizers, emotion, description, expected):
    observed = dict(WINK, eye_left="open", eye_right="open", eyes_and_brows="wide open eyes",
                    mouth_and_cheeks=description, lips="parted", expression=emotion)
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 1", observed)])
    for text in out.result[4:6]:
        assert emotion in text and expected in text and "both eyes wide open" in text
        assert "smile" not in text and "wink" not in text


def test_laughing_squint_and_blushing_cheeks(monkeypatch, tokenizers):
    observed = dict(WINK, eye_left="open", eye_right="open", eyes_and_brows="eyes closed in a soft squint",
                    mouth_and_cheeks="wide smile, teeth visible, flushed cheeks", expression="joy")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 2", observed)])
    assert "both eyes closed" in out.result[6] and "flushed cheeks" in out.result[6]
    assert "toothy smile" in out.result[6] and "both eyes open" not in out.result[4]


def test_winking_with_tongue_out_is_distinct_from_a_grin(monkeypatch, tokenizers):
    observed = dict(WINK, mouth_and_cheeks="mouth open with tongue out, cheeks flushed")
    out, _ = run(monkeypatch, RecordingClip(tokenizers["krea2"]), [("Region 2", observed)])
    for text in (out.result[4], out.result[6]):
        assert "wink" in text and "tongue sticking out" in text and "toothy smile" not in text
