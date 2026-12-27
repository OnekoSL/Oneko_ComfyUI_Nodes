import pytest

from Oneko_ComfyUI_Nodes.nodes import ollama_prompt_refiner as refiner
from Oneko_ComfyUI_Nodes.nodes.anima_details import frame_full_body, missing_details
from Oneko_ComfyUI_Nodes.nodes.anima_prose import split_source_prose
from Oneko_ComfyUI_Nodes.nodes.ollama_reference_prompt import _finish_scene
from tests.test_anima_prose import PINK_WINTER


OLD_TAGS = "masterpiece, best quality cinematic fashion photograph of a single elegant adult woman"
TAGS = ("masterpiece, best quality, 1girl, solo, full body, long shot, feet in frame, "
        "thighhigh boots, low angle, fashion photography")


def refine(source=PINK_WINTER, *, tags=OLD_TAGS, front="A woman stands in a pink coat.",
           back="Behind her a road leads into a forest.", mode="adaptive", anchor=""):
    data = dict(base_prompt=tags, foreground_prompt=front, background_prompt=back,
                negative="low quality", report="One scene.")
    return refiner._postprocess_result(data, "anima", source, anchor, fallback_mode=mode)


@pytest.mark.parametrize("offline", [False, True])
def test_anima_pink_winter_recovers_details_and_framing(offline):
    if offline:
        result = refiner._local_fallback_result("anima", PINK_WINTER, "", 430, "offline")
        assert "foreground=source restored + framing" in result[2]
    else:
        result = refine()
    positive, _, _, base, foreground, background = result
    assert base == TAGS
    assert positive.count("woman") == positive.count("best quality") == 1
    assert "matching thigh-high winter boots with tall shafts covering most of her thighs and elegant satin gloves" in foreground
    assert "three quarters of the image height" in foreground
    assert "snow fills the foreground below the tips of both boots" in foreground
    assert "low camera angle" in foreground and "soft lavender and pearl white" in background
    assert "adult woman" not in background
    assert refiner._word_count(foreground) <= 140 and refiner._word_count(background) <= 90
    assert refiner._word_count(positive) <= 260
    assert refine(tags=base, front=foreground, back=background)[0] == positive


def test_anima_controller_keeps_anchor_and_complete_model_caption():
    source = "A woman wears a blue coat. Rain falls in a forest."
    front, back = "A woman in a blue coat walks down a path.", "Warm light filters through wet branches."
    result = refine(source, anchor="@Ink_Pen, watercolor", front=front, back=back)
    assert result[3:] == ("@ink pen, watercolor", front, back)


def test_anima_recovery_keeps_control_line_out_of_the_caption():
    source = "score_7, @Ink_Pen\n" + PINK_WINTER
    result = refiner._local_fallback_result("anima", source, "", 430, "offline")
    assert "score_7, @ink pen" in result[3]
    assert "satin gloves" in result[4]
    assert "score" not in result[4] and "@" not in result[4]


def test_anima_continue_skips_detail_reconstruction_and_marks_conflict():
    result = refine(tags="2girls, group", mode="continue")
    assert "Warning: Subject count changed" in result[2]
    assert result[4] == "A woman stands in a pink coat."
    assert "boots" not in result[0]


@pytest.mark.parametrize("mode", ["adaptive", "strict"])
def test_anima_conflicting_tags_reach_repair_before_cleanup(mode):
    with pytest.raises(ValueError, match="Subject count changed"):
        refine(tags="2girls, group", mode=mode)


def test_anima_short_source_missing_clothing_requests_repair():
    with pytest.raises(ValueError, match="boot, glove"):
        refine("A woman in a pink coat with boots and gloves", tags="watercolor")


def test_anima_camera_detail_can_be_in_the_normalized_header():
    result = refine("low angle, pink coat, 1girl", tags="1girl, low angle")
    assert "low angle" in result[3]


def test_anima_recovery_never_promotes_prompt_instructions_to_scenery():
    assert split_source_prose("A woman in a red coat. Make a clean new prompt in English.") is None


def test_anima_multiple_placements_count_together_for_camera_and_tags():
    data = dict(base_prompt="1girl, 1boy", foreground_prompt="A woman and a man stand on the bridge.",
                background_prompt="Water flows beneath the bridge.", negative="", report="Both people.")
    result = refiner._postprocess_result(
        data, "anima", "One woman stands on the left, full body.", "", placements=("A man waves on the right.",)
    )
    assert "solo" not in result[3] and "both feet" not in result[4]


def test_anima_separate_people_do_not_become_a_single_figure():
    result = refine("Two women on a bridge.", tags="2girls", front="A woman waves on the left.",
                    back="Her twin smiles at her from the right.")
    assert "2girls" in result[3]


@pytest.mark.parametrize("source,caption,expected", [
    ('A sign says "red gloves" near a blue door.', "A blue door.", []),
    ("A sign says 'red gloves' near a blue door.", "A blue door.", []),
    ("Eine Frau hat ein Boot.", "A woman has a boat.", []),
    ("Mitten in einem Wald steht eine blonde Frau.", "A blonde woman in a forest.", []),
    ("Mitten im Wald", "In the forest", []),
    ("Mitten auf der Straße liegt ein roter Mantel.", "A street.", ["coat"]),
    ("A red mitten in the snow.", "Red snow.", ["mitten"]),
    ("Eine Frau mitten im Wald, red mittens", "A woman in a red coat.", ["mitten"]),
    ("A wool mitten.", "Wool mittens.", []),
    ("Eine Frau mit Stiefeln und Handschuhen.", "A woman in boots.", ["glove"]),
    ("A woman without red gloves.", "A woman.", []),
    ("Boots and gloves.", "Boots but no gloves.", ["glove"]),
    ("Gold shoes and grey woollen scarves.", "Golden shoes and gray wool scarves.", []),
    ("Low camera angle, a pink faux fur coat.", "From below, a pink fur coat.", ["faux fur"]),
    ("Satin gloves and a red leather dress.", "Gloves and a red dress.", ["leather", "satin"]),
])
def test_anima_detail_comparison(source, caption, expected):
    assert missing_details(source, caption) == expected


@pytest.mark.parametrize("source", [
    "A woman in a full-length coat.", "A woman holds a sign marked “full body”.",
    "One woman sits on a wall, full body.", "Two women stand in a field, full body.",
    "A full-body shot of a man swimming.", "A man with a child, full body.",
    "One woman on each side, full body.",
])
def test_anima_no_unrequested_standing_pose(source):
    assert frame_full_body(source, source) == source


def test_anima_margins_preserve_the_scene_and_word_budget():
    scene = "A full-body photograph of one man standing on a hill."
    framed = frame_full_body(scene, scene)
    assert "ground fills the foreground below both feet" in framed and "boots" not in framed and "snow" not in framed
    assert frame_full_body(scene, framed) == framed
    assert frame_full_body(scene, scene, limit=12) == scene


@pytest.mark.parametrize("requested,tag,clarification", [
    ("thigh-high", "thighhigh boots", "covering most of her thighs"),
    ("over-the-knee", "over-the-knee boots", "reaching above the knees"),
    ("knee-high", "knee-high boots", "reaching to the knees"),
    ("mid-calf", "mid-calf boots", "reaching to mid-calf"),
    ("ankle", "ankle boots", "ending at the ankles"),
])
def test_anima_both_nodes_keep_the_requested_shaft_height(requested, tag, clarification):
    source = f"A full-body view of a woman wearing {requested} boots."
    front = "A woman wears black leather boots."
    header = "masterpiece, best quality, 1girl, solo, full body, long shot, feet in frame"
    outputs = (refine(source, tags=header, front=front)[0],
               _finish_scene(header + "\n" + front, "anima", source, False))
    for prompt in outputs:
        assert tag in prompt.splitlines()[0].split(", ")
        assert clarification in prompt
        assert prompt.count("feet in frame") == prompt.count("long shot") == 1
        assert "below the tips of both boots" in prompt


def test_anima_corrects_generated_shaft_height_before_validation():
    source = "A full-body photograph of one man in ankle boots."
    result = refine(source, tags="1boy, full body, cropped feet, thigh-high boots", front="One man wears thigh-high boots.")
    assert "ankle boots" in result[3] and "ending at the ankles" in result[4]
    assert "thigh" not in result[0]
    assert "cropped feet" not in result[3]


def test_anima_absent_height_is_not_guessed_and_anchor_has_priority():
    source = "A full-body view of one woman in winter boots."
    front = "One woman stands on the road in winter boots."
    result = refine(source, tags="watercolor", front=front, anchor="watercolor, @ink_pen")
    assert result[3] == "watercolor, @ink pen"
    assert "thigh" not in result[0] and "below the tips of both boots" in result[4]


def test_anima_respects_explicit_framing_constraints():
    source = "Full body, one man fills the frame."
    result = refine(source, tags="1boy, full body", front="One man stands on a bridge.")
    assert "long shot" not in result[3] and "three quarters" not in result[4]
    source = "A full-body view of a woman. Leave space above her head and below both feet."
    assert frame_full_body(source, source) == source


def test_anima_reference_clean_header_without_changing_scene_or_compact_length():
    source = "A full-body view of a single adult woman in a pink coat."
    front = "A woman in a pink coat stands in the forest."
    prompt = OLD_TAGS + "\n" + front
    caption = _finish_scene(prompt, "anima", source, False)
    assert caption.startswith("masterpiece, best quality, 1girl, solo, full body, long shot, feet in frame, "
                              "fashion photography\n" + front)
    assert "below both feet" in caption
    assert _finish_scene(front, "anima", source, False, constrained=True) == front
    assert _finish_scene(front, "anima", source, True) == front


def test_anima_reference_normalizes_long_header_from_gemma_and_keeps_body():
    source = "A full-body fashion photograph of one woman wearing a pink coat and satin gloves."
    tags = ("cinematic fashion photograph, full-body shot, elegant adult woman, bright blue eyes, "
            "extravagant oversized pink faux fur coat, elegant satin gloves @artist, 1 person, medium style tags")
    prose = ("One elegant adult woman has bright blue eyes. She wears an extravagant oversized pink faux fur coat "
             "and elegant satin gloves. " + "Snowflakes drift through the cold air. " * 22).strip()
    result = _finish_scene(tags + "\n" + prose, "anima", source, False)
    assert result.splitlines()[0] == "1girl, solo, full body, long shot, feet in frame, fashion photography"
    assert prose in result and result.count("satin gloves") == 1
    assert "below both feet" in result and "@artist" not in result


def test_anima_reference_retries_a_bare_list_without_prose():
    with pytest.raises(ValueError, match="English sentences"):
        _finish_scene("masterpiece, best quality, 1girl, solo, flowers, rain", "anima", "One woman.", False)


def test_anima_reference_checks_notes_independently():
    fields = dict(prompt="One woman in red boots.", word_salad="One woman waits at a station.",
                  style_anchor="watercolor", left="", right="", top="", bottom="")
    with pytest.raises(ValueError, match="boot"):
        _finish_scene(fields.copy(), "anima", fields["prompt"], False)
    fields["left"] = "She wears red boots."
    assert _finish_scene(fields.copy(), "anima", fields["prompt"], False) == fields
    with pytest.raises(ValueError, match="Subject count changed"):
        _finish_scene(dict(fields, style_anchor="2girls, group"), "anima", fields["prompt"], False)
