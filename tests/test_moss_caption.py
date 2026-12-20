import pytest

from Oneko_ComfyUI_Nodes.nodes.moss_caption import deduplicate_caption, refine_figure
from Oneko_ComfyUI_Nodes.nodes.ollama_prompt_refiner import _moss_prompt_parts
from Oneko_ComfyUI_Nodes.nodes.ollama_reference_prompt import _finish_scene


def test_pink_winter_keeps_camera_and_full_foreground_description():
    source = "A single elegant adult woman in a pink coat."
    camera = "captured in a full-body composition from a slightly low camera angle."
    foreground = "A single elegant adult woman with platinum-blonde hair stands confidently in a pink coat."
    background = "A winding road leads into a snowy forest."
    caption = (f"A cinematic fashion photograph featuring a single elegant adult woman {camera}"
               f"\n\n{foreground}\n\n{background}")
    expected = f"A cinematic fashion photograph {camera}\n\n{foreground}\n\n{background}"
    assert deduplicate_caption(caption, source) == expected
    assert deduplicate_caption(expected, source) == expected


def test_repeated_subject_retains_independent_details_and_quoted_text():
    inscription = '"One man poses.  One man smiles.\nCafé_7"'
    first = f"One man holds a sign reading {inscription}."
    caption = first + " One man wears a red scarf."
    assert deduplicate_caption(caption, "Ein Mann.") == first + " He wears a red scarf."


@pytest.mark.parametrize("source,caption", [
    ("Two women.", "A woman sits. A woman stands."),
    ("A woman and a man.", "A woman sits. A woman stands."),
    ("A snowy forest.", "A woman sits. A woman stands."),
    ("One woman.", "A woman sits. A woman stands beside another person."),
    ("One woman.", "A woman is on the left. A woman stands on the right."),
    ("One woman.", "A woman sits. A woman with a red scarf waves."),
    ("One woman.", "A woman sits. A young woman stands."),
    ("One woman.", "A portrait of a woman. A woman's hat lies nearby."),
    ("One woman.", "A sketch of a woman. A sketch of a woman is on the wall."),
    ("One woman.", "A woman sits. Snow falls. A woman smiles."),
    ("One woman.", "A woman holds a sign reading “A woman sits. A woman smiles.”"),
    ("One woman.", "A sign reads 'A woman sits. A woman smiles.'"),
    ("One woman.", "A pine tree glows. A pine tree stands by the trail."),
])
def test_ambiguous_distinct_and_quoted_mentions_are_untouched(source, caption):
    assert deduplicate_caption(caption, source) == caption


_WINTER = "Full-body photo. One adult woman stands in the snow wearing pink thigh-high winter boots."
_DRAFT = "One adult woman stands in the snow wearing pink knee-high winter boots."


def test_full_figure_has_one_outfit_and_visible_snow_below_both_feet():
    foreground = refine_figure(_WINTER, _DRAFT)
    assert "pink thigh-high winter boots with tall shafts covering most of her thighs" in foreground
    assert "knee-high" not in foreground
    assert "about four fifths" in foreground
    assert "space surrounds her head" in foreground
    assert "snow fills the foreground below the tips of both boots" in foreground
    assert refine_figure(_WINTER, foreground) == foreground
    assert _finish_scene(_DRAFT, "moss_image", _WINTER, False) == foreground


@pytest.mark.parametrize("height,expected", [
    ("knöchelhohe", "ankle boots ending at the ankles"),
    ("wadenhohe", "mid-calf boots reaching to mid-calf"),
    ("kniehohe", "knee-high boots reaching to the knees"),
    ("oberschenkelhohe", "thigh-high boots with tall shafts covering most of his thighs"),
])
def test_german_boot_height_does_not_change_sign_or_add_a_second_pair(height, expected):
    sign = '"Pink  Winter: knee-high boots"'
    source = f"Ein Mann trägt {height} Stiefel. Ein Schild zeigt {sign}."
    draft = f"One man wears boots. A sign reads {sign}."
    assert refine_figure(source, draft) == draft.replace("wears boots", f"wears {expected}")


@pytest.mark.parametrize("source", [
    "Full-body photograph of one woman sitting in the snow.",
    "Full-body photograph of one woman occupying half of the frame.",
    "Full-body photograph of one woman occupying 65% of the image height.",
    "Full-body photograph of two women.",
    "A close-up of one woman.",
    'One woman with a sign reading "Full body, thigh-high boots".',
])
def test_default_frame_requires_an_unambiguous_standing_figure(source):
    assert refine_figure(source, _DRAFT) == _DRAFT


def test_standing_figure_with_separate_boots_keeps_their_feet_in_frame():
    source = "Full-length photograph of one woman carrying thigh-high boots."
    result = refine_figure(source, "One woman holds a pair of boots.")
    assert "below both feet" in result
    assert result.count("boots") == 1
    assert "thigh-high" not in result


def test_refiner_applies_placement_and_style_without_truncating_the_foreground():
    long_draft = _DRAFT + " " + "Wind lifts her hair. " * 42 + "She smiles."
    anchor = "Full-body fashion photo."
    parts = dict(base_prompt=anchor, foreground_prompt=long_draft, background_prompt="A distant hill.")
    base, foreground, background = _moss_prompt_parts(
        "", "One adult woman in snow.", anchor, parts, placements=("Pink thigh-high winter boots.",)
    )
    assert (base, background) == (anchor, parts["background_prompt"])
    assert "thigh-high winter boots" in foreground
    assert "She smiles. Her entire figure" in foreground
    assert "both boots" in foreground


def test_missing_requested_boots_trigger_repair_before_adding_framing():
    with pytest.raises(ValueError, match="omitted requested thigh-high boots"):
        refine_figure(_WINTER, 'One woman stands on snow beside a sign reading "boots".')


def test_respect_continue_mode_and_explicit_length_constraints():
    result = _moss_prompt_parts("", _WINTER, "", {"foreground_prompt": _DRAFT}, "continue")
    assert result[1] == _DRAFT
    assert _finish_scene(_DRAFT, "moss_image", _WINTER, True) == _DRAFT
    assert _finish_scene(_DRAFT, "moss_image", _WINTER, False, constrained=True) == _DRAFT
