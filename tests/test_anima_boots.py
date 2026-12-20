import pytest

from Oneko_ComfyUI_Nodes.nodes.anima_boots import boot_height, reinforce_boot_height


@pytest.mark.parametrize("text, expected", [
    ("matching thigh-high winter boots", "thigh-high"),
    ("thigh high pink suede boots", "thigh-high"),
    ("1girl, thigh boots", "thigh-high"),
    ("Eine Frau in oberschenkelhohen Winterstiefeln.", "thigh-high"),
    ("Stiefel bis zur Mitte des Oberschenkels", "thigh-high"),
    ("thighhigh stockings, over-the-knee leather boots", "over-the-knee"),
    ("over the knee boots", "over-the-knee"),
    ("Overkneestiefel", "over-the-knee"),
    ("Overknees-Stiefel", "over-the-knee"),
    ("Stiefel bis über die Knie", "over-the-knee"),
    ("Wool tights and knee‑high leather boots.", "knee-high"),
    ("kniehohe Lederstiefel", "knee-high"),
    ("Stiefel, die bis zum Knie reichen", "knee-high"),
    ("Her bright red boots are knee-high.", "knee-high"),
    ("mid_calf snow boots", "mid-calf"),
    ("wadenhohe Stiefel", "mid-calf"),
    ("thigh-high stockings with black ankle boots", "ankle"),
    ("Knöchelstiefel", "ankle"),
    ("Keine kniehohen Stiefel, sondern Stiefeletten.", "ankle"),
    ('A sign says "knee-high boots". She wears ankle boots.', "ankle"),
    ("Ankle boots instead of thigh-high boots.", "ankle"),
])
def test_anima_boot_height_stays_attached_to_the_footwear(text, expected):
    assert boot_height(text) == expected


@pytest.mark.parametrize("text", [
    "thigh-high stockings and winter boots", "boots, knee-high socks", "knee-length dress and boots",
    "No thigh-high boots.", "Stiefel ohne Absatz", "A sign says „Overknees-Stiefel“.",
    "ankle boots and knee-high boots", "thigh high or knee high boots", "overknees", "gloves",
])
def test_anima_unknown_ambiguous_and_excluded_heights_are_left_alone(text):
    assert boot_height(text) == ""
    assert reinforce_boot_height(text, "A woman wears boots.") == "A woman wears boots."


def test_anima_pink_winter_keeps_one_outfit_and_distinguishes_framing():
    sentence = "One elegant adult woman wears matching thigh-high winter boots and elegant satin gloves."
    margin = " A strip of snow remains below the tips of both boots."
    expected = ("One elegant adult woman wears matching thigh-high winter boots with tall shafts "
                "covering most of her thighs and elegant satin gloves." + margin)
    assert reinforce_boot_height(sentence, sentence + margin) == expected
    assert reinforce_boot_height(sentence, expected) == expected
    assert boot_height(expected) == "thigh-high"


def test_anima_replaces_a_contradictory_height_without_leaving_two_lengths():
    source = "Eine Frau trägt oberschenkelhohe Stiefel."
    prose = "The woman wears a coat. Her red boots are knee-high."
    result = reinforce_boot_height(source, prose)
    assert result == "The woman wears a coat. Her red thigh-high boots reach to mid-thigh, well above the knees."
    assert reinforce_boot_height(source, result) == result


@pytest.mark.parametrize("height", ["thigh-high", "over-the-knee", "knee-high", "mid-calf", "ankle"])
def test_anima_reinforces_requested_height_without_changing_other_details(height):
    source = f"One woman in {height} winter boots."
    for adjective in ("", "knee-high "):
        prose = f'She wears black {adjective}winter boots. A sign reads "ankle boots".'
        out = reinforce_boot_height(source, prose)
        assert boot_height(out) == height
        assert f"black {height} winter boots" in out
        assert out.endswith('A sign reads "ankle boots".')
        assert out.count("boots") == prose.count("boots")
        assert reinforce_boot_height(source, out) == out


@pytest.mark.parametrize("source, prose", [
    ("One woman in thigh-high boots.", "She wears winter shoes."),
    ("One woman in thigh-high boots.", 'A sign reads "ankle boots".'),
    ("One woman in thigh-high boots.", "She wears no boots."),
    ("One woman in thigh-high boots.", "Snow below the tips of both boots."),
    ("One woman in thigh-high boots.", "Her boots stand next to a second pair of boots."),
    ("Two women in thigh-high boots.", "Two women pose in pink winter boots."),
    ("One woman in thigh-high boots.", "One woman stands beside a man in ankle boots."),
    ("A man and a woman in knee-high boots.", "A man with winter boots."),
])
def test_anima_cannot_add_or_reassign_a_pair_of_boots(source, prose):
    assert reinforce_boot_height(source, prose) == prose
