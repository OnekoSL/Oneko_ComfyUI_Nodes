import pytest

from Oneko_ComfyUI_Nodes.nodes.anima_tags import clean_generated_tags, validate_anima_counts, wants_full_body


PINK = (
    "A cinematic fashion photograph featuring a single elegant adult woman, captured in a full-body "
    "composition from a slightly low camera angle. One hand rests on her hip while the other adjusts her collar."
)
FOREGROUND = "A full-body composition featuring an elegant adult woman in a pink coat."


def test_anima_real_glued_quality_and_duplicate_introduction_become_short_tag_line():
    raw = ["masterpiece", "best quality cinematic fashion photograph of a single elegant adult woman"]
    expected = ["masterpiece", "best quality", "1girl", "solo", "full body", "low angle", "fashion photography"]
    clean = clean_generated_tags(raw, PINK, FOREGROUND)
    assert clean == expected
    assert clean_generated_tags([*clean, "best_quality", "full-body composition", "adult woman"], PINK, FOREGROUND) == clean
    validate_anima_counts(", ".join(clean), FOREGROUND, "Pink snow falls.", PINK)


@pytest.mark.parametrize("tags, foreground, background, source", [
    ("2girls, group", FOREGROUND, "", PINK),
    ("2girls, group", "One woman stands on a bridge.", "", ""),
    ("1girl, solo", "Two women stand on a bridge.", "", "A bridge."),
    (["1girl", "solo"], "One woman waves.", "Another woman walks past.", PINK),
    ("masterpiece", "A second woman stands nearby.", "", PINK),
    ("masterpiece", "One woman in a coat.", "A man stands in the forest.", PINK),
    ("1girl, solo", "One woman on each side.", "", "Two women."),
    ("2girls", "One woman waves.", "", "Eine einzige Frau am Bahnhof."),
    ("1boy", "One man waves.", "", "Zwei Männer auf einer Brücke."),
])
def test_anima_count_conflicts_in_either_branch_reach_repair(tags, foreground, background, source):
    with pytest.raises(ValueError, match="Subject count changed"):
        validate_anima_counts(tags, foreground, background, source)


@pytest.mark.parametrize("tags, foreground, background, source", [
    ("1girl, solo", FOREGROUND, 'A sign reads "Two women, 2girls, another woman".', PINK),
    ("1girl, solo", FOREGROUND, "Without a second woman, another tree behind her.", PINK),
    ("1girl, solo", "A woman holds a sign reading „2girls, group“.", "A group of trees.", PINK),
    ("2girls", "One woman stands on the left.", "The other sits on a bench.", "Two women."),
    ("2girls", "One woman on each side.", "", "Two women."),
    ("2girls", "One woman waves.", "A second woman walks past.", "Two women."),
    ("1girl, 1boy", "A woman and a man exchange a letter.", "", "Two people."),
    ("1girl, 1boy", "One woman with her son.", "", "A woman and her son."),
    ("1girl, 1boy", "One woman and one man.", "", "One man and one woman."),
    ("1girl", "A woman and a man.", "", "Two people."),
    ("watercolor", "Three ducks.", "Two trees flank a lake.", "A lake."),
])
def test_anima_count_guard_ignores_lettering_and_preserves_groups(tags, foreground, background, source):
    validate_anima_counts(tags, foreground, background, source)


@pytest.mark.parametrize("text", [
    "Ganzkörperaufnahme einer Frau", "Full body, forest", "Full-length shot", "head to toe", "von Kopf bis Fuß",
])
def test_anima_explicit_full_body_framing(text):
    assert wants_full_body(text)


@pytest.mark.parametrize("text", [
    "Not a full body shot", "Keine Ganzkörperaufnahme", "Without a full-length shot",
    'A sign reading "full body"', "A full-length pink coat", "A full-body suit", "Ein Ganzkörperanzug",
])
def test_anima_clothing_lettering_and_negation_are_not_framing(text):
    assert not wants_full_body(text)


def test_anima_simple_styles_survive_without_invented_artist_or_unrequested_subject():
    assert clean_generated_tags(["best quality watercolor", "artist: invented", "ink wash"], "A lake.", "Rain.") == [
        "best quality", "watercolor", "ink wash",
    ]
    assert clean_generated_tags(["watercolor", "ink wash"], "One man.", "A man paints.") == ["watercolor", "ink wash"]
    assert clean_generated_tags(["portrait of a woman"], "A landscape.", "A lake.") == ["portrait of a woman"]
    assert clean_generated_tags([], PINK, "") == []


def test_anima_tags_accept_numeric_subject_and_do_not_turn_two_people_into_solo():
    assert clean_generated_tags(["ink wash"], "1girl, solo, full body", "An adult woman stands.") == [
        "1girl", "solo", "full body", "ink wash",
    ]
    assert clean_generated_tags(["2girls", "ink wash"], "Two women, full body.", "Two women stand.") == [
        "2girls", "ink wash",
    ]
