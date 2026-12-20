import pytest

from Oneko_ComfyUI_Nodes.nodes.moss_tags import TAG_GROUPS, compile_tags


def draft(general, **categories):
    return {**{key: [] for key in TAG_GROUPS}, "general": general, **categories}


def test_pink_winter_restores_single_person_count_at_start_of_general_tags():
    source = "A cinematic fashion photograph featuring a single elegant adult woman in pink snow."
    caption = "A full-body photograph of one adult woman in a pink coat."
    tags = draft("adult woman, pink coat, full body, snow", quality=["best quality"], meta=["highres"])
    assert compile_tags(tags, source, caption) == "best quality, highres, 1girl, solo, adult woman, pink coat, full body, snow"


def test_pink_winter_discards_generic_character_echo_but_keeps_more_specific_general_tag():
    source = "A cinematic fashion photograph featuring a single elegant adult woman."
    caption = "A single elegant adult woman in a pink coat."
    tags = draft("cinematic fashion photograph, full-body composition, elegant adult woman, pink coat",
                 quality=["best quality", "highres"], character=["adult woman"])
    assert compile_tags(tags, source, caption) == (
        "best quality, highres, 1girl, solo, cinematic fashion photograph, full-body composition, "
        "elegant adult woman, pink coat"
    )


@pytest.mark.parametrize("source, tags, expected", [
    ("Eine erwachsene Frau", "pink coat, 1girl, SOLO, solo", "1girl, solo, adult woman, pink coat"),
    ("Eine junge Frau", "woman, coat", "1girl, solo, woman, coat"),
    ("One adult man", "man, hat, snow", "1boy, solo, adult man, hat, snow"),
    ("1girl, solo, adult woman", "1girl, solo, adult woman, coat", "1girl, solo, adult woman, coat"),
    ("One person", "person, blue coat", "one person, solo, blue coat"),
    ("A girl", "1girl, red hat", "1girl, solo, red hat"),
    ("One boy", "winter coat", "1boy, solo, winter coat"),
])
def test_count_does_not_duplicate_age_gender_or_solo(source, tags, expected):
    assert compile_tags(draft(tags), source) == expected


def test_count_never_splits_a_positioned_subject_or_changes_lettering():
    source = 'One adult woman holds a sign reading "2girls, solo".'
    tags = 'single adult woman on the left, sign reading "2girls, solo" on the right'
    assert compile_tags(draft(tags), source) == tags


def test_wrong_category_cannot_duplicate_count_or_adult_descriptor():
    source = "1girl, solo, adult woman, snow"
    tags = draft("1girl, snow", meta=["highres", "solo"], character=["1girl", "adult woman"])
    assert compile_tags(tags, source) == "highres, 1girl, solo, adult woman, snow"


def test_quoted_age_is_not_an_age_tag_and_the_position_stays_attached():
    tags = draft('single woman on the left, sign reading "adult, solo"')
    source = 'One adult woman holds a sign reading "adult, solo".'
    assert compile_tags(tags, source) == 'adult, single woman on the left, sign reading "adult, solo"'


@pytest.mark.parametrize("source", [
    "Two women", "One woman with a man", "A woman beside a child", "One person in a crowd",
    "No woman in the scene", 'A sign reading "one woman"', "A pink winter forest",
    "A woman and a photographer", "Eine Frau und ihr Vater", "A woman with her mother",
])
def test_generated_caption_cannot_turn_an_ambiguous_or_multi_person_request_into_solo(source):
    assert compile_tags(draft("pink coat, snow"), source, "One woman.") == "pink coat, snow"


@pytest.mark.parametrize("tags", ["2girls, snow", "solo, two women", "1girl, 1boy, winter", "man, red coat"])
def test_contradictory_count_is_rejected_for_repair_before_adding_solo(tags):
    with pytest.raises(ValueError):
        compile_tags(draft(tags), "One woman.")


def test_generated_caption_is_not_evidence_for_fixed_tags():
    tags = draft("blue coat, snow", year=["year 2001"], artist=["@test"])
    result = compile_tags(tags, "One woman.", "One woman. @test, year 2001")
    assert result == "1girl, solo, blue coat, snow"
