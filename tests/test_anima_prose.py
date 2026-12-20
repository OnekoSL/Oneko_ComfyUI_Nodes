import pytest

from Oneko_ComfyUI_Nodes.nodes.anima_prose import split_source_prose


PINK_WINTER = """A cinematic fashion photograph featuring a single elegant adult woman, captured in a full-body composition from a slightly low camera angle.

She has long flowing platinum-blonde hair, delicate facial features, bright blue eyes and glossy pink lips. She wears an extravagant oversized pink faux fur coat, a fitted rose-colored leather dress, matching thigh-high winter boots and elegant satin gloves.

She stands confidently in deep pink snow, one hand resting on her hip while the other gently adjusts her collar. A subtle playful smile appears on her face.

Fresh footprints and sparkling ice crystals cover the foreground. Behind her, a winding snowy road leads through a dense forest of towering pine trees covered in pastel pink snow.

Soft winter sunlight penetrates the branches, creating delicate rim lighting around her silhouette. Fine snowflakes drift through the cold air.

The color palette combines bubblegum pink, dusty rose, soft lavender and pearl white. Realistic fabric textures, individual fur fibers, natural skin details and subtle atmospheric depth create a luxurious winter fashion editorial."""


def test_pink_winter_recovers_the_entire_outfit_and_setting_without_repeating_the_subject():
    paragraphs = PINK_WINTER.split("\n\n")
    foreground, background = split_source_prose(PINK_WINTER)
    assert foreground == "\n\n".join(paragraphs[:3])
    assert background == "\n\n".join(paragraphs[3:])
    assert (foreground + background).count("woman") == 1


def test_setting_transition_beats_the_midpoint_within_one_paragraph():
    foreground = "A fox sleeps by the door."
    background = "Beyond the door, a long road curves into the forest. Lanterns hang from the branches."
    assert split_source_prose(f"{foreground} {background}") == (foreground, background)


@pytest.mark.parametrize("lettering", [
    '"Open.  Closed? @Ink_Pen\n\nscore_7"',
    '“Café_7. Open all night!”',
    "„Anfang. Ende.“",
    "'Room 2. Level B.'",
])
def test_lettering_is_opaque_to_sentence_and_tag_detection(lettering):
    foreground = f"Dr. Lee holds up a sign reading {lettering}."
    background = "Rain falls gently over the square."
    assert split_source_prose(f"  {foreground}\r\n\r\n{background}  ") == (foreground, background)


def test_budgets_are_hard_limits_and_never_cut_a_sentence():
    scene = "A red-haired painter works. The sun sets. Moonlight covers the rooftops."
    assert split_source_prose(scene, 5, 7) == (
        "A red-haired painter works.", "The sun sets. Moonlight covers the rooftops.",
    )
    assert split_source_prose(scene, 8, 4) == (
        "A red-haired painter works. The sun sets.", "Moonlight covers the rooftops.",
    )
    assert split_source_prose(scene, 7, 5) is None
    assert split_source_prose(scene, 4, 90) is None
    assert split_source_prose(scene, 140, 3) is None
    assert split_source_prose(scene, 5, 6) is None


@pytest.mark.parametrize("source", [
    None, "", "   ", "a red fox", "A lone wolf watches the snowy forest.",
    "red scarf, fox, mist, blue eyes, forest, midnight",
    "Blue sky, red hair, green eyes. A dark sky hangs overhead.",
    "A woman wears a coat. The forest behind her",
    'A train passes a sign reading "Station. Rain begins.',
    "An old road leads into the fog... The pines sway.",
    "Eine Frau steht in einem Wald. Schnee fällt leise.",
    "Please generate a landscape. The hills are green.",
    "A train approaches. Negative: avoid text and lettering.",
    "masterpiece, best quality, a red fox watches. Cool rain falls.",
    "A blue scarf falls, @artist. The sky turns dark.",
    "A bridge crosses a stream. The sign says score_8_up.",
    "1girl, solo, a woman in red. She carries a book.",
])
def test_unusable_or_ambiguous_source_defers_to_the_existing_fallback(source):
    assert split_source_prose(source) is None
