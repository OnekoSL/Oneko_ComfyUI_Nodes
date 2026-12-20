import sys
import unittest
from pathlib import Path


from tests.paths import COMFY_ROOT, ONEKO_ROOT
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from Oneko_ComfyUI_Nodes.nodes import ollama_prompt_refiner as refiner


def anima_result(foreground, background, word_salad="archivist crystal workshop rain", style_anchor=""):
    return refiner._postprocess_result(
        {
            "base_prompt": "masterpiece, best quality, score_9, score_8_up, score_7_up",
            "foreground_prompt": foreground,
            "background_prompt": background,
            "negative": "bad anatomy",
            "report": "Kept the archivist and workshop concept.",
        },
        "anima",
        word_salad,
        style_anchor,
        430,
    )


class AnimaNaturalPromptTests(unittest.TestCase):
    def test_station_does_not_become_an_airport_and_short_background_survives(self):
        source = "Two women wait at a station. Mira wears a red scarf. Ava wears a green hat."
        prompt = refiner._build_generation_prompt("anima", source, "", 430)
        self.assertNotIn("airport", prompt)
        self.assertNotIn("clean linework", prompt)
        result = anima_result(source, "Soft rain falls.", word_salad=source)
        self.assertIn("Mira wears a red scarf.", result[4])
        self.assertEqual(result[5], "Soft rain falls.")

    def test_background_candidates_do_not_turn_word_fragments_into_rooms(self):
        for source in ("botanist beside a greenhouse", "mushrooms", "warehouse"):
            with self.subTest(source=source):
                candidates = refiner._candidate_data("anima", source, "")
                self.assertNotIn("sofa", candidates["background_candidates"])
                self.assertNotIn("curtains", candidates["background_candidates"])

    def test_expansions_still_recognize_real_words_and_separated_tags(self):
        for source in ("living_room", "living-room", "living room", "house"):
            with self.subTest(source=source):
                self.assertIn("sofa", refiner._tag_profile_background_preset_tags([source]))
        self.assertNotIn("lion_focus", refiner._expand_tags_from_terms(["dandelion"], refiner.FOREGROUND_EXPANSIONS))
        self.assertIn("lion_focus", refiner._expand_tags_from_terms(["a lion"], refiner.FOREGROUND_EXPANSIONS))

    def test_natural_prompt_starts_with_quality_tags_and_fits_target_length(self):
        result = anima_result(
            "A silver-haired archivist opens a sealed book beside a quiet brass machine. "
            "She watches a blue crystal with careful attention. "
            "Her dark coat has silver seams and worn leather straps. "
            "One hand protects the crystal while the other steadies the book. "
            "Small tools and glass bottles surround her working space. "
            "Her balanced posture shows patience and controlled tension.",
            "Three glass bottles stand beside a copper lamp. "
            "Tall windows reveal a rainy city beyond the workshop. "
            "Warm light creates soft shadows across the wooden room. "
            "Her cautious smile makes the quiet scene feel hopeful and mysterious.",
        )
        positive, _, _, base, foreground, background = result
        self.assertEqual(base, "masterpiece, best quality")
        self.assertTrue(positive.startswith(base + "\n\n"))
        self.assertLessEqual(refiner._word_count(positive), refiner.ANIMA_POSITIVE_WORD_RANGE[1])
        self.assertIn("A silver-haired archivist opens a sealed book", foreground)
        self.assertIn("Three glass bottles stand beside a copper lamp", background)
        self.assertTrue(background.endswith("Her cautious smile makes the quiet scene feel hopeful and mysterious."))
        self.assertLess(positive.index("A silver-haired archivist"), positive.index("Three glass bottles"))
        self.assertNotIn("built around", positive)

    def test_short_answer_is_preserved_without_standard_padding(self):
        positive, _, _, _, foreground, background = anima_result(
            "A mage holds a crystal. She studies its light.",
            "A workshop surrounds her. The room feels calm.",
        )
        self.assertEqual(foreground, "A mage holds a crystal. She studies its light.")
        self.assertEqual(background, "A workshop surrounds her. The room feels calm.")
        self.assertLess(refiner._word_count(positive), refiner.ANIMA_POSITIVE_WORD_RANGE[0])

    def test_long_answer_is_trimmed_at_sentence_boundaries(self):
        foreground = " ".join(
            f"The heroine examines artifact {index} while careful blue light reveals its engraved metal surface."
            for index in range(20)
        )
        background = " ".join(
            f"Workshop shelf {index} holds glass tools beneath a warm lamp and drifting silver dust."
            for index in range(14)
        ) + " Her steady expression gives the crowded room a calm and hopeful mood."
        positive, _, _, _, foreground_result, background_result = anima_result(foreground, background)
        self.assertLessEqual(refiner._word_count(positive), refiner.ANIMA_POSITIVE_WORD_RANGE[1])
        self.assertTrue(foreground_result.endswith("."))
        self.assertTrue(background_result.endswith("."))
        self.assertIn("Workshop shelf 0 holds glass tools", background_result)

    def test_safety_tags_are_source_controlled(self):
        safe_base = anima_result("A mage studies a crystal. She turns a page.", "A lamp lights the room. The mood feels calm.")[3]
        nsfw_base = anima_result(
            "A mage studies a crystal. She turns a page.",
            "A lamp lights the room. The mood feels tense.",
            style_anchor="nsfw",
        )[3]
        self.assertNotIn("nsfw", safe_base)
        self.assertIn("nsfw", nsfw_base)

    def test_style_anchor_controls_anima_base_prefix(self):
        anchor = "masterpiece, best quality, anime illustration, cinematic lighting, clean linework, detailed materials"
        positive, _, _, base, _, _ = anima_result(
            "A red-haired woman stands beside a tiled wall.",
            "Cool room light falls across simple wall tiles. The mood feels tense.",
            word_salad="red hair tiled wall nsfw explicit",
            style_anchor=anchor,
        )
        self.assertTrue(base.startswith(anchor))
        self.assertIn("nsfw", base)
        self.assertIn("explicit", base)
        self.assertNotIn("score_9", base)
        self.assertEqual(base.count("masterpiece"), 1)
        self.assertEqual(base.count("best quality"), 1)
        self.assertEqual(base.count("clean linework"), 1)
        self.assertTrue(positive.startswith(base + "\n\n"))

    def test_only_user_controls_survive_generated_scores_and_artists_across_modes(self):
        source = "winter forest, @A_B, score_7, year_2025, safe"
        data = {
            "base_prompt": "masterpiece, best_quality, score_8_up, score_9, score_12, year 2000, "
                           "nsfw, @imaginary, @A_B, digital_art",
            "foreground_prompt": "Three tall pines bend in the winter wind.",
            "background_prompt": "A distant snowfield reflects the evening light.",
            "negative": "bad_anatomy, score_2, score_3_up, blurry, @imaginary, nsfw",
            "report": "Kept the winter forest.",
        }
        for mode in refiner.FALLBACK_MODES:
            with self.subTest(mode=mode):
                positive, negative, _, base, _, _ = refiner._postprocess_result(
                    data, "anima", source, "", fallback_mode=mode,
                )
                self.assertEqual(base.count("@a b"), 1)
                self.assertEqual(base.count("score_"), 1)
                self.assertIn("score_7, year 2025, safe, @a b", base)
                self.assertIn("digital art", base)
                self.assertNotIn("year 2000", base)
                self.assertNotIn("nsfw", positive + negative)
                self.assertNotIn("imaginary", positive + negative)
                self.assertNotIn("score", negative)
                self.assertIn("bad anatomy", negative)
                self.assertIn("chromatic aberration", negative)

    def test_anchor_is_normalized_without_injecting_any_default_tags(self):
        base = refiner._anima_base_prompt_from_provided(
            "@invented, score_9, safe", "forest, @A_B",
            "year 1999, score_4, score_8_up, @A_B, traditional_media",
        )
        self.assertEqual(base, "year 1999, score_4, @a b, traditional media")

    def test_quoted_lettering_and_scene_words_do_not_create_controls(self):
        source = 'A bank safe bears a sign reading "@Handle_24, score_8".'
        positive, _, _, base, foreground, _ = anima_result(
            source, "Warm light catches the door hinges in the vault.", word_salad=source,
        )
        self.assertEqual(base, "masterpiece, best quality")
        self.assertEqual(foreground, source)
        self.assertEqual(positive.count("@Handle_24"), 1)

    def test_invented_artist_handle_is_not_kept_in_the_scene(self):
        foreground = "A landscape by @invented_artist shows a valley in sunlight."
        result = anima_result(foreground, "A winding path leads into the distance.", word_salad="valley")
        self.assertEqual(result[4], "A landscape shows a valley in sunlight.")

    def test_control_tags_remain_in_base_only_during_local_recovery(self):
        source = "year 2022, @Ink_Pen, score_5, snowy mountains over a lake"
        local = refiner._local_fallback_result("anima", source, "", 430, "invalid response")
        partial = refiner._continue_result(
            "anima", source, "",
            [("initial", '{"base_prompt": "score_7_up, nsfw, @invented, watercolor"}')],
            "invalid response",
        )
        for result in (local, partial):
            with self.subTest(base=result[3]):
                self.assertIn("year 2022, score_5, @ink pen", result[3])
                self.assertNotIn("nsfw", result[3])
                self.assertNotIn("invented", result[0])
                self.assertNotIn("score_7_up", result[0])
                self.assertIn("mountains", result[4])
                for tag in ("ink", "@", "score", "2022"):
                    self.assertNotIn(tag, (result[4] + result[5]).lower())

    def test_generation_hints_preserve_artist_and_avoid_pony_controls(self):
        prompt = refiner._build_generation_prompt("anima", "a forest, @Soft_Pen, year 2020", "", 430)
        self.assertIn("fixed_base_tags: masterpiece, best quality, year 2020, @soft pen", prompt)
        self.assertNotIn("score_8_up", prompt)
        self.assertNotIn("180 to 260", prompt)
        self.assertIn("For multiple characters", prompt)
        self.assertIn("do not add a character", prompt)
        tags = refiner._candidate_data("anima", "a forest, @Soft_Pen", "")["foreground_candidates"]
        self.assertNotIn("soft_pen", tags)

    def test_anima_fallback_does_not_turn_meta_tags_into_subject(self):
        positive = anima_result(
            "",
            "",
            word_salad="year 1988 newest nsfw explicit young woman long red hair blue bandana tiled wall ropes",
            style_anchor="masterpiece, best quality, anime illustration, clean linework",
        )[0]
        self.assertIn("The main subject combines young, woman, long, red", positive)
        self.assertNotIn("The main figure reflects", positive)
        self.assertNotIn("built around year", positive)
        self.assertNotIn("built around", positive)
        self.assertNotIn("year, newest, nsfw", positive)
        self.assertNotIn("nsfw, and explicit, with a clear", positive)

    def test_ai_first_anima_beach_prompt_is_preserved(self):
        positive, _, _, _, foreground, background = anima_result(
            "The main figure stands on a summer beach, wearing a swimsuit and smiling with amusement. "
            "The expression is soft and features raised brows and a pleased smirk. "
            "Her copper red hair is long and wavy, cascading down her back. "
            "She holds a cooking spoon in one hand, its smooth surface reflecting sunlight. "
            "The other hand rests on a cactus pot, decorated with intricate weave patterns. "
            "A bright red drink sits nearby on a small table.",
            "The beach stretches out behind the figure, soft sand contrasting with the turquoise water of the ocean. "
            "Distant city rooftops rise above the horizon, creating a hazy outline against the clear blue sky. "
            "A warm sun bathes everything in golden light, casting long shadows from palm trees and scattered beach umbrellas. "
            "Her amused expression gives the still summer scene a playful calm.",
            word_salad="guro outdoor summer swimsuit beach cactus pot cooking spoon red drink copper hair",
        )
        self.assertIn("The main figure stands on a summer beach", foreground)
        self.assertIn("Her copper red hair is long and wavy", foreground)
        self.assertIn("The beach stretches out behind the figure", background)
        self.assertIn("Distant city rooftops rise above the horizon", background)
        self.assertNotIn("built around", positive)
        self.assertNotIn("final mood joins", positive)
        self.assertNotIn("The scene should feel", positive)

    def test_anima_labels_are_stripped_without_rewriting_content(self):
        positive, _, _, _, foreground, background = anima_result(
            "foreground_prompt: A red-haired swimmer holds a spoon beside a cactus pot. "
            "She smiles softly while sunlight catches the spoon.",
            "background_prompt: A quiet beach spreads behind her with umbrellas and blue water. "
            "The warm light keeps the moment relaxed.",
        )
        self.assertTrue(foreground.startswith("A red-haired swimmer holds a spoon"))
        self.assertTrue(background.startswith("A quiet beach spreads behind her"))
        self.assertNotIn("foreground_prompt", positive)
        self.assertNotIn("background_prompt", positive)

    def test_other_profile_instructions_remain_profile_specific(self):
        self.assertIn("Write tag tokens only", refiner._target_profile_instructions("pony_v6", 430))
        z_image = refiner._target_profile_instructions("z_image", 430)
        self.assertIn("300 to 360 words", z_image)
        self.assertNotIn("360 to 440 words", z_image)
        self.assertIn("style_cluster_430", refiner._target_profile_instructions("pony_v7", 430))


if __name__ == "__main__":
    unittest.main()
