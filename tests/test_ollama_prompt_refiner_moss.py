import json
import sys
import unittest
from unittest import mock

from tests.paths import COMFY_ROOT

if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from Oneko_ComfyUI_Nodes.nodes import ollama_prompt_refiner as refiner


LABEL = '"Grüße: Café_7 — 20%"'
SOURCE = (
    'One red fox stands beside three blue glass bottles. '
    f'A brass sign reads {LABEL}. '
    'Two white birds perch to the left of a wooden arch behind the fox.'
)
ANCHOR = 'Soft watercolor illustration'


def values(**overrides):
    result = {
        'base_prompt': 'Soft watercolor illustration with gentle morning light.',
        'foreground_prompt': (
            'One red fox stands beside three blue glass bottles. '
            f'A brass sign reads {LABEL}.'
        ),
        'background_prompt': 'Two white birds perch to the left of a wooden arch behind the fox.',
        'negative': '',
        'report': 'Preserved the fox, counted objects, positions, and sign lettering.',
    }
    result.update(overrides)
    return result


def refine_kwargs(**overrides):
    result = {
        'word_salad': SOURCE,
        'ollama_url': 'http://127.0.0.1:11434',
        'ollama_model': 'test-model',
        'target_profile': 'moss_image',
        'seed': 31,
        'temperature': 0.4,
        'top_p': 0.9,
        'style_cluster': 430,
        'timeout_seconds': 30,
        'context_length': 8192,
        'style_anchor': ANCHOR,
        'fallback_mode': 'adaptive',
        'pipeline_mode': 'single',
        'unload_after_run': False,
    }
    result.update(overrides)
    return result


def passthrough_language(word_salad, left, right, top, bottom, *_args):
    return refiner._language_source_values(word_salad, left, right, top, bottom), 'english', False


class MossPromptProfileTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(refiner, '_prepare_language_inputs', side_effect=passthrough_language)
        patcher.start()
        self.addCleanup(patcher.stop)

    def postprocess(self, response=None, source=SOURCE, anchor=ANCHOR, mode='adaptive'):
        return refiner._postprocess_result(
            response if response is not None else values(),
            'moss_image', source, anchor, 430, fallback_mode=mode,
        )

    def test_profile_is_appended_and_existing_interface_contract_is_unchanged(self):
        old_profiles = ('pony_v6', 'illustrious', 'pony_v7', 'z_image', 'anima', 'wan2_2_video', 'krea2')
        self.assertEqual(refiner.TARGET_PROFILES, (*old_profiles, 'moss_image'))
        with mock.patch.object(refiner, '_available_ollama_models', return_value=['test-model']):
            profile, options = refiner.OnekoOllamaPromptRefiner.INPUT_TYPES()['required']['target_profile']
        self.assertEqual(profile, refiner.TARGET_PROFILES)
        self.assertEqual(options['default'], 'pony_v7')
        self.assertEqual(refiner._normalize_target_profile('moss_image'), 'moss_image')
        self.assertEqual(refiner.OnekoOllamaPromptRefiner.RETURN_NAMES,
                         ('positive', 'negative', 'report', 'base_prompt', 'foreground_prompt',
                          'background_prompt', 'plan_json', 'review_json'))
        self.assertEqual(refiner.OnekoOllamaPromptRefiner.RETURN_TYPES, ('STRING',) * 8)

    def test_moss_generation_has_no_foreign_word_budget_or_sample_scene(self):
        prompt = refiner._build_generation_prompt('moss_image', SOURCE, ANCHOR, 430)
        self.assertIn('MOSS', prompt)
        self.assertIn(SOURCE, prompt)
        self.assertIn(ANCHOR, prompt)
        for foreign_budget in ('300 to 360', '140 to 165', '105 to 125'):
            self.assertNotIn(foreign_budget, prompt)
        for motif in ('copper-haired archivist', 'narrow wooden workshop', 'rain-streaked window'):
            self.assertNotIn(motif, prompt.lower())
        self.assertEqual(refiner._candidate_few_shot_example('moss_image', SOURCE, ANCHOR), '')

    def test_style_first_result_preserves_counts_positions_anchor_and_visible_text(self):
        positive, negative, _report, base, foreground, background = self.postprocess()
        self.assertEqual(positive, "\n\n".join((base, foreground, background)))
        self.assertLess(positive.index(foreground), positive.index(background))
        self.assertTrue(base.startswith(ANCHOR))
        self.assertIn('three blue glass bottles', positive)
        self.assertIn('Two white birds', positive)
        self.assertIn('to the left of a wooden arch behind the fox', positive)
        self.assertIn(LABEL, positive)
        self.assertEqual(negative, '')
        self.assertEqual(foreground, values()['foreground_prompt'])
        self.assertEqual(background, values()['background_prompt'])

    def test_short_natural_sections_are_not_padded(self):
        response = values(
            base_prompt='Soft watercolor illustration.',
            foreground_prompt='A red fox watches three blue bottles.',
            background_prompt='Two white birds perch behind the fox.',
        )
        result = self.postprocess(response, source='A red fox watches three blue bottles. Two white birds perch behind the fox.')
        self.assertEqual(result[4], response['foreground_prompt'])
        self.assertEqual(result[5], response['background_prompt'])
        self.assertLess(refiner._word_count(result[0]), 40)

    def test_moss_profile_does_not_receive_legacy_or_anima_instructions(self):
        for prompt in (
            refiner._build_generation_prompt("moss_image", SOURCE, ANCHOR, 430),
            refiner._build_repair_prompt("bad", "moss_image"),
            refiner._build_minimal_retry_prompt("moss_image", SOURCE, ANCHOR, 430),
            refiner._prompt_system_instructions("creative", "moss_image"),
        ):
            for name in ("Krea", "Anima", "Pony", "Z-Image", "180 to 260"):
                self.assertNotIn(name, prompt)

    def test_subject_count_conflict_gives_ollama_the_actual_repair_reason(self):
        source = "One elegant adult woman stands in a snowy forest."
        bad = values(foreground_prompt="Two women stand in a snowy forest.")
        good = values(foreground_prompt=source)
        with mock.patch.object(refiner, "_request_ollama", side_effect=[json.dumps(bad), json.dumps(good)]) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertIn("Subject count changed", request.call_args_list[1].args[2])
        self.assertIn(source, result[0])
        self.assertIn("stage=repair", result[2])

    def test_regional_fallback_does_not_repeat_existing_subject_details(self):
        source = "A woman wears a pink coat in a snowy forest."
        output = refiner._spatial_fallback_text("moss_image", left="woman in a pink coat", existing_text=source)
        self.assertIn("same woman", output)
        self.assertIn("left", output)
        self.assertNotIn("pink coat", output)
        added = refiner._spatial_fallback_text("moss_image", left="woman in a pink coat holding a lantern", existing_text=source)
        self.assertIn("lantern", added)

    def test_counts_only_reject_clear_contradictions(self):
        for source, output in (
            ("1girl, solo", "Two women pose."),
            ("Eine einzige Frau", "2girls"),
            ("Two people at the station", "One person at the station"),
            ("Zwei Männer", "3boys"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Subject count changed"):
                refiner._validate_subject_counts(output, source)
        for source, output in (
            ("One woman", 'One woman holds a sign reading "Two Women".'),
            ("Two women", "One woman on each side."),
            ("Two people", "One woman stands left and the other stands right."),
            ("One man and one woman", "Two people"),
            ("A woman with her child.", "Two people"),
            ("One person with her child.", "Two people"),
            ("Two women with their children.", "Four people"),
            ("Two women", "One woman on the left. One woman on the right."),
            ("No two women", "One woman at the station."),
        ):
            with self.subTest(output=output):
                refiner._validate_subject_counts(output, source)

    def test_full_body_introduction_is_not_repeated_across_caption_sockets(self):
        response = values(
            base_prompt="A fashion photograph featuring a single adult woman captured in a full-body composition.",
            foreground_prompt="A single adult woman with fair hair poses in a coat.",
            background_prompt="Snow falls.",
        )
        positive, _, _, base, foreground, background = self.postprocess(response, "One adult woman.", "")
        self.assertEqual(base, "A fashion photograph captured in a full-body composition.")
        self.assertEqual(positive, "\n\n".join((base, foreground, background)))
        self.assertEqual(positive.count("woman"), 1)
        anchor = "A fashion photograph featuring a single adult woman"
        anchored = self.postprocess(response, "A coat.", anchor)
        self.assertTrue(anchored[3].startswith(anchor))

    def test_long_valid_content_is_not_cut_at_krea2_word_limits(self):
        foreground = ' '.join(f'On shelf {index}, three blue glass bottles reflect soft daylight.' for index in range(1, 42))
        foreground += f' A brass sign reads {LABEL}.'
        response = values(foreground_prompt=foreground)
        result = self.postprocess(response, source=foreground + ' ' + response['background_prompt'])
        self.assertGreater(refiner._word_count(result[0]), 360)
        self.assertEqual(result[4], foreground)
        self.assertIn('On shelf 41,', result[0])
        self.assertIn(LABEL, result[0])

    def test_quoted_control_like_text_and_exact_whitespace_survive_cleaning(self):
        label = '"score_9, Pony v7:  OPEN!\nCafé_7 — 20%"'
        foreground = f'A red fox holds a brass sign that reads {label}.'
        response = values(foreground_prompt=foreground)
        result = self.postprocess(response, source=foreground)
        self.assertIn(label, result[4])
        self.assertIn(label, result[0])

    def test_user_style_anchor_is_preserved_exactly(self):
        anchor = 'MyStyle, (ink:1.2), <lora:custom:0.8>'
        result = self.postprocess(values(base_prompt='Gentle morning light creates a readable composition.'), anchor=anchor)
        self.assertTrue(result[3].startswith(anchor))
        self.assertIn(anchor, result[0])

    def test_complete_anchor_with_changed_case_and_final_punctuation_is_not_duplicated(self):
        anchor = 'Soft watercolor illustration with restrained warm colors.'
        response = values(base_prompt='soft watercolor illustration with restrained warm colors')
        result = self.postprocess(response, anchor=anchor)
        self.assertEqual(result[3], anchor)
        self.assertEqual(result[0].casefold().count('soft watercolor illustration with restrained warm colors'), 1)
        self.assertIn(anchor, result[0])

    def test_partial_style_echo_does_not_duplicate_the_opening(self):
        response = values(base_prompt="Winter fashion photography, full shot, eye-level perspective.")
        result = self.postprocess(response, anchor="Winter fashion photography.")
        self.assertEqual(result[3], "Winter fashion photography. Full shot, eye-level perspective.")
        self.assertEqual(result[0].count("Winter fashion photography"), 1)

    def test_negative_is_optional_and_nonempty_negative_remains_available(self):
        empty = self.postprocess(values(negative=''))
        supplied = self.postprocess(values(negative='blurry fur, duplicate objects'))
        self.assertEqual(empty[1], '')
        self.assertEqual(supplied[1], 'blurry fur, duplicate objects')

    def test_missing_or_changed_visible_label_is_rejected_for_repair(self):
        bad = values(foreground_prompt='One red fox stands beside three blue bottles. A brass sign reads "Cafe 7".')
        with self.assertRaises(ValueError):
            self.postprocess(bad)

    def test_visible_text_substring_is_not_accepted_as_exact_lettering(self):
        source = 'A red fox holds a brass sign reading "OPEN".'
        bad = values(foreground_prompt='A red fox holds a brass sign reading "REOPENED".')
        with self.assertRaisesRegex(ValueError, 'visible text'):
            self.postprocess(bad, source=source)

    def test_visible_text_in_report_or_negative_does_not_replace_positive_lettering(self):
        source = 'A red fox holds a brass sign reading "OPEN".'
        bad = values(
            foreground_prompt='A red fox holds a blank brass sign beside a quiet pool.',
            negative='blurred lettering, "OPEN"',
            report='Preserved the requested label "OPEN".',
        )
        with self.assertRaisesRegex(ValueError, 'visible text'):
            self.postprocess(bad, source=source)

    def test_quoted_style_instruction_is_not_treated_as_required_image_lettering(self):
        source = 'A red fox beside three blue bottles. The requested style is "storybook watercolor".'
        response = values(
            base_prompt='A storybook watercolor uses gentle morning light.',
            foreground_prompt='One red fox stands beside three blue bottles.',
            background_prompt='Two white birds perch behind the fox.',
        )
        result = self.postprocess(response, source=source, anchor='')
        self.assertIn('storybook watercolor', result[0])
        self.assertNotIn('"storybook watercolor"', result[0])

    def test_valid_node_response_preserves_output_contract_and_reports_initial_stage(self):
        with mock.patch.object(refiner, '_request_ollama', return_value=json.dumps(values(), ensure_ascii=False)) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs())
        self.assertEqual(request.call_count, 1)
        self.assertEqual(len(result), 8)
        self.assertIn(LABEL, result[0])
        self.assertIn('stage=initial', result[2])
        self.assertIn('fallback_mode=adaptive', result[2])
        self.assertEqual(result[6:], ('{}', '{}'))

    def test_repair_restores_exact_visible_text_and_uses_incremented_seed(self):
        bad = values(foreground_prompt='One red fox stands beside three blue bottles. A brass sign reads "Cafe 7".')
        replies = [json.dumps(bad), json.dumps(values(), ensure_ascii=False)]
        with mock.patch.object(refiner, '_request_ollama', side_effect=replies) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs())
        self.assertEqual(request.call_count, 2)
        self.assertEqual([call.args[3] for call in request.call_args_list], [31, 32])
        self.assertIn(SOURCE, request.call_args_list[1].args[2])
        self.assertIn(LABEL, result[0])
        self.assertNotIn('"Cafe 7"', result[0])
        self.assertIn('stage=repair', result[2])

    def test_minimal_retry_keeps_source_regions_and_literal_text(self):
        region = 'three blue lanterns beside a sign reading "NORTH_3"'
        response = values(background_prompt='On the left, three blue lanterns stand beside a sign reading "NORTH_3". ' + values()['background_prompt'])
        with mock.patch.object(refiner, '_request_ollama', side_effect=['invalid', 'still invalid', json.dumps(response, ensure_ascii=False)]) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(left=region))
        self.assertEqual(request.call_count, 3)
        self.assertEqual([call.args[3] for call in request.call_args_list], [31, 32, 33])
        for call in request.call_args_list:
            self.assertIn(SOURCE, call.args[2])
            self.assertIn(region, call.args[2])
        self.assertIn(LABEL, result[0])
        self.assertIn('"NORTH_3"', result[0])
        self.assertIn('stage=minimal', result[2])

    def test_adaptive_invalid_responses_fall_back_to_full_source(self):
        source = SOURCE + ' Exactly four red lanterns hang above seven flat stones at the far right.'
        with mock.patch.object(refiner, '_request_ollama', side_effect=['invalid', 'invalid again', 'still invalid']) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertEqual(request.call_count, 3)
        self.assertIn(source, result[0])
        self.assertIn(LABEL, result[0])
        self.assertIn('Exactly four red lanterns hang above seven flat stones at the far right.', result[0])
        self.assertEqual(result[1], '')
        self.assertIn('stage=local', result[2])
        for invented_scene in ('crystal tower', 'narrow wooden workshop', 'coherent anime subject'):
            self.assertNotIn(invented_scene, result[0])

    def test_strict_mode_rejects_three_invalid_replies_without_local_invention(self):
        with mock.patch.object(refiner, '_request_ollama', side_effect=['invalid'] * 3) as request:
            with self.assertRaisesRegex(RuntimeError, 'strict mode rejected all three responses'):
                refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(fallback_mode='strict'))
        self.assertEqual(request.call_count, 3)

    def test_continue_mode_preserves_raw_candidate_without_inventing_missing_label(self):
        raw = 'A red fox watches three blue bottles beside a quiet forest pool.'
        with mock.patch.object(refiner, '_request_ollama', side_effect=[raw] * 3) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(fallback_mode='continue'))
        self.assertEqual(request.call_count, 3)
        self.assertIn(raw, result[0])
        self.assertNotIn(LABEL, result[0])
        self.assertIn('fallback_mode=continue', result[2])

    def test_continue_mode_keeps_connected_inputs_after_transport_error(self):
        with mock.patch.object(refiner, '_request_ollama', side_effect=RuntimeError('offline')) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(fallback_mode='continue', left='two white birds'))
        self.assertEqual(request.call_count, 1)
        self.assertIn(SOURCE, result[0])
        self.assertIn('two white birds', result[0])
        self.assertIn('offline', result[2])

    def test_spatial_only_fallback_preserves_literal_case_punctuation_and_newlines(self):
        region = 'three brass signs reading "North_3,  OPEN\nCafé_7"'
        with mock.patch.object(refiner, '_request_ollama', side_effect=['invalid'] * 3):
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad='', style_anchor='', left=region))
        self.assertIn('"North_3,  OPEN\nCafé_7"', result[0])
        self.assertIn('three brass signs', result[0])
        self.assertIn('left', result[0].lower())

    def test_region_visible_text_is_repaired_before_missing_region_append(self):
        region = 'three brass signs reading "NORTH_3"'
        bad = values(background_prompt='On the left, three brass signs read "SOUTH_3". Two birds watch the fox.')
        good = values(background_prompt='On the left, three brass signs read "NORTH_3". Two birds watch the fox.')
        with mock.patch.object(refiner, '_request_ollama', side_effect=[json.dumps(bad, ensure_ascii=False), json.dumps(good, ensure_ascii=False)]) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(left=region))
        self.assertEqual(request.call_count, 2)
        self.assertIn('"NORTH_3"', result[0])
        self.assertNotIn('"SOUTH_3"', result[0])

    def test_plan_compile_accepts_empty_negative_and_preserves_required_elements(self):
        plan = {
            'subject': 'red fox', 'action': 'stands', 'environment': 'wooden arch',
            'style': ANCHOR, 'composition': 'fox beside three blue glass bottles',
            'lighting': 'gentle morning light', 'camera': 'eye level',
            'subject_details': ['three blue glass bottles'],
            'spatial_relations': ['Two white birds perch to the left of a wooden arch behind the fox'],
            'required_elements': ['red fox', 'three blue glass bottles', 'Two white birds', LABEL],
            'avoid': [], 'discarded_terms': [],
        }
        with mock.patch.object(refiner, '_request_ollama', side_effect=[json.dumps(plan, ensure_ascii=False), json.dumps(values(), ensure_ascii=False)]) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(pipeline_mode='plan_compile', fallback_mode='strict'))
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result[1], '')
        self.assertIn(LABEL, result[0])
        self.assertIn('MOSS', request.call_args_list[1].kwargs['system_instructions'])
        self.assertEqual(json.loads(result[6])['subject'], 'red fox')
        self.assertIn('final_local_issues=0', result[2])

    def test_all_single_attempts_receive_moss_system_rules_without_forced_text_negatives(self):
        replies = ['invalid', 'still invalid', json.dumps(values(), ensure_ascii=False)]
        with mock.patch.object(refiner, '_request_ollama', side_effect=replies) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs())
        self.assertEqual(request.call_count, 3)
        self.assertEqual(result[1], '')
        for call in request.call_args_list:
            system = call.kwargs['system_instructions']
            self.assertIn('MOSS', system)
            self.assertRegex(system.lower(), r'(?:negative[^\n]*(?:empty|optional)|(?:empty|optional)[^\n]*negative)')
            self.assertIn('original language', system.lower())
            self.assertNotIn('text/watermark/logo', system)
        legacy = refiner._prompt_system_instructions('strict')
        self.assertEqual(legacy, refiner.SYSTEM_INSTRUCTIONS + '\n\n' + refiner._prompt_mode_instructions('strict'))

    def test_quoted_style_with_text_carrier_is_not_promoted_to_image_lettering(self):
        source = 'A poster in the style of "watercolor", no lettering.'
        response = values(
            base_prompt='A soft watercolor uses gentle morning light.',
            foreground_prompt='A red fox stands beside three blue bottles on a decorative poster.',
            background_prompt='Leaves and pale clouds frame the fox.',
        )
        with mock.patch.object(refiner, '_request_ollama', return_value=json.dumps(response)) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source, style_anchor=''))
        self.assertEqual(request.call_count, 1)
        self.assertIn('watercolor', result[0])
        self.assertNotIn('"watercolor"', result[0])

    def test_avoided_visible_text_is_not_forced_into_positive_output(self):
        source = 'A red fox beside a blank brass sign. Avoid text reading "STOP".'
        response = values(
            foreground_prompt='A red fox stands beside a blank brass sign and three blue bottles.',
            background_prompt='Two white birds perch on the arch behind the fox.',
            negative='unwanted lettering, "STOP"',
        )
        with mock.patch.object(refiner, '_request_ollama', return_value=json.dumps(response)) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertEqual(request.call_count, 1)
        self.assertNotIn('"STOP"', result[0])
        self.assertIn('"STOP"', result[1])

    def test_punctuation_in_first_quote_does_not_hide_second_required_label(self):
        source = 'Two signs read "Hello!" and "Goodbye!".'
        bad = values(foreground_prompt='Two wooden signs read "Hello!" and "Farewell!".')
        with self.assertRaisesRegex(ValueError, 'visible text'):
            self.postprocess(bad, source=source)
        good = values(foreground_prompt='Two wooden signs read "Hello!" and "Goodbye!".')
        result = self.postprocess(good, source=source)
        self.assertIn('"Hello!"', result[0])
        self.assertIn('"Goodbye!"', result[0])

    def test_exception_to_no_text_still_requires_its_explicit_label(self):
        source = 'No text except a sign reading "WELCOME".'
        bad = values(foreground_prompt='A red fox stands beside a blank wooden sign.')
        with self.assertRaisesRegex(ValueError, 'visible text'):
            self.postprocess(bad, source=source)
        good = values(foreground_prompt='A red fox stands beside a wooden sign reading "WELCOME".')
        result = self.postprocess(good, source=source)
        self.assertIn('"WELCOME"', result[0])

    def test_cache_distinguishes_profile_and_all_fallback_modes(self):
        hashes = {refiner.OnekoOllamaPromptRefiner.IS_CHANGED(**refine_kwargs(fallback_mode=mode))
                  for mode in ('adaptive', 'strict', 'continue')}
        self.assertEqual(len(hashes), 3)
        old = refiner.OnekoOllamaPromptRefiner.IS_CHANGED(**refine_kwargs(target_profile='krea2'))
        self.assertNotIn(old, hashes)


class MossOutputFormatTests(unittest.TestCase):
    def setUp(self):
        language = mock.patch.object(refiner, "_prepare_language_inputs", side_effect=passthrough_language)
        language.start()
        self.addCleanup(language.stop)
        self.caption = values(
            base_prompt="A watercolor illustration.",
            foreground_prompt='One woman holds a sign reading "Café, OPEN".',
            background_prompt="Pine trees fill the background.",
        )
        self.source = self.caption["foreground_prompt"]
        self.tags = {key: [] for key in refiner.TAG_SCHEMA["required"]}
        self.tags["general"] = ["1girl", "solo", 'sign reading "Café, OPEN"', "pine trees"]
        self.layout = {"items": [
            {"label": "person", "caption": "A woman.", "text": "", "bbox": [176, 224, 800, 864]},
            {"label": "text", "caption": "Her sign.", "text": "Café, OPEN", "bbox": [320, 340, 590, 490]},
        ]}

    def generate(self, fmt, replies=(), *, expected_foreground=None, **kwargs):
        options = refine_kwargs(word_salad=self.source, style_anchor="", moss_format=fmt)
        options.update(kwargs)
        with mock.patch.object(refiner, "_request_ollama", side_effect=[
            json.dumps(reply, ensure_ascii=False) for reply in [self.caption, *replies]
        ]) as request, mock.patch.object(refiner, "_unload_after_run") as release:
            result = refiner.OnekoOllamaPromptRefiner().refine(**options)
        release.assert_called_once()
        self.assertEqual(len(result), 8)
        self.assertEqual(result[4], self.source if expected_foreground is None else expected_foreground)
        return result, request

    def test_caption_needs_no_extra_pass_and_guide_is_opt_in(self):
        result, calls = self.generate("caption")
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(result[1], "")
        guide = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
        self.assertEqual(self.generate("caption", moss_negative="guide")[0][1], guide)
        self.caption["negative"] = 'Watermark, extra limbs, "STOP, HERE"'
        self.assertEqual(self.generate("caption", moss_negative="guide")[0][1], guide + ', extra limbs, "STOP, HERE"')

    def test_tags_follow_guide_order_with_source_artist_year_and_no_duplicates(self):
        self.tags.update(quality=["best quality"], meta=["highres"], character=["mira"],
                         series=["winter tales"], artist=["sample artist", "@invented"])
        self.tags["general"].extend(["year 2025", "score_7", "HIGHRES", "score_9"])
        result, calls = self.generate("tags", [self.tags], word_salad=self.source + " Mira, Winter Tales, @sample_artist, year 2025, score_7")
        self.assertEqual(result[0], 'best quality, score_7, highres, year 2025, mira, winter tales, @sample artist, 1girl, solo, sign reading "Café, OPEN", pine trees')
        self.assertIs(calls.call_args.kwargs["output_schema"], refiner.TAG_SCHEMA)
        self.assertFalse(calls.call_args.kwargs["reasoning"])
        self.assertIn("moss_format=tags", result[2])

    def test_comma_separated_general_field_keeps_quoted_commas_and_spacing(self):
        self.tags["general"] = '1girl, solo, sign reading "Café, OPEN", pine trees, highres, solo'
        result, calls = self.generate("tags", [self.tags])
        self.assertEqual(result[0], 'highres, 1girl, solo, sign reading "Café, OPEN", pine trees')
        self.assertEqual(calls.call_args.kwargs["output_schema"]["properties"]["general"]["type"], "string")

    def test_long_spatial_phrase_in_otherwise_valid_tag_sequence_is_preserved(self):
        phrase = "two red foxes sitting next to each other on a low stone wall"
        self.source = 'Two red foxes sit together on a low stone wall beside a sign reading "Grüße, Welt!".'
        self.caption["foreground_prompt"] = self.source
        self.tags["general"] = f'watercolor, {phrase}, sign reading "Grüße, Welt!", soft shadows'
        result, calls = self.generate("tags", [self.tags])
        self.assertIn(phrase, result[0])
        self.assertEqual(calls.call_count, 2)

    def test_incomplete_or_corrupted_tags_are_repaired(self):
        for bad in ({}, dict(self.tags, general=["2girls", 'sign reading "Café, OPEN"']),
                    dict(self.tags, general=["1girl"]), dict(self.tags, general=[""]),
                    dict(self.tags, general=["1girl, solo"]),
                    dict(self.tags, general=[self.source + " The sky is bright over the trees."])):
            with self.subTest(bad=bad):
                result, calls = self.generate("tags", [bad, self.tags])
                self.assertIn('sign reading "Café, OPEN"', result[0])
                self.assertEqual([call.args[3] for call in calls.call_args_list], [31, 35, 36])

    def test_tags_recover_lost_placement_without_inventing_a_character(self):
        self.caption["background_prompt"] = "Pine trees fill the left side."
        good = dict(self.tags, character=["adult woman"], general=[*self.tags["general"], "trees on the left"])
        result, calls = self.generate("tags", [self.tags, good])
        self.assertIn("Missing placement", calls.call_args.args[2])
        self.assertIn("trees on the left", result[0])
        self.assertNotIn("adult woman", result[0])

    def test_repeated_regional_tag_headings_do_not_duplicate_the_woman_or_sign(self):
        self.tags["general"] = [
            "single adult woman on the left", 'sign reading "Café, OPEN" on the right',
            "left: adult woman on the left", 'right: sign reading "Café, OPEN"', "top: snow",
        ]
        result, _ = self.generate("tags", [self.tags])
        self.assertEqual(result[0], 'single adult woman on the left, sign reading "Café, OPEN" on the right, snow on the top')

    def test_layout_keeps_checked_caption_and_converts_top_left_pixels(self):
        result, calls = self.generate("layout_json", [self.layout])
        parsed = json.loads(result[0])
        self.assertEqual(parsed["summary"]["caption"], "\n\n".join(result[3:6]))
        self.assertEqual(parsed["items"][0]["bbox"], [-288, -592, 352, 32])
        self.assertEqual(parsed["items"][1]["text"], "Café, OPEN")
        self.assertEqual(parsed["bbox_format"], "yxyx")
        self.assertEqual(parsed["bbox_coord_space"], "abs_centralized")
        self.assertIs(calls.call_args.kwargs["output_schema"], refiner.LAYOUT_SCHEMA)
        self.assertIn("1536 x 1024", calls.call_args.args[2])

    def test_layout_pass_receives_canvas_frame_and_obeys_direction_socket(self):
        self.source = "One woman stands wearing a coat."
        self.caption = values(base_prompt="Full-body photo.", foreground_prompt=self.source,
                              background_prompt="A winter forest.")
        layout = {"items": [{"label": "person", "caption": "A woman.", "text": "",
                             "bbox": [210, 230, 1200, 980]}]}
        expected = (self.source + " Her entire figure occupies about four fifths of the image height. "
                    "Open space surrounds her head, and a broad stretch of ground fills the foreground below both feet.")
        result, calls = self.generate("layout_json", [layout], word_salad="Full-body photo.", left=self.source,
                                      expected_foreground=expected)
        person = json.loads(result[0])["items"][0]
        self.assertLess(person["bbox"][3], 0)
        self.assertIn("full_body_person_bbox", calls.call_args.args[2])
        self.assertIn("full-body box adjusted", result[2])
        self.assertEqual(person["caption"], expected)

    def test_layout_bad_dimensions_fail_before_ollama(self):
        with mock.patch.object(refiner, "_request_ollama") as request:
            with self.assertRaisesRegex(ValueError, "multiples of 16"):
                refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(moss_format="layout_json", moss_height=510))
        request.assert_not_called()

    def test_layout_repairs_duplicate_people_before_returning_json(self):
        duplicate = dict(self.layout["items"][0], bbox=[820, 224, 1410, 864])
        extra = {"items": [*self.layout["items"], duplicate]}
        result, calls = self.generate("layout_json", [extra, self.layout])
        self.assertEqual(len(json.loads(result[0])["items"]), 2)
        self.assertIn("Subject count changed", calls.call_args.args[2])

    def test_layout_second_failure_preserves_json_or_raises_in_strict(self):
        for mode in ("continue", "adaptive"):
            result, calls = self.generate("layout_json", [{}, {}], fallback_mode=mode, moss_negative="guide")
            parsed = json.loads(result[0])
            self.assertEqual(parsed["summary"]["caption"], "\n\n".join(result[3:6]))
            self.assertEqual(parsed["bbox_format"], "yxyx")
            self.assertEqual(parsed["bbox_coord_space"], "abs_centralized")
            self.assertEqual(parsed["items"][0]["bbox"], [-512, -768, 512, 768])
            self.assertEqual(parsed["items"][1]["text"], "Café, OPEN")
            self.assertIn("bad anatomy", result[1])
            self.assertIn("moss_format=layout_json fallback", result[2])
            self.assertIn("nonempty items array", result[2])
            self.assertEqual(calls.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, "layout_json failed"):
            self.generate("layout_json", [{}, {}], fallback_mode="strict")

    def test_layout_fallback_discards_invalid_boxes_and_keeps_scene_and_outputs(self):
        self.source = "Two people stand apart. On the left a woman waves. On the right a man reads."
        self.caption = values(base_prompt="High-contrast watercolor.", foreground_prompt=self.source,
                              background_prompt="Pine trees fill the background.")
        bad = {"items": [{"label": "person", "caption": "Wrong.", "text": "", "bbox": [0, 0, 1200, 600]}]}
        result, calls = self.generate("layout_json", [bad, bad], moss_width=800, moss_height=1200)
        original, _ = self.generate("caption")
        parsed = json.loads(result[0])
        self.assertEqual(parsed["summary"]["caption"], original[0])
        self.assertEqual(parsed["items"], [{"label": "scene", "caption": self.source,
                                             "bbox": [-600, -400, 600, 400]}])
        self.assertEqual(result[3:], original[3:])
        self.assertIn("outside 800 x 1200", result[2])
        self.assertEqual(calls.call_count, 3)

    def test_layout_request_error_keeps_local_full_body_frame_and_reason(self):
        self.source = "One woman stands wearing a coat."
        self.caption = values(base_prompt="Full-body photo.", foreground_prompt=self.source,
                              background_prompt="A winter forest.")
        options = refine_kwargs(word_salad="Full-body photo.", left=self.source,
                                style_anchor="", moss_format="layout_json")
        with mock.patch.object(refiner, "_request_ollama", side_effect=[
            json.dumps(self.caption), RuntimeError("layout request timed out")
        ]) as calls:
            result = refiner.OnekoOllamaPromptRefiner().refine(**options)
        person, = json.loads(result[0])["items"]
        self.assertEqual(person["label"], "person")
        self.assertLess(person["bbox"][3], 0)
        self.assertEqual(person["caption"], result[4])
        self.assertIn("layout request timed out", result[2])
        self.assertEqual(calls.call_count, 2)

    def test_failed_tags_still_fall_back_to_caption(self):
        result, _ = self.generate("tags", [{}, {}])
        self.assertEqual(result[0], "\n\n".join(result[3:6]))
        self.assertIn("moss_format=caption fallback", result[2])

    def test_cache_ignores_irrelevant_controls(self):
        change = refiner.OnekoOllamaPromptRefiner.IS_CHANGED
        caption = change(**refine_kwargs())
        self.assertNotEqual(caption, change(**refine_kwargs(moss_negative="guide")))
        self.assertEqual(caption, change(**refine_kwargs(moss_width=1024)))
        self.assertNotEqual(caption, change(**refine_kwargs(moss_format="tags")))
        self.assertNotEqual(change(**refine_kwargs(moss_format="layout_json")),
                            change(**refine_kwargs(moss_format="layout_json", moss_width=1024)))
        self.assertEqual(change(**refine_kwargs(target_profile="anima")),
                         change(**refine_kwargs(target_profile="anima", moss_format="layout_json", moss_negative="guide")))


class MossPromptLanguageTests(unittest.TestCase):
    def test_german_normalization_then_generation_preserves_visible_text_and_fixed_anchor(self):
        source = 'Ein roter Fuchs neben drei blauen Glasflaschen. Das Schild zeigt "Grüße: Café_7 — 20%".'
        english = 'A red fox beside three blue glass bottles. The sign reads "Grüße: Café_7 — 20%".'
        translated = refiner._language_source_values(english)
        with mock.patch.object(refiner, '_request_ollama', side_effect=[json.dumps(translated, ensure_ascii=False), json.dumps(values(), ensure_ascii=False)]) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertEqual(request.call_count, 2)
        self.assertIn(english, request.call_args_list[1].args[2])
        self.assertNotIn('Ein roter Fuchs', request.call_args_list[1].args[2])
        self.assertIn(LABEL, result[0])
        self.assertTrue(result[3].startswith(ANCHOR))
        self.assertIn('returned revised source fields for English normalization', result[2])

    def test_language_repair_prevents_translating_the_required_lettering(self):
        source = 'Ein roter Fuchs. Das Schild zeigt "Grüße: Café_7 — 20%".'
        invalid = refiner._language_source_values('A red fox. The sign reads "Greetings: Cafe 7".')
        valid = refiner._language_source_values('A red fox. The sign reads "Grüße: Café_7 — 20%".')
        replies = [json.dumps(invalid), json.dumps(valid, ensure_ascii=False), json.dumps(values(), ensure_ascii=False)]
        with mock.patch.object(refiner, '_request_ollama', side_effect=replies) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertEqual(request.call_count, 3)
        self.assertIn(LABEL, result[0])
        self.assertNotIn('"Greetings: Cafe 7"', result[0])
        self.assertIn('language-normalization', request.call_args_list[1].args[2])

    def test_changed_multiline_curly_lettering_after_translation_obeys_fallback_mode(self):
        label = '„Grüße:\nCafé_7“'
        source = f'Ein roter Fuchs hält ein Schild mit der Aufschrift {label}.'
        invalid_translation = refiner._language_source_values(
            'A red fox holds a sign reading „Greetings:\nCafe 7“.'
        )
        good_response = values(foreground_prompt=f'A red fox holds a brass sign reading {label}.')
        for mode in ('strict', 'adaptive', 'continue'):
            with self.subTest(mode=mode):
                replies = [json.dumps(invalid_translation, ensure_ascii=False)]
                if mode != 'strict':
                    replies.append(json.dumps(good_response, ensure_ascii=False))
                with mock.patch.object(refiner, '_request_ollama', side_effect=replies) as request:
                    if mode == 'strict':
                        with self.assertRaisesRegex(RuntimeError, 'visible text'):
                            refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source, fallback_mode=mode))
                        self.assertEqual(request.call_count, 1)
                    else:
                        result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source, fallback_mode=mode))
                        self.assertEqual(request.call_count, 2)
                        self.assertIn(source, request.call_args_list[1].args[2])
                        self.assertIn(label, result[0])
                        self.assertNotIn('Greetings:', result[0])
                        self.assertIn('original source fields were passed through unchanged', result[2])

    def test_unchanged_german_language_reply_is_not_reported_as_verified_english(self):
        source = 'Ein roter Fuchs neben einem Schild mit der Aufschrift "Grüße: Café_7 — 20%".'
        unchanged = refiner._language_source_values(source)
        replies = [json.dumps(unchanged, ensure_ascii=False), json.dumps(values(), ensure_ascii=False)]
        with mock.patch.object(refiner, '_request_ollama', side_effect=replies) as request:
            result = refiner.OnekoOllamaPromptRefiner().refine(**refine_kwargs(word_salad=source))
        self.assertEqual(request.call_count, 2)
        self.assertIn('source language was not independently verified', result[2])
        self.assertNotIn('detected english', result[2])
        self.assertNotIn('translated source text to English', result[2])
        self.assertIn(LABEL, result[0])

    def test_revised_moss_report_does_not_claim_verification_or_change_legacy_report(self):
        result = ('A red fox.', '', 'Kept the fox.', '', 'A red fox.', '')
        moss = refiner._with_language_report(result, 'german', True, target_profile='moss_image')
        legacy = refiner._with_language_report(result, 'german', True)
        self.assertIn('returned revised source fields for English normalization', moss[2])
        self.assertNotIn('detected german', moss[2])
        self.assertNotIn('translated source text to English', moss[2])
        self.assertIn('detected german and translated source text to English', legacy[2])
        self.assertEqual(moss[:2] + moss[3:], result[:2] + result[3:])


if __name__ == '__main__':
    unittest.main()
