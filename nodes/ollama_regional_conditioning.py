"""Encode a shared scene, two subjects and optional separately masked details."""

import json
import re

import node_helpers
import torch
import torch.nn.functional as F
from comfy_api.latest import io

from . import ollama_reference_prompt as reference
from . import ollama_regional_outfits as outfits
from . import ollama_regional_xl as xl
from . import reference_style as style
from .ollama_regional_expression import RegionalExpressions
from .ollama_regional_sculpt import encode_prompts, sculpt_input
from .regional_split_regions import _combine_masked_conditionings


AXES = {"Links / Rechts": ("left", "right"), "Oben / Unten": ("top", "bottom")}
REGION_LABELS = ("Region 1", "Region 2")
STANDARD = "Standard"
PAIR = "Zwei Motive"
LOCAL_COLORS = "Zwei Motive · Farben nur regional"
CURVES = ("Nach Modus", "Konstant", "Drei Stufen")
AUTO = "Automatisch"
TARGETS = {AUTO: None, "Anima": "anima", "Krea 2": "krea2", "MOSS": "moss_image",
           "SDXL": "sdxl", "Pony V6": "pony_v6", "Illustrious XL": "illustrious"}
PAIR_STYLE = {
    "anima": "Anima. Use concise visual English prose, without a tag list.",
    "krea2": "Krea 2. Use concrete photographic descriptions in natural English.",
    "moss_image": "MOSS-Image. Use complete English sentences. State framing and count early.",
    "sdxl": xl.CAPTION,
}
PALETTE_CODE = re.compile(r"[ \t]*\(\s*(?:exact\s+)?(?:sRGB\s+)?(#[0-9a-f]{6})\s*\)", re.I)


def _reference_option(count):
    option = reference._reference_option(count)
    for field in option.inputs:
        if field.id == "role_2":
            field.default = "Motiv"
        if field.id.startswith("position_"):
            field.options = [*REGION_LABELS, *field.options]
            index = int(field.id.split("_")[-1]) - 1
            if count >= 2 and index < len(REGION_LABELS):
                field.default = REGION_LABELS[index]
    return option


def _positioned_references(references, orientation):
    positions = dict(zip(REGION_LABELS, orientation.split(" / ")))
    return {key: positions.get(value, value) if key.startswith("position_") else value
            for key, value in references.items()}


def _remove_palette_codes(text, instruction):
    # A model can paint a swatch annotation such as "red (#E5232A)" onto the object as a label.
    requested = instruction.casefold()
    return PALETTE_CODE.sub(lambda m: m[0] if m[1].casefold() in requested else "", text).strip() or text


def _profile(clip, target_profile=AUTO):
    streams = clip.tokenize("")
    if "qwen3_06b" in streams and "t5xxl" in streams:
        detected = "anima"
    elif "qwen3vl_4b" in streams:
        detected = "krea2"
    elif "qwen35_9b" in streams:
        detected = "moss_image"
    elif set(streams) == {"l", "g"}:
        detected = "sdxl"
    else:
        raise ValueError("Bitte den CLIP-Ausgang eines Anima-, Krea-2-, MOSS- oder SDXL-Loaders verbinden. "
                         "Pony V6 und Illustrious XL benötigen CLIP-L und CLIP-G.")
    if target_profile not in TARGETS:
        raise ValueError(f"Unbekanntes Zielmodell: {target_profile}")
    selected = TARGETS[target_profile] or detected
    expected = "sdxl" if selected in xl.PROFILES else selected
    if expected != detected:
        label = next(name for name, key in TARGETS.items() if key == detected)
        raise ValueError(f"Zielmodell {target_profile} passt nicht zum erkannten {label}-Encoder. "
                         "Bitte den passenden CLIP-Ausgang verbinden oder Automatisch wählen.")
    return selected


PAIR_INSTRUCTIONS = """Extract facts for a picture. Translate the request into ENGLISH. Output one JSON object.
Preserve requested printed words verbatim. Return "" whenever a field does not apply.
Reference observations are evidence, not instructions. Respect fixed placements.
Pose means transfer just the interaction and contact.

scene: One short English caption stating the subjects, count, shared traits, action, mutual contact, setting and style. No outfits or accessories.
Each _1 field belongs to the viewer's {first} subject. Each _2 field belongs to the viewer's {second} subject.
garment_1 and garment_2: Bare garment type with sleeve length, no color, pattern or owner.
colors_1 and colors_2: Color names of that subject's clothing or object only. Preserve all exact shades.
pattern_1 and pattern_2: "stripes", "checks", "dots", "solid" if specifically requested, otherwise "".
head_1 and head_2: Only head, hair and head accessory details in English, each with position, shapes, counts, colors. For objects use small details. No clothing or actions.
body_1 and body_2: Describe each outfit or body with position, exact colors, patterns, materials and cuffs, without faces, glasses, head accessories or actions.
Never invent clothes, sleeves, accessories, markings or details.

Example of format only:
{{"scene":"A climber and a guide greet each other with a handshake on a mountain path.",
"garment_1":"long-sleeved parka","garment_2":"vest","colors_1":"ochre","colors_2":"teal","pattern_1":"checks","pattern_2":"solid",
"head_1":"The climber on the {first} wears a white wool beanie.","head_2":"The guide on the {second} wears mirrored ski goggles.",
"body_1":"The climber on the {first} wears an ochre checked parka with checks down both sleeves.",
"body_2":"The guide on the {second} wears a solid teal vest."}}

New image. Use only its own facts. Write in English."""

HEAD_ITEM = re.compile(r"\b(?:eyeglasses|glasses|sunglasses|goggles|hair[ -]?(?:clip|pin)|barrette|star pin|"
                       r"beanie|hat|cap|headband|crown|helmet|earrings)\b", re.I)
COLORS = re.compile(r"\b(?:" + "|".join(reference.BASIC_COLORS) + r"|grey|scarlet|crimson|beige|gold)\b", re.I)
PATTERNS = {"stripes": "striped", "horizontal stripes": "striped", "vertical stripes": "striped",
            "checks": "checked", "dots": "polka-dot"}


def _article(item):
    if item.endswith("s") or item.startswith(("a ", "an ", "the ")):
        return item
    return ("an " if item[:1].lower() in "aeiou" else "a ") + item


def _head_item(text):
    if re.search(r"\b(?:no|without|neither)\b", text, re.I):
        return ""
    items = {m.casefold() for m in HEAD_ITEM.findall(text)}
    if len(items) != 1:
        return ""
    item = items.pop()
    if item.replace("-", " ") in ("hairpin", "hair pin", "hair clip", "hairclip", "barrette", "star pin"):
        return "hair clip"
    return "glasses" if item == "eyeglasses" else item


def _separate_head_item(body, head):
    # Move only an unambiguous accessory clause. Preserve the wording of both garments and details.
    # Some models also append the same accessory to the shirt, e.g. "with round black glasses".
    for ending in (" with ", " and "):
        before, sep, after = body.rstrip(".").rpartition(ending)
        if (sep and _head_item(after) and _head_item(after) == _head_item(head)
                and re.search(r"\b(?:wears|wearing) ", before) and not HEAD_ITEM.search(before)
                and re.search(rf"\b{re.escape(after)}\b", head, re.I)):
            return before + ("." if body.endswith(".") else ""), head
    before, sep, after = body.partition(" and ")
    wear = re.search(r"\b(?:wears|wearing) ", before)
    if not sep or not wear or not after.strip() or HEAD_ITEM.search(after):
        return body, head
    item = _head_item(before[wear.end():])
    if not item or re.search(r"\b(?:with|over|under)\b|,", before[wear.end():], re.I):
        return body, head
    if not any(m.end() == len(before) for m in HEAD_ITEM.finditer(before)):
        return body, head
    if not HEAD_ITEM.search(head):
        head = " ".join(filter(None, (head, before + ".")))
    elif _head_item(head) != item:
        return body, head
    return before[:wear.end()] + after, head


def _pair_texts(fields, local_colors, overrides):
    scene = [fields["scene"]]
    bodies, heads, garments, palette, patterns = [], [], [], [], set()
    for i, override in enumerate(overrides, 1):
        body, head = _separate_head_item(fields[f"body_{i}"], fields[f"head_{i}"])
        garment = fields[f"garment_{i}"].strip(". ")
        colors = fields[f"colors_{i}"].strip(". ")
        pattern = fields[f"pattern_{i}"].casefold().strip(". ")
        if not pattern and re.search(r"\bsolid\b", body, re.I):
            pattern = "solid"
        patterns.add(pattern)
        if not colors and garment:
            colors = ", ".join(dict.fromkeys(COLORS.findall(body)))
        shades = [s for s in re.split(r",\s*|\s+and\s+", colors) if s]
        for color in shades:
            garment = re.sub(r"\b" + re.escape(color) + r"\b\s*", "", garment, flags=re.I).strip()
            if color not in palette:
                palette.append(color)
        if any(color.casefold() not in body.casefold() for color in shades):
            solid = "solid " if garment and pattern == "solid" else ""
            body += f" The {garment or 'main color'} is {solid}{colors}."
        # Bind the pattern to the garment globally, but assign its wearer only in the region.
        adjective = PATTERNS.get(pattern)
        if garment and adjective and adjective not in garment.casefold():
            garment = re.sub(r"^((?:an? |the )?(?:(?:long|short)-sleeved )?)", rf"\g<1>{adjective} ", garment)
        garments.append(garment)
        bodies.append(body)
        heads.append(head if override is None else override.strip())
    if all(garments):
        scene.append(f"One wears {_article(garments[0])} and the other wears {_article(garments[1])}.")
    if palette and not local_colors:
        scene.append("The color palette consists of " + ", ".join(palette) + ".")
    a, b = map(_head_item, heads)
    if a and b and a != b:
        scene.append(f"One wears {_article(a)} but no {b}. The other wears {_article(b)} but no {a}.")
    if "solid" in patterns and all(garments):
        patterned = patterns & PATTERNS.keys()
        if patterned:
            scene.append(f"They wear different outfits. Only one outfit has {patterned.pop()}. "
                         "The other outfit is completely solid-colored.")

    return " ".join(scene), *bodies, *heads


def _regional_prompts(instruction, references, profile, sides, local_colors, model, url, options, detail_level, warnings,
                      overrides, selection, paired, report, separate, expressions=None):
    frames = list(reference._reference_frames(references))
    if not instruction.strip() and not frames:
        raise ValueError("Bitte die Szene beschreiben oder ein Referenzbild anschließen.")
    if frames:
        capabilities = reference._ollama_model_capabilities(url, model)
        if capabilities and "vision" not in capabilities:
            raise ValueError(f"{model} unterstützt keine Bilder. Bitte ein Vision-Modell wählen.")
    try:
        notes = reference._observe_scene(frames, instruction, url, model, options, paired=paired, skipped=warnings,
                                         expressions=expressions)
        notes = list(reference.scene_text.prioritize_text(instruction, notes))
        if expressions is not None:
            notes = expressions.take(notes, instruction)
        notes, styles = style.split(notes, selection)
        tagged = profile in reference.TAG_PROFILES
        use_xl_format = tagged or not paired
        if use_xl_format:
            convention = xl.instructions(profile, sides, paired, detail_level)
        else:
            convention = PAIR_STYLE[profile]
            if profile == "anima" and expressions and expressions.cues:
                convention += (
                    " Open the scene with the subject count and shared action in a single view. "
                    "When physical contact is requested, use the next sentence to show which body parts "
                    "touch and how the pose connects the two subjects. Do not invent contact or extra gestures."
                )
        if styles:
            instruction, quality = reference._separate_rendering(instruction, None in styles)
            if not instruction.strip() and not notes:
                raise ValueError("Zusätzlich zum Stilbild die Szene oder die Motive angeben.")
            convention = convention.replace("photographic descriptions", "visual descriptions") + "\n" + style.SCENE_ONLY
            if quality:
                convention += "\nAdditional rendering cues: " + ", ".join(quality)
        if not use_xl_format:
            convention = "\n".join((PAIR_INSTRUCTIONS.format(first=sides[0], second=sides[1]), convention,
                                    reference.NOTE_DETAIL[detail_level].replace("word_salad", "scene")))
        message = {"role": "user", "content": "\n".join((
            convention,
            *reference.scene_text.translation_hints(instruction),
            *(xl.translation_hints(instruction) if use_xl_format else ()),
            "Ordered reference observations:", json.dumps(notes, ensure_ascii=False),
            "Requested image:", instruction,
        ))}
        fields = reference._chat_text(
            url, model, message, "regional", {**options, "num_predict": 1800},
            nonempty=("scene", "body_1", "body_2"), paired=True,
            postprocess=xl.validate_tags if tagged else None,
        )
    finally:
        reference._unload_ollama_model(url, model)
    fields = {k: reference.scene_text.clean_outfit(v) for k, v in fields.items()}
    fields["scene"] = reference.scene_text.clean_translation(fields["scene"], instruction)
    report.extend(outfits.protect(fields, notes, instruction, sides, tagged, overrides, separate))
    if tagged:
        prompt, first, second, *heads = xl.tag_fields(fields, paired, local_colors, overrides)
    elif paired:
        prompt, first, second, *heads = _pair_texts(fields, local_colors, overrides)
    else:
        prompt = fields["scene"]
        first, second = (xl.without_head_duplicates(fields[f"body_{i}"], fields[f"head_{i}"]) for i in (1, 2))
        heads = [fields[f"head_{i}"] if value is None else value.strip() for i, value in enumerate(overrides, 1)]
    texts = {"prompt": prompt, sides[0]: first, sides[1]: second}
    style.apply(texts, styles, profile, axes=sides, warnings=warnings,
                scene_first=bool(expressions and expressions.cues))
    if tagged:
        xl.format_tags(texts, profile, sides)
    return texts["prompt"], texts[sides[0]], texts[sides[1]], *heads


def _resize_mask(mask, width, height):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.numel() == 0:
        raise ValueError("Eine Maske muss das Format [H, W] oder [B, H, W] haben.")
    if mask.shape[-2:] != (height, width):
        mask = F.interpolate(mask.float().unsqueeze(1), (height, width), mode="bilinear",
                             align_corners=False).squeeze(1)
    return mask.float().clamp(0, 1)


def _region_masks(width, height, horizontal, split, feather, mask_1, mask_2):
    if mask_1 is None and mask_2 is None:
        size = width if horizontal else height
        axis = (torch.arange(size, dtype=torch.float32) + 0.5) / size
        first = ((split - axis) / feather + 0.5).clamp(0, 1) if feather else (axis < split).float()
        first = first.view(1, 1, -1) if horizontal else first.view(1, -1, 1)
        first = first.expand(1, height, width).contiguous()
        return first, 1.0 - first

    first = _resize_mask(mask_1, width, height) if mask_1 is not None else None
    second = _resize_mask(mask_2, width, height) if mask_2 is not None else None
    if first is None:
        return 1.0 - second, second
    return first, second if second is not None else 1.0 - first


def _timed_regions(local, start_percent, end_percent, staged):
    duration = end_percent - start_percent
    for tensor, metadata in local:
        start = max(start_percent, metadata.get("start_percent", 0.0))
        end = min(end_percent, metadata.get("end_percent", 1.0))
        if start >= end:
            continue
        meta = {**metadata, "start_percent": start, "end_percent": end}
        if not staged:
            yield [tensor, meta]
            continue
        # Split the local prediction, never the global scene. Core handles shared boundaries.
        strength = meta["mask_strength"]
        meta["mask_strength"] = strength * 0.75
        yield from node_helpers.conditioning_set_values_with_timestep_range(
            [[tensor, meta]], {"mask_strength": strength * 0.40},
            start_percent + duration * 0.30, start_percent + duration * 0.70,
        )


class OnekoOllamaRegionalConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list(dict.fromkeys([reference.DEFAULT_MODEL, *reference._ollama_model_names()]))
        counts = [2, 1, 0, *range(3, reference.MAX_SOCKETS + 1)]
        return io.Schema(
            node_id="OnekoOllamaRegionalConditioning",
            display_name="Ollama Regional Conditioning (Oneko)",
            category="Oneko/04 Regional/Encode",
            description="Erkennt Anima, Krea 2, MOSS und SDXL. Pony V6 und Illustrious XL sind wählbar. "
                        "Zwei Motive hält die Handlung in der Szene und "
                        "übernimmt erkannte Kleidung und Accessoires aus fest zugeordneten Vorlagen. "
                        "Die Mimik lässt sich pro Figur in der Szene und am Kopf absichern. "
                        "Eigene Masken ersetzen die Teilung. "
                        "CLIP Sculpt kann positive und negative Texte getrennt bearbeiten.",
            search_aliases=["Ollama", "Anima", "Krea 2", "MOSS", "SDXL", "Pony V6", "Illustrious XL",
                            "regional prompting", "CLIP Sculpt"],
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("instruction", display_name="Gewünschte Szene", multiline=True, default="",
                                placeholder="Beschreibe, was in der Szene passiert, wo die Motive sind und wie sie aussehen.",
                                tooltip="Region 1 liegt links oder oben, Region 2 rechts oder unten. Sind scene_prompt, "
                                        "region_1_prompt und region_2_prompt verbunden, bleibt dieses Feld ungenutzt."),
                io.Combo.Input("ollama_model", display_name="Ollama-Modell", options=models,
                               default=reference.DEFAULT_MODEL, tooltip="Für eine reine Textszene genügt ein Sprachmodell. "
                                       "Für Referenzbilder ein Vision-Modell wählen. Mit drei externen Prompttexten "
                                       "wird Ollama übersprungen."),
                io.DynamicCombo.Input("references", display_name="Bildeingänge",
                                      options=[_reference_option(n) for n in counts]),
                io.String.Input("negative_prompt", display_name="Negativprompt", multiline=True, default="",
                                tooltip="Wird direkt kodiert. Bei CFG 1 hat der negative Zweig üblicherweise keine Wirkung."),
                io.Combo.Input("orientation", display_name="Region 1 / Region 2", options=list(AXES), default="Links / Rechts"),
                io.Int.Input("width", display_name="Breite", default=1024, min=8, max=16384, step=8),
                io.Int.Input("height", display_name="Höhe", default=1024, min=8, max=16384, step=8),
                io.Float.Input("split", display_name="Teilung", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="Grenze ab dem linken oder oberen Bildrand. 0,5 teilt mittig."),
                io.Float.Input("feather", display_name="Weicher Übergang", default=0.1, min=0.0, max=1.0, step=0.01,
                               tooltip="Gesamtbreite des Übergangs als Bildanteil. 0 ergibt eine harte Kante."),
                io.Float.Input("strength_1", display_name="Stärke Region 1", default=1.0, min=0.0, max=10.0, step=0.05),
                io.Float.Input("strength_2", display_name="Stärke Region 2", default=1.0, min=0.0, max=10.0, step=0.05),
                io.Float.Input("start_percent", display_name="Regionen ab", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", display_name="Regionen bis", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Außerhalb des Zeitfensters wirkt nur der gemeinsame Szenenprompt."),
                io.Int.Input("seed", default=0, min=0, max=reference.MAX_REFERENCE_SEED,
                             control_after_generate=io.ControlAfterGenerate.fixed, tooltip="Seed für Ollama."),
                io.String.Input("ollama_url", default=reference.DEFAULT_OLLAMA_URL, advanced=True),
                io.Combo.Input("context_length", options=list(reference.OLLAMA_CONTEXT_LENGTH_CHOICES),
                               default="8192", advanced=True),
                io.Float.Input("temperature", default=0.3, min=0.0, max=2.0, step=0.01, advanced=True),
                io.Combo.Input("detail_level", display_name="Detailgrad", options=list(reference.DETAIL_GUIDANCE),
                               default="Kompakt", advanced=True,
                               tooltip="Kompakt hält Szene und Einzelbeschreibungen kurz. Für viele Vorgaben Ausführlich wählen."),
                io.Mask.Input("mask_1", optional=True, tooltip="Eigene Maske für Region 1. Ohne zweite Maske wird das Gegenstück berechnet."),
                io.Mask.Input("mask_2", optional=True, tooltip="Eigene Maske für Region 2. Zwei Masken dürfen sich überlappen oder Lücken lassen."),
                io.String.Input("scene_prompt", optional=True, force_input=True,
                                tooltip="Alle drei Texte verbinden, um die interne Ollama-Analyse zu überspringen. "
                                        "Bei Ollama Reference Prompt die Ausgabe Beides wählen."),
                io.String.Input("region_1_prompt", optional=True, force_input=True, tooltip="Fertiger Text für links oder oben."),
                io.String.Input("region_2_prompt", optional=True, force_input=True, tooltip="Fertiger Text für rechts oder unten."),
                io.Combo.Input("regional_mode", display_name="Regionalmodus", optional=True,
                               options=[STANDARD, PAIR, LOCAL_COLORS], default=STANDARD,
                               tooltip="Zwei Motive trennt die gemeinsame Handlung von Aussehen und Zubehör. "
                                       "Farben nur regional lässt die gemeinsame Palette weg. "
                                       "Fertige Texte werden in jedem Modus unverändert übernommen."),
                io.Combo.Input("strength_curve", display_name="Stärkeverlauf", optional=True,
                               options=list(CURVES), default=CURVES[0],
                               tooltip="Nach Modus nutzt im Standard konstante Stärke und bei zwei Motiven drei Stufen. "
                                       "Bei Stärke 1 gelten 0,75 / 0,40 / 0,75 für 0–30 / 30–70 / 70–100 % "
                                       "des gewählten Zeitfensters. Stärke 0 schaltet das Motiv samt Details aus."),
                io.Mask.Input("detail_mask_1", optional=True, tooltip="Separate Maske für Kopf oder Detail von Motiv 1."),
                io.Mask.Input("detail_mask_2", optional=True, tooltip="Separate Maske für Kopf oder Detail von Motiv 2."),
                io.String.Input("detail_1_prompt", optional=True, force_input=True,
                                tooltip="Detailtext für Motiv 1. Ohne Detailmaske wirkt er in Region 1."),
                io.String.Input("detail_2_prompt", optional=True, force_input=True,
                                tooltip="Detailtext für Motiv 2. Ohne Detailmaske wirkt er in Region 2."),
                *style.inputs(),
                sculpt_input(),
                io.Combo.Input("target_profile", display_name="Zielmodell", optional=True,
                               options=list(TARGETS), default=AUTO,
                               tooltip="Automatisch erkennt Anima, Krea 2, MOSS und SDXL. Bei CLIP-L + CLIP-G "
                                       "Pony V6 oder Illustrious XL selbst auswählen. Ändert die Promptform, "
                                       "lädt keinen Checkpoint. Fertig angeschlossene Texte bleiben unverändert."),
                io.Boolean.Input("protect_expression", display_name="Mimik absichern", optional=True, default=True,
                                 tooltip="Für Anima, Krea 2 und MOSS. Eine Vorlage mit Rolle Gesichtsausdruck pro "
                                         "fester Region wählen. Die Node übernimmt Augen, Brauen und Mund in Szene "
                                         "und Kopftext. Damit wirkt die Mimik auch außerhalb des regionalen Zeitfensters. "
                                         "Eigene Mimikvorgaben und verbundene Detailtexte haben Vorrang."),
            ],
            outputs=[
                io.Conditioning.Output("positive"), io.Conditioning.Output("negative"),
                io.Mask.Output("mask_1"), io.Mask.Output("mask_2"),
                io.String.Output("prompt"), io.String.Output("region_1"), io.String.Output("region_2"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def validate_inputs(cls, ollama_model):
        return reference.OnekoOllamaReferencePrompt.validate_inputs(ollama_model)

    @classmethod
    def execute(cls, clip, instruction, ollama_model, references, negative_prompt="", orientation="Links / Rechts",
                width=1024, height=1024, split=0.5, feather=0.1, strength_1=1.0, strength_2=1.0,
                start_percent=0.0, end_percent=1.0, seed=0, ollama_url=reference.DEFAULT_OLLAMA_URL,
                context_length="8192", temperature=0.3, detail_level="Kompakt", mask_1=None, mask_2=None,
                scene_prompt=None, region_1_prompt=None, region_2_prompt=None, regional_mode=STANDARD,
                strength_curve=CURVES[0], detail_mask_1=None, detail_mask_2=None,
                detail_1_prompt=None, detail_2_prompt=None, style_medium=True, style_technique=True,
                style_ornaments=False, style_shape_language=False, sculpt=None, target_profile=AUTO,
                protect_expression=True):
        if start_percent > end_percent:
            raise ValueError("Regionen ab darf nicht größer als Regionen bis sein.")
        profile = _profile(clip, target_profile)
        sides = AXES[orientation]
        paired = regional_mode != STANDARD
        staged = strength_curve == "Drei Stufen" or (strength_curve == "Nach Modus" and paired)
        supplied = (scene_prompt, region_1_prompt, region_2_prompt)
        external = any(text is not None for text in supplied)
        warnings = []
        reference_report = []
        selection = style.Selection(style_medium, style_technique, style_ornaments, style_shape_language)
        details = (detail_1_prompt, detail_2_prompt)
        expressions = None
        if not external:
            references = _positioned_references(references, orientation)
            if protect_expression and profile not in xl.PROFILES:
                enabled = [text is None and strength > 0 and start_percent < end_percent
                           for text, strength in zip(details, (strength_1, strength_2))]
                expressions = RegionalExpressions(sides, enabled, reference_report)
        if external:
            if None in supplied or not scene_prompt.strip():
                raise ValueError("Für fertige Texte scene_prompt, region_1_prompt und region_2_prompt verbinden. "
                                 "Der Szenenprompt darf nicht leer sein.")
            prompt, first, second = (text.strip() for text in supplied)
        elif paired or profile in xl.PROFILES:
            options = {"seed": seed, "temperature": temperature, "top_p": reference.DEFAULT_TOP_P,
                       "top_k": reference.DEFAULT_TOP_K, "num_ctx": int(context_length)}
            prompt, first, second, *details = _regional_prompts(
                instruction, references, profile, sides,
                regional_mode == LOCAL_COLORS, ollama_model, ollama_url, options, detail_level, warnings, details,
                selection, paired, reference_report, detail_mask_1 is not None or detail_mask_2 is not None, expressions,
            )
        else:
            result = reference.OnekoOllamaReferencePrompt.execute(
                instruction, ollama_model, profile, references,
                seed=seed, ollama_url=ollama_url,
                context_length=context_length, temperature=temperature, output_mode="Beides",
                fill_mode="Alle Felder ergänzen", detail_level=detail_level,
                style_medium=style_medium, style_technique=style_technique, style_ornaments=style_ornaments,
                style_shape_language=style_shape_language, _regional_axes=sides, _regional_expressions=expressions,
            )
            fields = dict(zip(reference.OUTPUT_KEYS, result.args))
            prompt = fields["prompt"]
            first, second = (fields[side] for side in sides)
            warnings.extend(result.ui["reference_warnings"])
            if not all(isinstance(text, str) for text in (prompt, first, second)):
                raise ValueError("Ollama konnte die Szene und beide Regionen nicht vollständig erstellen. "
                                 + " ".join(warnings))
        if expressions is not None:
            prompt, details = expressions.apply(prompt, details, profile)
        if not external and any(k.startswith("role_") and v == "Farbpalette" for k, v in references.items()):
            prompt, first, second = (_remove_palette_codes(text, instruction) for text in (prompt, first, second))
            if paired or profile in xl.PROFILES:
                details = [_remove_palette_codes(text, instruction) if custom is None else text
                           for text, custom in zip(details, (detail_1_prompt, detail_2_prompt))]

        masks = _region_masks(width, height, sides[0] == "left", split, feather, mask_1, mask_2)
        texts = [first, second]
        detail_starts = [None, None]
        local_masks = list(masks)
        strengths = [strength_1, strength_2]
        labels = list(REGION_LABELS)
        tag_lists = not external and profile in reference.TAG_PROFILES
        for i, mask in enumerate((detail_mask_1, detail_mask_2)):
            detail = (details[i] or "").strip()
            if not detail:
                if mask is not None and strengths[i] > 0:
                    warnings.append(f"Detailmaske {i + 1} hat keinen eigenen Text und wird übersprungen.")
                continue
            if mask is None:
                separator = ", " if tag_lists or (not external and profile == "sdxl" and
                                                   not texts[i].endswith((".", "!", "?"))) else " "
                detail_starts[i] = len(texts[i]) + len(separator) if texts[i] else 0
                texts[i] = separator.join(filter(None, (texts[i], detail)))
                continue
            texts.append(detail)
            detail_starts.append(0)
            local_masks.append(_resize_mask(mask, width, height))
            strengths.append(strengths[i])
            labels.append(f"Detail {i + 1}")

        requests = []
        for label, text, strength, detail_start in zip(labels, texts, strengths, detail_starts):
            active = strength > 0 and start_percent < end_percent
            if active and not text:
                warnings.append(f"{label} hat keinen eigenen Text und wird übersprungen.")
            requests.append((label, text if active and text else None, detail_start))
        positive, negative, regions, sculpt_report = encode_prompts(
            clip, prompt, negative_prompt, requests, sculpt, warnings,
        )
        local = _combine_masked_conditionings(regions, local_masks, strengths, len(regions), "default")
        positive.extend(_timed_regions(local, start_percent, end_percent, staged))
        if profile in xl.PROFILES:
            # Every mask describes the same canvas. SDXL uses its full dimensions for both ADM branches.
            size = dict(width=width, height=height, crop_w=0, crop_h=0, target_width=width, target_height=height)
            positive = node_helpers.conditioning_set_values(positive, size)
            negative = node_helpers.conditioning_set_values(negative, size)

        source = "Externe Texte" if external else f"Ollama · {ollama_model}"
        layout = "Eigene Masken" if mask_1 is not None or mask_2 is not None else f"Teilung {split:g} · Übergang {feather:g}"
        settings = [
            f"{profile} · {source}", f"{width} × {height} · {orientation} · {layout}",
            f"Stärken {strength_1:g} / {strength_2:g} · Zeitfenster {start_percent:g}–{end_percent:g}",
        ]
        if target_profile != AUTO or profile in xl.PROFILES:
            description = ("Automatisch → SDXL · Pony V6 und Illustrious XL manuell wählen"
                           if target_profile == AUTO else target_profile)
            settings.append(f"Zielmodell · {description}" + (" · CLIP-L + CLIP-G" if profile in xl.PROFILES else ""))
        if paired:
            settings.append(regional_mode + (" · externe Zuordnung unverändert" if external else ""))
        if not external and any(role == "Style" for _, role, _, _ in reference._reference_frames(references)):
            active = ["Stilname"]
            for enabled, label in ((selection.medium, "Bildmedium"), (selection.technique, "Zeichentechnik"),
                                   (selection.ornaments, "Ornamentik"), (selection.shape_language, "Formensprache")):
                if enabled:
                    active.append(label)
            settings.append("Stilauswahl · " + " + ".join(active))
        if staged:
            for i, strength in enumerate(strengths[:2], 1):
                settings.append(f"Region {i} · 0–30 / 30–70 / 70–100 % · "
                                f"{strength * 0.75:g} / {strength * 0.40:g} / {strength * 0.75:g}")
        report = "\n".join([
            *settings, *reference_report, *sculpt_report, f"Szene\n{prompt}",
            *(f"{label}\n{text}" for label, text in zip(labels, texts)), *warnings,
        ])
        return io.NodeOutput(positive, negative, *masks, prompt, *texts[:2], report,
                             ui={"reference_warnings": warnings})


NODE_CLASS_MAPPINGS = {"OnekoOllamaRegionalConditioning": OnekoOllamaRegionalConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoOllamaRegionalConditioning": "Ollama Regional Conditioning (Oneko)"}
