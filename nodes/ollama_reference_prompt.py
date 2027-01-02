import json
import logging
import re
import urllib.error
import urllib.request
from functools import lru_cache

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker
from PIL import ImageColor

from . import krea2_prompt as krea2
from . import reference_expression as expression
from . import reference_face_shapes
from . import reference_scene as scene_text
from . import reference_style as style
from .anima_details import clarify_boot_height, frame_full_body, full_body_tags, missing_details
from .anima_tags import validate_anima_counts
from .moss_caption import deduplicate_caption, refine_figure
from .ollama_prompt_refiner import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_STYLE_CLUSTER,
    MOSS_QUOTED_PATTERN,
    OLLAMA_CONTEXT_LENGTH_CHOICES,
    SPATIAL_INPUT_KEYS,
    TARGET_PROFILES,
    _anima_base_prompt_from_provided,
    _krea2_literals,
    _validate_krea2_scene,
    _moss_visible_literals,
    _normalize_generate_url,
    _offset_ollama_seed,
    _ollama_model_capabilities,
    _ollama_model_names,
    _spatial_fallback_text,
    _unload_ollama_model,
    _validate_moss_visible_text,
    _validate_subject_counts,
)
from .ollama_vision_captioner import _image_tensor_to_pil, _image_to_base64_jpeg
from .random_vocab_string_list import _load_words
from .reference_scene import REGION_HINTS, target_clause as _target_clause


DEFAULT_MODEL = "hf.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive:Q6_K_P"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 64
DEFAULT_DETAIL = "Ausführlich"
MAX_SOCKETS = 16
MAX_REFERENCE_SEED = 0x7FFFFFFFFFFFFFFF
TIMEOUT_SECONDS = 240
OUTPUT_MODES = ("Prompt", "Präprompt", "Beides")
FILL_MODES = ("Nur Vorgaben", "Alle Felder ergänzen")
REFINER_KEYS = ("word_salad", "style_anchor", *SPATIAL_INPUT_KEYS)
OUTPUT_KEYS = ("prompt", *REFINER_KEYS)
POSITIONS = {"Automatisch": None, "Links": "left", "Rechts": "right", "Oben": "top",
             "Unten": "bottom", "Mitte": "center"}
LEGACY_PEOPLE = {"Person links": "Links", "Person mittig": "Mitte", "Person rechts": "Rechts"}
ROLE_GUIDANCE = {
    "Motiv": "The principal subject or object, its distinctive shape, appearance, materials and markings.",
    "Hintergrund": "Keep the setting from near ground to horizon, its distinctive objects, time and light. "
                   "Exclude people and unrelated props. Preserve environmental features near the frame edges.",
    "Style": "Transfer the medium and distinctive rendering technique to the new scene. "
             "Exclude the source subjects, costumes, objects, lettering, composition and setting.",
    "Szene": "The overall situation, setting, staging, activity and spatial relationships. "
             "Adapt them to the people and action in the written scene.",
    "Person": "Transfer compatible facial features and hair to the written character. The requested identity, "
              "age, species and appearance take priority. Keep the assigned outfit, pose and expression separate.",
    "Farbpalette": "Only the dominant and accent color names, tones and their relative proportions. "
                   "Exclude light direction, materials, object names and locations.",
    "Licht": "Only light direction, softness, color temperature, highlights and shadows.",
    "Gesicht": "Apply the facial features and hair to the requested subject without adding another person.",
    "Gesichtsausdruck": "Transfer only the visible facial expression and its intensity to the intended subject. "
                        "Exclude identity, age, permanent facial features, hair, gaze direction and pose.",
    "Pose": "Only body posture, orientation, gesture, gaze and limb positions, independent of appearance.",
    "Kleidung": "List visible garments, fabrics and colors as short English noun phrases, at most 25 words. "
                "Exclude the wearer's identity, body, pose and surroundings.",
    "Kameraperspektive": "Only viewing angle, camera height, shot distance, lens perspective and depth of field.",
    "Bildaufbau": "Only composition: framing, balance, negative space, spatial layers and visual hierarchy. "
                  "Describe the layout independently of the depicted objects.",
}
ATTRIBUTE_ROLES = {"Farbpalette", "Licht", "Kameraperspektive", "Bildaufbau"}
PORTRAIT_ROLES = {"Person", "Gesicht"}
EMPTY_OBSERVATIONS = frozenset({"", "none", "n/a", "unknown", "not visible", "unclear", "null"})
PERSON_DETAILS = {"Gesicht": "facial features", "Gesichtsausdruck": "facial expression",
                  "Kleidung": "clothes and accessories", "Pose": "pose and gesture"}
NOTE_DETAIL = {
    "Automatisch": "Use only the detail needed for the scene. Never pad the notes.",
    "Normal": "Keep the scene description focused and use short regional phrases.",
    "Kompakt": "Keep word_salad to one or two sentences. Use one short phrase per other field. "
               "State each action once. Do not summarize the scene again.",
    "Ausführlich": "Use concise, specific visual descriptions. Keep each regional note to one short phrase or sentence.",
    "Sehr ausführlich": "Preserve fine distinctions in appearance, materials, gestures, light and composition.",
}
RESPONSE_FIELDS = {
    "style": style.FIELDS,
    "portrait": {
        "face": {"type": "string", "maxLength": 160,
                 "description": "Stable features, face shape, age group, ears and glasses."},
        "hair": {"type": "string", "maxLength": 120, "description": "Scalp hair color, length, cut and texture."},
        "facial_hair": {"type": "string", "maxLength": 60,
                        "description": "Beard, moustache or stubble only, otherwise empty."},
    },
    "background": {
        "time_of_day": {"type": "string", "enum": ["", "dawn", "morning", "noon", "afternoon", "daylight",
                                                   "evening", "dusk", "night"]},
        "landmark": {"type": "string", "maxLength": 80,
                     "description": "Most distinctive environmental detail, including color or glow."},
        "details": {"type": "string", "maxLength": 480, "description": "Setting, depth, light and atmosphere."},
    },
    "expression": {
        **{key: {"type": "string", "enum": ["none", *values]} for key, values in expression.EFFECTS.items()},
        "face_marks": {"type": "string", "enum": ["none", "sweat", "tears", "sweat and tears"],
                       "description": "Visible expressive droplets only. Check where each starts."},
        "eyes_and_brows": {"type": "string", "maxLength": 100,
                           "description": "Eyelid tension and eyebrow movement."},
        "mouth_and_cheeks": {"type": "string", "maxLength": 100,
                             "description": "Mouth corners, lips, jaw tension and cheek movement."},
        "expression": {"type": "string", "maxLength": 48,
                       "description": "One specific English emotion or expression, as a noun."},
        "intensity": {"type": "string", "enum": ["", "subtle", "clear", "intense"]},
    },
    "details": {
        "source_only": {"type": "string", "maxLength": 96, "description": "Brief labels for excluded elements."},
        "details": {"type": "string", "minLength": 1, "maxLength": 768,
                    "description": "Transferable visual evidence. Describe markings by appearance. "
                    "Transcribe only explicitly requested, plainly legible text. Omit guesses."},
    },
    "attributes": {
        "source_only": {"type": "string", "description": "Incidental lettering and source elements outside the assigned role."},
        "details": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "seen_on": {"type": "string", "description": "The source object or marking being inspected."},
                    "attribute": {"type": "string", "description": "One independently usable attribute for the destination scene."},
                },
                "required": ["seen_on", "attribute"],
                "additionalProperties": False,
            },
        },
    },
    "prompt": {"prompt": {"type": "string"}},
    "regional": {key: {"type": "string"} for key in
                 ("scene", "garment_1", "garment_2", "colors_1", "colors_2", "pattern_1", "pattern_2",
                  "body_1", "body_2", "head_1", "head_2")},
    "preprompt": {key: {"type": "string"} for key in REFINER_KEYS},
    "both": {key: {"type": "string"} for key in OUTPUT_KEYS},
}
RESPONSE_FIELDS["regional_expression"] = {**RESPONSE_FIELDS["expression"], **expression.MOVEMENT_FIELDS}
LIGHT_AND_COLOR_TERMS = frozenset(
    "licht lichtführung lichtrichtung lichtstimmung beleuchtung farbe farben farbpalette farbgebung farbstimmung "
    "light lighting illumination color colors colour colours palette".split()
)
ROLE_CONNECTIVES = frozenset(
    "nur ausschließlich und die der das aus dem vom bild referenz übernehmen verwenden benutzen als "
    "only just and the from image reference use transfer apply for".split()
)
COLOR_ASSIGNMENT = re.compile(
    r"^(?:nur\s+|only\s+)?(?:die\s+|the\s+)?(?:farbe|colou?r)\s+(?:des|der|für|of|for)\s+",
    re.IGNORECASE,
)
LIGHT_TERMS = frozenset("licht lichtführung lichtrichtung lichtstimmung beleuchtung light lighting illumination".split())
PLACEMENTS = {"links": "left", "rechts": "right", "oben": "top", "unten": "bottom",
              "left": "left", "right": "right", "top": "top", "bottom": "bottom"}
BASIC_COLORS = {name: ImageColor.getrgb(name) for name in
                "black white gray silver red maroon brown orange yellow olive green lime teal cyan blue navy "
                "indigo purple magenta pink".split()}
ONE_SENTENCE = re.compile(r"\b(?:ein(?:e[nmrs]?)?|one|single|1)(?:\s+\w+){0,3}\s+(?:satz|sentence)\b", re.IGNORECASE)
LENGTH_REQUEST = re.compile(
    r"\b(?:\d+|ein(?:e[nmrs]?)?|zwei|drei|vier|fünf|one|single|two|three|four|five)"
    r"(?:\s+\w+){0,3}\s+(?:s[aä]tz(?:en?)?|w[oö]rt(?:ern?|e)?|abs[aä]tz(?:en?)?|sentences?|words?|paragraphs?|tags?)\b"
    r"|\b(?:kurz\w*|knapp\w*|ausführlich\w*|short|brief|concise|long|detailed)\s+"
    r"(?:(?:englisch\w*|english)\s+)?(?:bildprompt|prompt|beschreibung|description|caption)\b"
    r"|\b(?:fasse dich kurz|halte dich kurz|keep it (?:short|brief)|in brief)\b",
    re.IGNORECASE,
)
# Remove speculative readings from the model's English observations before the synthesis can turn them
# into definite inscriptions. Literal text supplied by the user never goes through this filter.
UNCERTAIN_READING = re.compile(
    r"""\s*\((?=[^()]*\b(?:likely|perhaps|possibly|probably|presumably)\b)"""
    r"""(?=[^()]*(?:["“‘']|\b(?:word|text|letters?|reads?|reading)\b))[^()]*\)"""
    r"""|(?:,\s*)?\b(?:(?:partly|partially|barely|poorly|not clearly)\s+(?:legible|readable)"""
    r"""|(?:possibly|probably|perhaps|may|might|could|seems? to|appears? to)\s+(?:reads?|says?|spells?))\b[^.;\n]*""",
    re.IGNORECASE,
)
# The Refiner compiles several long sections. These conventions apply to one positive prompt.
PROFILE_STYLE = {
    "pony_v6": "Pony V6: use score_9, score_8_up, score_7_up, then compact visual and composition tags.",
    "illustrious": "Illustrious XL: use concise booru-style tags for subject, action, composition, setting and style.",
    "pony_v7": f"Pony V7: start with score_9 and style_cluster_{DEFAULT_STYLE_CLUSTER}, then use a concrete "
               "foreground and background caption. Include a rating only if requested.",
    "z_image": "Z-Image: write natural visual prose, subject and composition first, then setting, lighting and medium.",
    "anima": "Anima: begin with one short line of comma-separated lowercase tags, followed on the next line "
             "by natural English sentences. Keep the tag line to optional quality/meta/year/safety tags, "
             "then @artist, exact count, framing and a few medium or style tags. List each quality once. "
             "Keep subject descriptions in prose. Use spaces instead "
             "of underscores except in score_1 through score_9. Never use _up scores. Only include artists, "
             "scores or safety tags explicitly requested by the user. In prose, state the subject count and "
             "pair each character's name and series, if supplied, with that character's own appearance, "
             "placement and action before describing the setting and light.",
    "wan2_2_video": "Wan 2.2: write one continuous shot. Establish the opening frame, describe the subject's "
                    "motion and camera behavior over time, and end with the resulting composition.",
    "krea2": "Krea 2: " + krea2.CAPTION,
    "moss_image": "MOSS-Image: write complete English sentences. Open with the medium, style, framing and "
                  "viewpoint, then give the precise number and positions of the main subjects. Introduce each "
                  "person once and use pronouns for later actions. Tie appearance, "
                  "clothing, materials, pose, action and expression to the correct subject. Move from foreground "
                  "to background, then light, shadows, colors and distinctive details. Omit irrelevant details, "
                  "repetition, tag lists and model controls.",
}
TAG_PROFILES = {"pony_v6", "illustrious"}
DETAIL_GUIDANCE = {
    "Kompakt": {
        "prose": "Write one or two economical sentences with the decisive visual details.",
        "tags": "Choose about 8–14 distinct comma-separated tags, prioritizing the requested visual features.",
    },
    "Ausführlich": {
        "prose": "Aim for 110–170 English words of finished prompt. Establish the composition, develop the "
                 "subject and its distinguishing details, then describe how materials, light and color read "
                 "together in the frame. Use specific visible relationships in each sentence.",
        "tags": "Aim for 20–35 distinct comma-separated visual tags. Cover the subject's distinguishing "
                "features and placement, framing, setting, material, light and palette as applicable.",
    },
    "Sehr ausführlich": {
        "prose": "Aim for 190–260 English words of finished prompt. Develop the overall framing and spatial "
                 "layout, the subject's individual features, pose or geometry, and fine surface detail. "
                 "Follow the light across named elements and place colors and accents precisely. Connect "
                 "these details into a coherent scene in one or two paragraphs.",
        "tags": "Aim for 35–50 distinct comma-separated visual tags when the scene supports them. Describe "
                "fine subject and material features, spatial layers, framing, light and color placement. "
                "Each tag should add an independently renderable detail.",
    },
}


DETAIL_GUIDANCE.update({
    "Automatisch": {"prose": krea2.DETAILS["Automatisch"], "tags": "Include only relevant visual tags."},
    "Normal": {"prose": krea2.DETAILS["Normal"], "tags": "Aim for 15–20 distinct visual tags."},
})


def _default_role(number):
    return "Hintergrund" if number == 2 else "Motiv"


def _reference_option(count):
    fields = []
    for number in range(1, count + 1):
        # A native combo widget over STRING keeps saved role descriptions and existing STRING links valid.
        fields.extend((
            io.Image.Input(f"image_{number}", display_name=f"Bild {number}", optional=True),
            io.String.Input(f"role_{number}", display_name=f"Rolle für Bild {number}", optional=True,
                            default=_default_role(number),
                            extra_dict={"widgetType": "COMBO", "options": list(ROLE_GUIDANCE)},
                            tooltip=f"Welche Merkmale soll Bild {number} liefern? Die Rolle gilt für den ganzen Batch."),
            io.Combo.Input(f"position_{number}", display_name=f"Position für Bild {number}", optional=True,
                           default="Automatisch", options=list(POSITIONS),
                           tooltip="Feste Position im Zielbild aus Betrachtersicht. Automatisch folgt deinem Text. "
                                   "Wähle für Person, Gesichtsausdruck, Pose und Kleidung dieselbe Position."),
        ))
    label = "1 Bild" if count == 1 else f"{count} Bilder"
    return io.DynamicCombo.Option(label, fields)


def _reference_frames(references):
    for number in range(1, MAX_SOCKETS + 1):
        images = references.get(f"image_{number}")
        if images is None:
            continue
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or len(images) == 0:
            raise ValueError(f"image_{number} requires a nonempty IMAGE batch.")
        roles = (references.get(f"role_{number}", _default_role(number)) or "").splitlines()
        position = references.get(f"position_{number}", "Automatisch")
        if position not in POSITIONS:
            raise ValueError(f"Ungültige Position für Bild {number}: {position}")
        if len(roles) > 1 and len(roles) != len(images):
            raise ValueError(f"role_{number}: enter one shared role or one line for each of the {len(images)} images.")
        for index, frame in enumerate(images):
            role = roles[index if len(roles) > 1 else 0].strip() if roles else ""
            label = f"image_{number}" if len(images) == 1 else f"image_{number}[{index + 1}]"
            # Preserve old API inputs, linked strings and individual roles in a legacy batch.
            placement = POSITIONS[position]
            if role in LEGACY_PEOPLE:
                placement = placement or POSITIONS[LEGACY_PEOPLE[role]]
                role = "Person"
            yield label, role or "General visual reference", frame, placement


def _post_chat(url, payload, timeout_seconds=TIMEOUT_SECONDS):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama {payload['model']} HTTP {error.code}: {detail}") from error
    except OSError as error:
        raise RuntimeError(f"Ollama request to {url} failed: {error}") from error
    except ValueError as error:
        raise RuntimeError(f"Invalid JSON response from Ollama at {url}") from error
    if not isinstance(answer, dict):
        raise RuntimeError("Ollama returned an invalid response.")
    if answer.get("error") or not answer.get("done"):
        raise RuntimeError(f"Ollama {payload['model']}: {answer.get('error') or 'incomplete response'}.")
    return answer


def _light_color_only(role):
    # A standalone color assignment can name the source or destination shape. Preserve that name
    # in the role while transferring only the sampled color.
    words = set(re.findall(r"[^\W\d_]+", role.casefold()))
    if COLOR_ASSIGNMENT.match(role) and not re.search(r"[,;+]|\b(?:und|and|mit|with)\b", role, re.IGNORECASE):
        return True
    return bool(words & LIGHT_AND_COLOR_TERMS) and words <= LIGHT_AND_COLOR_TERMS | ROLE_CONNECTIVES


def _solid_swatch(frame):
    extrema = _image_tensor_to_pil(frame).getextrema()
    if any(low != high for low, high in extrema):
        return None
    rgb = tuple(low for low, _ in extrema)
    name = min(BASIC_COLORS, key=lambda color: sum((a - b) ** 2 for a, b in zip(rgb, BASIC_COLORS[color])))
    return f"{name} (exact sRGB #{bytes(rgb).hex().upper()})"


def _opening_sentence(prompt):
    quoted = [match.span() for match in MOSS_QUOTED_PATTERN.finditer(prompt)]
    for boundary in re.finditer(r"""[.!?]+["”’'“]?(?=\s+\S)""", prompt):
        first = prompt[:boundary.end()]
        if any(start < boundary.end() < end for start, end in quoted):
            continue
        if first.endswith(('"', "”", "’", "'", "“")) and prompt[boundary.end():].lstrip()[:1].islower():
            continue
        if re.search(r"\b(?:Mr|Mrs|Ms|Dr|St|e\.g|i\.e|[A-Z])\.$", first):
            continue
        return first
    return prompt


def _observe_reference(label, role, frame, instruction, ollama_url, model, options, placement=None,
                       *, pose_positions=(), krea_scene=False, timeout_seconds=TIMEOUT_SECONDS, guidance="",
                       paired=False, regional_expression=False, seed_max=MAX_REFERENCE_SEED):
    note = {"image": label, "role": role}
    focus = ROLE_GUIDANCE.get(role)
    if focus:
        note["use_only"] = focus
    if placement:
        note["placement"] = placement
    if role == "Person":
        note["role"] = "person"

    # Older workflows can still supply a free-form role, including per-frame batch roles.
    color_or_light = _light_color_only(role)
    if color_or_light and not LIGHT_TERMS.intersection(re.findall(r"[^\W\d_]+", role.casefold())):
        swatch = _solid_swatch(frame)
        if swatch is not None:
            note["details"] = [swatch]
            last_word = re.findall(r"[^\W\d_]+", role.casefold())[-1]
            if not placement and last_word in PLACEMENTS:
                note["placement"] = PLACEMENTS[last_word]
            return note

    if role == "Pose" and paired and not placement:
        field = "details"
        observation = (
            "Identify the main physical interaction between the two subjects in this image. "
            "In details name the action first, then describe their relative pose and contact in one short "
            "English sentence. Follow each limb from its own shoulder. Include only visible evidence. "
            "Omit identity, species, clothes, colors and setting. Leave source_only empty."
        )
    elif role == "Pose" and pose_positions:
        field = "poses"
        observation = (
            "Describe the main action in this image. Locate the actors by their torsos: "
            + ", ".join(pose_positions) + " from the viewer's perspective. "
            "Start at each actor's shoulder and follow the arm outwards. In gestures report only "
            "purposeful actions such as waving or carrying something, each once. Owner is where the "
            "torso is, even if the outstretched arm ends across the picture. Do not list fingers, "
            "resting hands or guesses. An observer needs no gesture. Use [] if there is no action. "
            "In each position field describe only stance and facing direction in a short English phrase. "
            "Omit appearance and scenery. Leave unmatched positions empty."
        )
    elif role == "Pose":
        field = "pose"
        observation = (
            "Describe only the principal figure's pose in English. " + focus +
            " Give up to six distinct observations, at most 35 words total. In seen_on name the body part. "
            "In attribute describe its position or action as a self-contained phrase. Mention each action once. "
            "Omit clothing and scenery. Put any props in source_only. Use an empty list if no pose is visible."
        )
    elif role in PORTRAIT_ROLES:
        # Source outfits easily override an explicitly requested costume in the final prompt.
        # Limit the model's output fields before the scene is composed.
        field = "portrait"
        observation = (
            "Describe the main face in short English phrases, at most 12 words per field. Record stable "
            "traits such as face shape, eye color, ears and visible glasses. For hair give only color, length, "
            "cut and texture. Omit hair ornaments and head coverings. Put any beard, stubble or moustache "
            "exclusively in facial_hair. Exclude expressions, gender labels, clothing, hats, text, names, "
            "pose, gaze and setting. Use empty strings for features that are not visible."
        )
    elif role == "Hintergrund":
        field = "background"
        observation = (
            "Read the whole environment in English. Scan the lower corners and edges as well as the distance. "
            "In landmark name the most distinctive object or cluster of this setting in 2 to 6 words. "
            "If it emits light, include the word glowing and the object name. Leave empty if none stands out. "
            "Identify time_of_day from sky and lighting only when clear. Check for stars and moonlight "
            "before choosing dusk. Light shafts alone do not imply daylight. In details give only short "
            "phrases for terrain, atmosphere, colors and light sources, "
            "at most 30 words total. Keep objects on both sides. " + focus
        )
    elif role == "Gesichtsausdruck":
        field = "regional_expression" if regional_expression else "expression"
        observation = (
            expression.OBSERVE +
            "Describe eyes and brows, mouth and cheeks in short phrases. face_marks: use none for dry skin. "
            "Sweat starts on skin, tears start at an eyelid. Name the emotion as a single noun. "
            "Distinguish fear (alert open eyes, lifted inner brows, tense parted lips) from sadness (drooping "
            "eyelids, downturned lips) and "
            "surprise (relaxed round mouth). Lowered brows and a tense jaw can show anger. "
            "Consider other expressions equally. Rate visible intensity. Leave all fields empty if no face is readable. "
            + focus
        )
        if regional_expression:
            observation += "\n" + expression.OBSERVE_MOVEMENT
    elif role == "Style":
        field = "style"
        observation = style.OBSERVE + "\n" + focus
    elif role in ATTRIBUTE_ROLES or color_or_light:
        field = "attributes"
        observation = (
            "Extract only the assigned visual properties in English. For each property put the source object "
            "in seen_on and the transferable characteristic alone in attribute. The attribute must stand on its "
            "own in another scene without naming the source subject, objects or location. "
        ) + (focus or "For color give color names. For lighting give direction, softness, highlights and shadows.")
    else:
        field = "details"
        observation = (
            "Inspect this image for the assigned role. In details give the relevant, directly visible features "
            "in short English phrases without repetition. Skip unrelated subjects, props, incidental lettering "
            "and features replaced by the written scene. Leave source_only empty or give up to three short "
            "labels for excluded elements. Transcribe words only if requested and clearly legible. "
        ) + (focus or "Describe the features the role asks for, including exact shapes and colors where relevant.")
    if krea_scene and role == "Motiv":
        observation = (
            "Describe the visible subjects in short factual English sentences in details. Count each group "
            "separately. Describe the viewer's left first, then the right. State the exact number, color, "
            "shape and position of each group. Preserve spacing. Include only visible facts. Leave source_only "
            "empty. Do not invent text or scenery. " + focus
        )
    elif krea_scene and role == "Szene":
        observation = (
            "Describe the entire visible scene in details, including all subjects across the full width "
            "of the image. Scan left, center and right before answering. Write a single short English "
            "paragraph with each subject's count, shape, color, position and action, their relative "
            "placement and the setting. Do not infer hidden objects. Leave source_only empty."
        )
    if guidance:
        observation += "\n" + guidance
    image, _, _ = _image_to_base64_jpeg(frame)
    # Small vision models sometimes describe the requested scene instead of the photograph.
    # Presets already define the evidence to extract. Keep scene context for custom roles.
    if instruction and role not in ROLE_GUIDANCE:
        observation += "\nUse this scene only to select relevant evidence. Never infer unseen details: " + instruction
    elif role in ("Motiv", "Szene", "Hintergrund") and re.search(
        r"\b(?:schrift\w*|beschrift\w*|aufschrift\w*|text\w*|lettering|transcrib\w*)\b", instruction, re.IGNORECASE
    ):
        observation += "\nInclude only clearly legible text from the reference."
    # Destination in the new scene must not affect which face is described in the source.
    assigned = "portrait" if field == "portrait" else role
    message = {"role": "user", "images": [image], "content": observation + "\nAssigned role: " + assigned}
    try:
        budget = 512 if field == "pose" else 1536
        details = _chat_text(ollama_url, model, message, field, {**options, "num_predict": budget},
                             pose_positions=pose_positions, timeout_seconds=timeout_seconds, paired=paired,
                             seed_max=seed_max)
        if field in ("expression", "regional_expression") and isinstance(details, dict) and details:
            shapes = reference_face_shapes.inspect_face(_image_tensor_to_pil(frame))
            if shapes:
                details = expression.visible_expression({**details, **shapes})
        if field == "poses":
            poses, gestures = details
            disputed = {action: owners for action, owners in gestures.items() if len(owners) > 1}
            if disputed:
                gestures.update(_check_gesture_owners(ollama_url, model, message, options, disputed))
            for action, owners in gestures.items():
                for owner in owners:
                    if action.casefold() not in poses[owner].casefold():
                        poses[owner] = "; ".join(filter(None, (poses[owner], action)))
            details = poses
        note["details"] = details
    except RuntimeError as error:
        number = label.removeprefix("image_")
        raise RuntimeError(f"Bild {number} ({role}): {error}") from error
    return note


def _omit_source_beard(instruction, placement):
    scene = _target_clause(instruction, placement)
    if re.search(r"\b(?:glatt\s*rasiert\w*|bartlos\w*|ohne (?:einen )?\w*bart|clean[- ]shaven|beardless)\b", scene):
        return True
    requested = re.search(r"\b(?:\w*bart|beard\w*|mou?stache\w*|stubble|goatee|facial hair)\b", scene)
    return (not requested and bool(re.search(r"\b(?:frau(?:en)?|elfe|wom[ae]n|weiblich\w*|female)\b", scene))
            and not re.search(r"\b(?:mann|männer|m[ae]n|männlich\w*|male)\b", scene))


def _observe_scene(frames, instruction, url, model, options, *, krea_scene=False, skipped=None, paired=False,
                   expressions=None, detailed_faces=False):
    # Read all destinations first. A shared pose can be wired before the portraits.
    positions = {pos for _, role, _, pos in frames if pos and role in PORTRAIT_ROLES}
    fixed_poses = {pos for _, role, _, pos in frames if role == "Pose" and pos}
    destinations = tuple(pos for pos in POSITIONS.values() if pos in positions)
    notes = []
    for label, role, frame, placement in frames:
        shared = role == "Pose" and not placement and len(destinations) > 1 and not paired
        detailed_face = role == "Gesichtsausdruck" and (
            detailed_faces or (expressions is not None and placement in expressions.sides))
        note = _observe_reference(label, role, frame, instruction, url, model, options, placement,
                                  pose_positions=destinations if shared else (), krea_scene=krea_scene,
                                  paired=paired, regional_expression=detailed_face)
        if role in PORTRAIT_ROLES and isinstance(note["details"], dict) and _omit_source_beard(instruction, placement):
            note["details"].pop("facial_hair", None)
        if role == "Gesichtsausdruck" and not note["details"]:
            if skipped is not None:
                skipped.append(f"Bild {label.removeprefix('image_')} übersprungen – keine Mimik erkennbar")
            continue
        if shared:
            for position, pose in note["details"].items():
                if pose and position not in fixed_poses:
                    notes.append({**note, "placement": position, "details": [pose]})
        else:
            notes.append(note)
    return notes


def _placement_instructions(notes):
    groups = {}
    for note in notes:
        if note.get("placement"):
            groups.setdefault(note["placement"], []).append(note)
    if not groups:
        return ""
    rules = [
        "Fixed destination positions override conflicting position words in the scene. "
        "For unassigned references follow the scene text. Translate descriptions and positions into natural English."
    ]
    occupied = []
    for position, group in groups.items():
        sources = ", ".join(f"{n['image']} ({n['role']})" for n in group)
        rules.append(f"Fixed {position}: {sources}.")
        portraits = [n for n in group if n["role"] in ("person", "Gesicht")]
        if portraits:
            occupied.append(position)
        if portraits or any(n["role"] == "Gesichtsausdruck" for n in group):
            target = "word_salad" if position == "center" else position
            rules.append(f"Keep the {position} figure's identity, clothing and action together in one clause. "
                         f"For scene notes put this figure's details in {target}.")
            for portrait in portraits:
                if portrait["role"] == "person" and portrait.get("details"):
                    rules.append(f"Identity at {position}: " + json.dumps(portrait["details"], ensure_ascii=False))
            for n in group:
                if n["role"] in PERSON_DETAILS and n["details"]:
                    detail = PERSON_DETAILS[n["role"]]
                    rules.append(f"Required {position} person's {detail}: "
                                 f"{json.dumps(n['details'], ensure_ascii=False)}. "
                                 "Include these in the person's description unless the user replaces them explicitly.")
    if len(occupied) > 1:
        rules.append("Distinct figures at " + ", ".join(occupied) + ". Keep the same assignments in "
                     "the whole scene and regional descriptions. Describe who performs each gesture. "
                     "A reaching hand or a shared object never changes which figure owns a limb. "
                     "Top and bottom indicate location in the frame, never body rotation. "
                     "Do not give an unassigned pose or outfit to every figure.")
    return "\n".join(rules)


def _note_requirements(instruction, notes, fill_mode):
    if fill_mode == "Alle Felder ergänzen":
        return REFINER_KEYS, ()
    assigned = {n.get("placement") for n in notes}
    if any(n["role"] == "Style" and "placement" not in n and n["details"] for n in notes):
        assigned.add("style_anchor")
    # A portrait's source layout or a full-frame background is not a request for four regions.
    # Free-form roles and scene/composition references can specify positions themselves.
    cues = [instruction]
    for note in notes:
        if "placement" not in note:
            cues.append(note["role"])
            if note["role"] in ("Szene", "Bildaufbau"):
                cues.append(json.dumps(note["details"], ensure_ascii=False))
    text = " ".join(cues)
    empty = tuple(k for k, hints in REGION_HINTS.items()
                  if k not in assigned and not re.search(rf"\b(?:{hints})\b", text, re.IGNORECASE))
    return tuple(key for key in REFINER_KEYS if key in assigned), empty


@lru_cache(maxsize=2)
def _vocab_suffix(name):
    try:
        phrases = _load_words(f"resources/{name}.csv")
    except (OSError, RuntimeError) as error:
        logging.warning("Ollama Reference Prompt: %s", error)
        return re.compile(r"(?!)")
    return re.compile(r"(?<!\S)(?:" + "|".join(map(re.escape, sorted(phrases, key=len, reverse=True))) + r")\Z", re.I)


def _separate_rendering(instruction, global_style):
    """Split the trailing style + quality chain, preserving prose and quoted lettering."""
    scene = instruction.rstrip()
    quality = []
    while match := _vocab_suffix("quality_tags").search(scene):
        quality.append(match.group())
        scene = scene[:match.start()].rstrip()
    styles = []
    while match := _vocab_suffix("visual_art_styles").search(scene):
        prefix = scene[:match.start()].rstrip()
        # A standalone tag or a vocabulary chain is distinct from a technique named in prose.
        if not quality and prefix and prefix[-1] not in ".,;:":
            break
        if re.search(r"\b(?:as|in|like|of|als|wie|im Stil von|a|an|the|kein\w*|no|without|ohne)$", prefix, re.I):
            break
        styles.append(match.group())
        scene = prefix
    if not styles or not scene:
        return instruction, []
    cues = quality if global_style else quality + styles
    return scene, list(reversed(cues))


def _reference_phrases(instruction, notes):
    """Short visual facts to keep in each output, unless the scene requests an override."""
    for note in notes:
        detail = note["details"]
        if not isinstance(detail, dict):
            continue
        role, pos = note["role"], note.get("placement")
        if role == "Gesichtsausdruck":
            scene = _target_clause(instruction, pos)
            if not scene_text.has_expression(scene):
                for key in expression.EFFECTS:
                    if detail.get(key):
                        yield pos, detail[key]
                if detail.get("intensity") and detail.get("expression"):
                    yield pos, (detail["intensity"] + " " + detail["expression"]).lower()
        elif role == "Hintergrund":
            scene = _target_clause(instruction, None)
            if (detail.get("time_of_day") and not scene_text.has_time(scene)
                    and not any(n["role"] == "Licht" for n in notes)):
                yield pos, detail["time_of_day"]
            if detail.get("landmark") and not re.search(r"\b(?:no|without|omit|ohne|kein\w*)\b", scene):
                yield pos, detail["landmark"]


def _contains_phrase(text, phrase):
    # Allow short insertions and different prepositions, e.g.
    # "glowing fungi in the path" -> "glowing fungi dotting the path".
    words = re.findall(r"\w+", phrase.casefold())
    keys = [w for w in words if w not in {"a", "an", "the", "of", "on", "in", "at", "by"}]
    if not keys:
        return True
    for sentence in re.split(r"[.!?\n]", text.casefold()):
        tokens = re.findall(r"\w+", sentence)
        for start, token in enumerate(tokens):
            if token != keys[0]:
                continue
            cursor = start + 1
            for key in keys[1:]:
                try:
                    cursor = tokens.index(key, cursor, cursor + 4) + 1
                except ValueError:
                    break
            else:
                return True
    return False


def _missing_phrases(result, phrases, *, compact_positions=False):
    if not phrases or not result:
        return []
    fields = result if isinstance(result, dict) else {"prompt": result}
    missing = []
    prompt = fields.get("prompt", "")
    sections = scene_text.caption_sections(prompt)
    if compact_positions and prompt and not sections:
        # Short captions can use "left ... , right ..." instead of full sentences.
        clauses = list(scene_text.placed_clauses(prompt))
        if {pos for pos, _ in clauses} >= {"left", "right"}:
            sections = {side: " ".join(text for pos, text in clauses if pos == side)
                        for side in ("left", "right")}
    for item in phrases:
        written = isinstance(item, scene_text.Cue)
        pos, phrase = (item.position, item.phrase) if written else item
        checks = []
        if prompt:
            checks.append(("prompt", sections.get(pos, prompt)))
        if "word_salad" in fields:
            key = pos if pos in SPATIAL_INPUT_KEYS else "word_salad"
            # Unplaced written details may be in any of the six complementary notes.
            if written and not pos:
                checks.append(("notes", "\n".join(fields[k] for k in REFINER_KEYS)))
            else:
                checks.append((key, fields[key]))
        for key, text in checks:
            present = item.present(text) if written else _contains_phrase(text, phrase)
            if not present:
                label = f"{key} ({pos})" if pos and pos != key else key
                missing.append(f'{label} "{phrase}"')
    return missing


def _scene_message(instruction, notes, target_profile, guidance, output_mode="Prompt", fill_mode="Nur Vorgaben",
                   detail_level=DEFAULT_DETAIL, *, phrases=(), cues=(), separate_styles=None, reserved_faces=()):
    parts = []
    if reserved_faces:
        # Keep the destinations for the output schema, but don't ask the writer
        # to invent content for empty face observations.
        notes = [n for n in notes if not (n["role"] == "Gesichtsausdruck" and n.get("placement") in reserved_faces)]
    styles = [n for n in notes if n["role"] == "Style"]
    global_styles = [n["details"] for n in styles if not n.get("placement")]
    if styles or separate_styles:
        instruction, rendering = _separate_rendering(instruction, bool(global_styles) or None in (separate_styles or {}))
        parts.append(
            "Art techniques describe how the image looks. Never turn a technique into a character action, "
            "tool, prop, liquid or event. Only show activities requested by the scene."
        )
        if rendering:
            parts.append("Rendering cues only, subordinate to the references: " + ", ".join(rendering))
        if separate_styles:
            parts.append(style.SCENE_ONLY)
            parts.extend(scene_text.translation_hints(instruction))
    if target_profile in ("moss_image", "anima", "krea2"):
        parts.append("Compose one continuous frame. Keep the requested subject count and positions. "
                     "Merge details of the same subject across references and regions. Do not duplicate "
                     "subjects, introduce people into an empty scene or create extra views or panels.")
    if target_profile == "anima":
        parts.append("Keep the count consistent in tags and prose. Retain the requested clothing, footwear, "
                     "accessories, colors, materials and camera angle in every active output. For full-body "
                     "views of a standing person leave space above the head and below both feet.")
    if target_profile in ("moss_image", "krea2"):
        parts.append("Keep requested visible text in quotation marks on its intended surface, including its "
                     "original language, spelling, spacing, punctuation and line breaks. Preserve it in each "
                     "active output (finished prompt and/or scene notes).")
    if output_mode != "Präprompt":
        if separate_styles or (reserved_faces and target_profile == "anima"):
            convention = style.CAPTION
        elif styles and target_profile == "krea2":
            convention = "Krea 2: " + krea2.STYLE_CAPTION
        else:
            convention = PROFILE_STYLE[target_profile]
        parts.extend(("For the prompt field only:\nTarget convention: " + convention,
                      "Detail guidance: " + guidance))
    if output_mode != "Prompt":
        parts.append(
            "Prepare six complementary English notes for one scene. These are plain text inputs to a second "
            "writer, without formatting, instructions, generated model tags or headings.\n"
            "word_salad: the whole situation, subject count, action, who interacts with whom, setting, "
            "background and central subjects. A scene description is never an inscription.\n"
            "style_anchor: short fixed global style, palette, lighting and camera characteristics.\n"
            "left, right, top, bottom: visual details specific to that area. Keep each person's appearance, "
            "outfit and action together. Mention assigned clothing in that person's field. Use natural descriptions "
            "without repeating the field label. Do not repeat the entire scene in each field. " + NOTE_DETAIL[detail_level]
        )
        if separate_styles and None in separate_styles:
            parts.append('Leave style_anchor empty. It is filled separately. Keep requested palette, light, '
                         'viewpoint and any explicit tags in word_salad. Never introduce a new rendering style.')
        elif target_profile == "anima":
            parts.append("In style_anchor keep explicitly supplied @artist and style tags. Do not infer artist "
                         "names or scores from the references. Keep character names with their own descriptions.")
        if fill_mode == "Alle Felder ergänzen":
            fill = "every area" if separate_styles and None in separate_styles else "EVERY field"
            parts.append(f"Write nonempty text in {fill}. Complete unspecified areas with compatible "
                         "environment, surfaces, atmosphere or light. For an unspecified top describe only the "
                         "upper background or overhead light. For an unspecified bottom describe only the lower "
                         "foreground, surface or shadows. Do not retell the action in unassigned areas. "
                         "Preserve all exclusions. Never add characters, change the action or repeat a person to fill space.")
        else:
            parts.append('Use ONLY supplied details for the six notes. Write an empty string "" for each '
                         'unspecified area or style. Never invent scenery to fill fields. A general background '
                         'alone does not imply a top or bottom assignment.')
        if output_mode == "Beides":
            parts.append("The finished prompt and the six notes must describe exactly the same composition.")
    if notes:
        if target_profile == "krea2":
            parts.append(
                "Use only facts present in the observations or written scene. Keep every relevant subject. "
                "Never infer extra spatial relationships, textures or lighting. If the user asks for only "
                "specific attributes, stop after those, even when much shorter than the detail guidance."
            )
        parts.extend((
            "Use each reference only for its assigned role. Positions are from the viewer's perspective. "
            "Keep each person's features with that person. A palette, style or pose adds no new subject. "
            "A color assigned to a named shape belongs to that shape.",
            "Ordered reference observations:\n" + json.dumps(notes, ensure_ascii=False),
        ))
        if any(n["role"] == "Farbpalette" for n in notes):
            parts.append("Replace palette references with actual colors. Name each color together with its subject and position.")
        if any(n["role"] in ("person", "Gesicht") for n in notes):
            parts.append(
                "Start from each written character. Retain the requested species, age, gender, distinctive "
                "features and hair even if a portrait differs. Use only compatible stable traits from that "
                "portrait. A source portrait's smile, frown or gender must never replace a destination choice."
            )
        if any(n["role"] == "Hintergrund" for n in notes):
            parts.append(
                "Include the background's time_of_day and landmark verbatim in the setting, even in a short "
                "description. Preserve any glow, color and near-ground features. Keep lighting consistent with "
                "that time unless the written scene or a lighting reference overrides it."
            )
        if any(n["role"] == "Gesichtsausdruck" and n["details"] for n in notes):
            parts.append(
                "Gesichtsausdruck controls only the intended figure's expression. Use it instead of any incidental "
                "expression in portraits or poses, unless the written scene explicitly requests a different one. "
                "Include the exact intensity and expression together in that figure's own description, followed "
                "by one or two visible cues. Do not weaken the emotion, substitute another one or invent tears. "
                "Keep identity, hair, gaze and pose from their own sources. Never add a person or apply one "
                "expression to everyone. Without a fixed position, follow the scene or use the main subject."
            )
            if any(n["role"] == "Gesichtsausdruck" and any(k in n["details"] for k in expression.EFFECTS)
                   for n in notes):
                parts.append(
                    "Keep each supplied anime_eyes, anime_mouth and anime_symbol phrase verbatim on that face, "
                    "even in a different medium. These are local visual shapes, not a style for the whole scene. "
                    "They take priority over ordinary eye and mouth descriptions. Keep the written actions. "
                    "Never replace symbols with an emotion, add them to another face or print labels. "
                    "Give each positioned figure its own sentence with its position and facial details together."
                )
    if instruction:
        priority = "Preserve" if target_profile in ("moss_image", "anima", "krea2") else "Lead with"
        parts.append(
            f"The following scene is authoritative, even if written as fragments. {priority} the requested "
            "subjects, what each is doing and how they interact. Preserve the count, who does what to whom, "
            "location, time, colors, exclusions and exact quoted text. Keep later sentences with the same "
            "character. Include held objects with their size, color, grip and position. Preserve stance, "
            "the target of each gesture and the requested framing before incidental reference details. "
            "If an observation conflicts, use the written scene for appearance, expression, clothes and action. "
            "Fixed destination positions always take precedence."
            "\nRequested scene:\n" + instruction
        )
    else:
        parts.append("Compose one coherent scene from the assigned reference features and placements.")
    if any(n.get("placement") for n in styles):
        parts.append("Apply each positioned Style only to its assigned region. Keep its rendering local.")
    if global_styles:
        parts.append(
            "Use this rendering across the whole frame. Discard conflicting style keywords, even those "
            "appended to the scene. Do not mix in other media. Preserve explicit user overrides, exclusions, "
            "subject colors and assigned palettes.\nGlobal style:\n" + json.dumps(global_styles, ensure_ascii=False)
        )
        if output_mode != "Präprompt":
            if target_profile in TAG_PROFILES:
                parts.append("Include the medium and distinctive rendering traits among the first visual tags.")
            elif target_profile == "anima":
                parts.append("Include the medium in the tag line and show how the rendering shapes the subject in prose.")
            else:
                parts.append("Keep the requested opening order. In the first two sentences include the medium "
                             "and show at least two of its distinctive traits on the new subject and surroundings. "
                             "Even in a short prompt, weave the technique into the scene.")
        if output_mode != "Prompt":
            parts.append("Keep the specific medium and rendering traits together in style_anchor.")
    placements = _placement_instructions(notes)
    if placements:
        parts.append(placements)
    if phrases:
        parts.append("Integrate these exact phrases in the description, without labels or a trailing list. "
                     "Use each in the prompt and/or its assigned note unless overridden by the written scene.\n" +
                     "\n".join(f"Use {phrase} for the {pos or 'whole scene'}." for pos, phrase in phrases))
    if cues:
        parts.append("The following written details have priority over reference observations. "
                     "Integrate them naturally in each active output, without copying instructions or labels.\n" +
                     "\n".join(f"Keep {cue.phrase}" + (f" for the {cue.position} figure." if cue.position else ".")
                               for cue in cues))
    if reserved_faces:
        exceptions = " or provided by the remaining observations" if notes else ""
        guard = ("Translate the supplied scene faithfully. Facial expressions will be added separately. "
                 f"Leave them out unless explicitly written{exceptions}. "
                 "Preserve identities, poses, setting, clothing, accessories and style. Include each specified item "
                 "with its owner in the finished prompt itself and in the matching notes. "
                 "Do not invent props, actions, clothes, rendering styles, artists, scores or camera details.")
        if not separate_styles:
            guard = " ".join([guard, *scene_text.translation_hints(instruction)])
        parts.append(guard)
    return {"role": "user", "content": "\n\n".join(parts)}


class _CombinedResponseTruncated(RuntimeError):
    def __init__(self, message, seed):
        super().__init__(message)
        self.retry_seed = _offset_ollama_seed(seed, maximum=MAX_REFERENCE_SEED)


def _check_gesture_owners(ollama_url, model, message, options, disputed):
    # One targeted check for the entire image, only if the same gesture was assigned twice.
    properties = {}
    questions = []
    for i, (action, owners) in enumerate(disputed.items()):
        key = f"action_{i}"
        questions.append(f"{key}: {json.dumps(action, ensure_ascii=False)}")
        properties[key] = {"type": "string", "enum": [*owners, "unclear"]}
    question = (
        "Which ONE person is clearly performing the action? Look at the shoulder where the arm starts. "
        "Choose the location of that person's head and torso from the viewer's perspective, "
        "not the direction of the action. If multiple people really do it or the owner is uncertain, "
        "answer unclear.\n"
        + "\n".join(questions)
    )
    payload = {"model": model, "messages": [{**message, "content": question}],
               "format": {"type": "object", "properties": properties, "required": list(properties),
                          "additionalProperties": False},
               "options": {**options, "num_predict": 1024}, "think": False, "stream": False, "keep_alive": "5m"}
    url = _normalize_generate_url(ollama_url).removesuffix("/generate") + "/chat"
    answer = _post_chat(url, payload)
    selected = {}
    if answer.get("done_reason") != "length":
        try:
            selected = json.loads(answer["message"]["content"])
        except (KeyError, TypeError, ValueError):
            pass
    verified = {}
    for i, (action, owners) in enumerate(disputed.items()):
        choice = selected.get(f"action_{i}") if isinstance(selected, dict) else None
        verified[action] = [choice] if choice in owners else []
    return verified


def _read_poses(result, positions):
    gestures = result.get("gestures", [])
    if not isinstance(gestures, list):
        raise ValueError("gestures must be a list")
    if result.keys() - {"gestures"} != set(positions):
        raise ValueError("Expected one pose field per position: " + ", ".join(positions))
    poses = {}
    for position in positions:
        value = result[position]
        if not isinstance(value, str):
            raise ValueError(f"{position} must be a short phrase or an empty string")
        poses[position] = "" if value.strip().casefold() in {"none", "n/a", "null", "unknown"} else value.strip()
    assignments = {}
    for entry in gestures:
        if not isinstance(entry, dict) or entry.get("owner") not in positions:
            raise ValueError("Each gesture must have one valid owner")
        owner, gesture = entry["owner"], entry.get("gesture")
        if not isinstance(gesture, str) or not gesture.strip():
            raise ValueError("Each gesture must describe an action")
        action = gesture.strip(" .[]\t\n").casefold()
        if not action or action in {"none", "n/a", "unknown", "null"}:
            continue
        owners = assignments.setdefault(action, [])
        if owner not in owners:
            owners.append(owner)
    return poses, assignments


def _read_response(answer, field, nonempty, pose_positions=()):
    if answer.get("done_reason") == "length":
        raise ValueError("Ollama hat das Tokenlimit der Antwort erreicht")
    result = json.loads(answer["message"]["content"])
    if not isinstance(result, dict):
        raise ValueError("JSON-Objekt erwartet")
    if field == "poses":
        return _read_poses(result, pose_positions)
    if field == "style":
        return style.parse(result)
    if field in ("prompt", "preprompt", "both", "regional"):
        keys = RESPONSE_FIELDS[field]
        if result.keys() != keys.keys():
            raise ValueError("Erwartete Felder: " + ", ".join(keys))
        for key in keys:
            if not isinstance(result[key], str):
                raise ValueError(f"{key} muss Text enthalten")
            value = result[key].strip()
            if value.lower() in {"none", "n/a", "null", "(none)", "not specified", "unspecified"}:
                value = ""
            if not value and (key in ("prompt", "word_salad") or key in nonempty):
                raise ValueError(f"{key} darf nicht leer sein")
            result[key] = value
        return result["prompt"] if field == "prompt" else result
    if field in ("portrait", "expression", "regional_expression", "background"):
        features = {}
        for key, spec in RESPONSE_FIELDS[field].items():
            # Compatible servers may still use the basic face/hair and expression fields.
            if key in expression.EFFECTS:
                # Ignore unknown or malformed optional symbols instead of losing the entire expression.
                value = result.get(key)
                if isinstance(value, str):
                    for effect in expression.EFFECTS[key]:
                        if effect.casefold() == value.strip().casefold():
                            features[key] = effect
                            break
                continue
            optional = key in {"facial_hair", "intensity", "face_marks", "landmark", "time_of_day"} or (
                field == "regional_expression" and key in expression.MOVEMENT_FIELDS)
            value = result.get(key, "") if optional else result[key]
            if not isinstance(value, str):
                raise ValueError(f"invalid {field} field {key}")
            value = value.strip()
            if value.casefold() in EMPTY_OBSERVATIONS:
                continue
            if "enum" in spec:
                value = value.casefold()
                if value not in spec["enum"]:
                    continue
            if value:
                features[key] = value
        if field in ("expression", "regional_expression"):
            return expression.visible_expression(features)
        if field == "background" and not features:
            raise ValueError("Keine Umgebungsmerkmale erkannt")
        return features
    if field in ("attributes", "pose"):
        facts = result["details"]
        if not isinstance(facts, list) or not all(isinstance(f, dict) and isinstance(f.get("attribute"), str)
                                                   for f in facts):
            raise ValueError("invalid reference attributes")
        return [f["attribute"].strip() for f in facts if f["attribute"].strip()]
    text = result[field]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"empty or invalid {field}")
    return UNCERTAIN_READING.sub("", text).strip()


def _finish_anima_prompt(prompt, instruction, constrained):
    """Normalize a separate tag header and leave caption words and lettering intact."""
    first, _, prose = prompt.partition("\n")
    first = first.strip()
    prefix = re.match(r"^(?:masterpiece|best[ _]quality|score_\d|solo|\d+(?:girls?|boys?))\b", first, re.I)
    compact = ((first.islower() and "," in first) or "_" in first or "@" in first)
    tag_syntax = re.sub(r"\bartist\s*[:=]", "artist ", first, flags=re.I)
    # Some models repeat the whole caption as a long tag line. Limit
    # this exception to clear lists, never normal comma-rich sentences.
    dense = first.islower() and first.count(",") >= 5 and not first.endswith(".")
    is_header = re.fullmatch(r"[\w @,+()-]+\.?", tag_syntax) and (
        prefix or dense or (compact and all(len(tag.split()) <= 4 for tag in first.split(",")))
    )
    if not (prose.strip() and is_header):
        first, prose = "", prompt
    source = MOSS_QUOTED_PATTERN.sub(" ", instruction)
    validate_anima_counts(first, prose, "", source)
    tags = _anima_base_prompt_from_provided(
        first, source, "", continue_mode=True, foreground=prose
    ) if first else ""
    if not constrained:
        # The reference node returns both foreground and setting in one field.
        prose = clarify_boot_height(source, prose, limit=260)
        prose = frame_full_body(source, prose, limit=260)
        tags = full_body_tags(source, tags, prose)
    return "\n".join(filter(None, (tags, prose.lstrip())))


def _finish_scene(result, target_profile, instruction, one_sentence, *, constrained=False, fixed_people=0,
                  skipped=None):
    """Validate each active output after trimming, while a synthesis retry is still possible."""
    fields = result if isinstance(result, dict) else {"prompt": result}
    for key, text in fields.items():
        if text:
            fields[key] = scene_text.clean_translation(text, instruction)
    if "prompt" in fields:
        prompt = fields["prompt"]
        heading = PROFILE_STYLE[target_profile].partition(":")[0] + ":"
        if prompt.casefold().startswith(heading.casefold()):
            prompt = prompt[len(heading):].lstrip()
        if target_profile == "anima":
            prompt = _finish_anima_prompt(prompt, instruction, one_sentence or constrained)
        if target_profile == "krea2":
            prompt = krea2.normalize(prompt, _krea2_literals(instruction))
        if one_sentence:
            prompt = _opening_sentence(prompt)
        if not prompt:
            raise ValueError("prompt darf nicht leer sein")
        if target_profile in ("moss_image", "anima"):
            _validate_subject_counts(prompt, instruction)
        if target_profile == "moss_image":
            prompt = deduplicate_caption(prompt, instruction)
            if not (one_sentence or constrained):
                prompt = refine_figure(instruction, prompt)
            _validate_moss_visible_text(prompt, instruction)
        if target_profile == "krea2":
            _validate_krea2_scene(prompt, instruction, fixed_people=fixed_people)
        fields["prompt"] = prompt
    if "word_salad" in fields:
        if target_profile in ("moss_image", "anima"):
            _validate_subject_counts(fields["word_salad"], instruction)
        if target_profile == "moss_image":
            fields["word_salad"] = deduplicate_caption(fields["word_salad"], instruction)
            _validate_moss_visible_text("\n".join(fields[key] for key in REFINER_KEYS), instruction)
        if target_profile == "krea2":
            literals = _krea2_literals(instruction)
            for key in REFINER_KEYS:
                if key != "style_anchor":
                    fields[key] = krea2.normalize(fields[key], literals)
            _validate_krea2_scene("\n".join(fields[key] for key in REFINER_KEYS), instruction,
                                  fixed_people=fixed_people)
        if target_profile == "anima":
            validate_anima_counts(fields["style_anchor"], fields["word_salad"], "", instruction)
    if target_profile == "anima" and not (one_sentence or constrained):
        if "prompt" in fields and "\n" not in fields["prompt"] and fields["prompt"].islower() and (
            fields["prompt"].count(",") >= 5 and not fields["prompt"].endswith((".", "!", "?"))
        ):
            raise ValueError("Anima requires a short tag line followed by English sentences")
        for label, keys in (("Prompt", ("prompt",)), ("Präprompt", REFINER_KEYS)):
            if keys[0] not in fields:
                continue
            missing = missing_details(instruction, "\n".join(fields[key] for key in keys))
            if not missing:
                continue
            if skipped is None:
                raise ValueError("Anima caption omitted requested details: " + ", ".join(missing))
            skipped.append(f"{label} übersprungen – fehlende Details ({', '.join(missing)})")
            for key in keys:
                del fields[key]
    return fields if isinstance(result, dict) else fields.get("prompt")


def _trim_at_limit(text, limit):
    """Keep complete sentences when the schema cuts off a final word or sentence."""
    if not limit or len(text) < limit or text.rstrip('"”’').endswith((".", "!", "?")):
        return text
    rest = text
    while rest:
        sentence = _opening_sentence(rest)
        if sentence == rest:
            break
        rest = rest[len(sentence):].lstrip()
    return text[:-len(rest)].rstrip() or text


def _finish_compact_moss_notes(values, max_chars):
    # A JSON grammar can close a string exactly at maxLength in the middle of a sentence.
    summary = values["word_salad"]
    first = _opening_sentence(summary)
    if not first.endswith((".", "!", "?")):
        return
    if len(summary) >= 480 and not summary.endswith((".", "!", "?")):
        values["word_salad"] = first
    prompt = values.get("prompt", "")
    if max_chars and len(first) <= max_chars <= len(prompt) and not prompt.endswith((".", "!", "?")):
        values["prompt"] = first
        # Preserve both complete regional descriptions when the overview has a short opening.
        opening, separator, _ = first.partition(";")
        for a, b in (("left", "right"), ("top", "bottom")):
            if separator and values[a] and values[b] and len(values[a]) < 240 and len(values[b]) < 240:
                regions = []
                for key in (a, b):
                    where = "On the" if key in ("left", "right") else "At the"
                    detail = values[key].rstrip(".")
                    regions.append(f"{where} {key}, {detail[:1].lower()}{detail[1:]}.")
                joined = " ".join([opening + ".", *regions])
                if len(joined) <= max_chars:
                    values["prompt"] = joined
                    break


def _qwen_response(url, payload, timeout_seconds):
    # As in the Prompt Refiner, this Qwen build can exhaust the JSON budget even with think=False.
    raw = {k: v for k, v in payload.items() if k not in ("think", "messages")}
    message = payload["messages"][-1]
    images = message.get("images", [])
    prefix = "".join(f"[img-{i}]" for i in range(len(images)))
    system = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in payload["messages"][:-1])
    raw["prompt"] = f"{system}<|im_start|>user\n{prefix}{message['content']}<|im_end|>\n<|im_start|>assistant\n"
    raw["raw"] = True
    if images:
        raw["images"] = images
    result = _post_chat(url.removesuffix("/chat") + "/generate", raw, timeout_seconds)
    return {**result, "message": {"content": result.get("response", "")}}


def _pose_properties(*, compact=False):
    # Keep the attribute format, but bound both the list and each string for a single figure.
    item = RESPONSE_FIELDS["attributes"]["details"]["items"]
    return {
        "source_only": {"type": "string", "enum": [""]} if compact else {"type": "string", "maxLength": 64},
        "details": {
            "type": "array", "maxItems": 2 if compact else 6,
            "items": {**item, "properties": {
                "seen_on": {"type": "string", "maxLength": 24},
                "attribute": {"type": "string", "maxLength": 80 if compact else 120},
            }},
        },
    }


def _compact_pose_request(payload):
    # Replace the original instructions so that a looping response cannot simply resume.
    messages = payload["messages"]
    retry = {**messages[-1], "content": (
        "Describe only the main figure's stance and most important gesture in English. "
        "Use at most two entries. In seen_on name the body part. In attribute describe the body part and "
        "its position in at most ten words. Omit objects, clothes, expression and setting. Leave source_only empty. "
        "No repetitions. If no pose is visible, return an empty list.\nAssigned role: Pose"
    )}
    return {**payload, "messages": [*messages[:-1], retry],
            "format": {**payload["format"], "properties": _pose_properties(compact=True)},
            "options": {**payload["options"], "num_predict": 192}}


def _chat_text(ollama_url, model, message, field, options, *, system=None, max_chars=None, nonempty=(), empty=(),
               postprocess=None, pose_positions=(), compact_notes=False, timeout_seconds=TIMEOUT_SECONDS,
               paired=False, separate_style=False, seed_max=MAX_REFERENCE_SEED):
    if field == "pose":
        properties = _pose_properties()
    elif field == "poses":
        properties = {"gestures": {"type": "array", "items": {
            "type": "object",
            "properties": {"owner": {"type": "string", "enum": list(pose_positions)},
                           "gesture": {"type": "string", "maxLength": 120}},
            "required": ["owner", "gesture"], "additionalProperties": False,
        }}}
        properties.update({position: {"type": "string", "maxLength": 240} for position in pose_positions})
    else:
        properties = dict(RESPONSE_FIELDS[field])
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    if max_chars is not None:
        schema["properties"]["prompt"] = {"type": "string", "maxLength": max_chars}
    for key in nonempty:
        schema["properties"][key] = {"type": "string", "minLength": 1}
    for key in empty:
        schema["properties"][key] = {"type": "string", "enum": [""]}
    if compact_notes:
        for key in REFINER_KEYS:
            if key not in empty:
                properties[key] = {**properties[key], "maxLength": 480 if key == "word_salad" else 240}
    messages = [message] if system is None else [{"role": "system", "content": system}, message]
    payload = {"model": model, "messages": messages, "format": schema, "options": options,
               "think": False, "stream": False, "keep_alive": "5m"}
    url = _normalize_generate_url(ollama_url).removesuffix("/generate") + "/chat"
    raw = (paired or separate_style or field == "style") and model.casefold() == "qwen3-vl:4b"
    post = _qwen_response if raw else _post_chat
    for attempt in range(2):
        # Only the failed request advances. Preserve any revised budget and leave sibling calls alone.
        if attempt and "seed" in options:
            next_seed = _offset_ollama_seed(options["seed"], maximum=seed_max)
            payload = {**payload, "options": {**payload["options"], "seed": next_seed}}
        try:
            answer = post(url, payload, timeout_seconds)
        except RuntimeError as error:
            # Ollama may abort a looping JSON response before returning done_reason.
            # Only this specific generation failure is recoverable.
            if "token repeat limit reached" not in str(error).casefold():
                raise
            if field == "both":
                raise _CombinedResponseTruncated("Kombinierte Ausgabe wiederholt sich",
                                                 payload["options"].get("seed", 0)) from error
            if attempt:
                raise
            if field == "pose":
                payload = _compact_pose_request(payload)
                continue
            retry = {**message, "content": message["content"] +
                     "\nReturn each field once. Use brief, concrete phrases without repeating words or punctuation."}
            payload = {**payload, "messages": [*messages[:-1], retry]}
            continue
        if field == "both" and answer.get("done_reason") == "length":
            raise _CombinedResponseTruncated("Kombinierte Ausgabe abgeschnitten", payload["options"].get("seed", 0))
        try:
            result = _read_response(answer, field, nonempty, pose_positions)
            # Some compatible servers ignore JSON schema constraints.
            if field == "pose":
                limits = payload["format"]["properties"]["details"]
                length = limits["items"]["properties"]["attribute"]["maxLength"]
                if len(result) > limits["maxItems"] or any(len(text) > length for text in result):
                    raise ValueError("Zu viele oder zu lange Posenmerkmale")
                result = [text for text in result if text.rstrip(" .,;").casefold() not in EMPTY_OBSERVATIONS]
            elif field == "details" and result.rstrip(" .,;").casefold() in EMPTY_OBSERVATIONS:
                result = ""
            if field in ("pose", "details") and not result and not attempt:
                # Missing evidence is not a truncation. Retry with the full detail budget.
                continue
            for key in empty:
                result[key] = ""
            return postprocess(result, retry=bool(attempt)) if postprocess else result
        except (KeyError, TypeError, ValueError) as error:
            if attempt:
                if field in ("expression", "regional_expression"):
                    # Preserve the remaining references and report the unreadable expression in _observe_scene.
                    return {}
                raise RuntimeError(f"Ollama {model} – ungültige Antwort für {field} auch nach Korrektur: {error}") from error
            if field == "pose":
                payload = _compact_pose_request(payload)
                continue
            if answer.get("done_reason") == "length":
                available = options["num_ctx"] - (answer.get("prompt_eval_count") or 0)
                budget = min(available, options["num_predict"] * 2)
                if budget > options["num_predict"]:
                    payload = {**payload, "options": {**options, "num_predict": budget}}
                # Shorter schemas help if the model loops even with a different seed.
                if field == "preprompt":
                    compact = {
                        key: spec if key in empty or "maxLength" in spec else
                        {**spec, "maxLength": 768 if key == "word_salad" else 320}
                        for key, spec in schema["properties"].items()
                    }
                    correction = (
                        "\nThe previous notes were too long. Use at most two short sentences for word_salad "
                        "and a single short phrase for each other populated field. Preserve the subject count, "
                        "assigned positions and exact requested text. Do not repeat the scene across fields."
                    )
                elif field == "poses":
                    compact = {**properties, **{key: {"type": "string", "maxLength": 120} for key in pose_positions}}
                    correction = ("\nOnly one short action per position, at most 12 words each. "
                                  "Use an empty string when uncertain. No repetitions.")
                elif field == "details":
                    compact = {"source_only": {"type": "string", "enum": [""]},
                               "details": {"type": "string", "minLength": 1, "maxLength": 240}}
                    correction = (
                        '\nLeave source_only empty (""). In details give only the most important visible '
                        'features for this role in at most 25 words. Stop after one phrase.'
                    )
                else:
                    compact = None
                if compact is not None:
                    retry = {**message, "content": message.get("content", "") + correction}
                    payload = {**payload, "format": {**schema, "properties": compact},
                               "messages": [*messages[:-1], retry]}
                    continue
                if budget > options["num_predict"]:
                    continue
            correction = (f"\nCorrect the previous error ({error}). Return a complete concise JSON object "
                          "with exactly these fields: " + ", ".join(schema["required"]) + ".")
            if nonempty:
                correction += " Give real details in: " + ", ".join(nonempty) + "."
            retry = {**message, "content": message["content"] + correction}
            payload = {**payload, "messages": [*messages[:-1], retry]}


class OnekoOllamaReferencePrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list(dict.fromkeys([DEFAULT_MODEL, *_ollama_model_names()]))
        counts = [2, 1, 0, *range(3, MAX_SOCKETS + 1)]
        return io.Schema(
            node_id="OnekoOllamaReferencePrompt",
            display_name="Ollama Reference Prompt (Oneko)",
            category="Oneko/02 Text/Ollama",
            description="Erstellt einen fertigen Prompt, sechs Texte für den Ollama Prompt Refiner oder beides. "
                        "Deine Szene bestimmt den Inhalt, feste Bildpositionen bestimmen die Platzierung.",
            inputs=[
                io.String.Input("instruction", display_name="Gewünschte Szene", multiline=True, default="",
                                placeholder="Auf einem Bahnsteig im Regen reicht die Person links der Person rechts "
                                            "einen roten Schirm. Beide lächeln.",
                                tooltip="Beschreibe direkt, wer was tut, wo die Szene spielt und was unbedingt zu "
                                        "sehen sein soll. Nur fest gewählte Positionen haben Vorrang vor dem Text."),
                io.Combo.Input("ollama_model", display_name="Ollama-Modell", options=models, default=DEFAULT_MODEL,
                               tooltip=f"Für Bildanalyse und Prompt-Erstellung empfehlen wir {DEFAULT_MODEL} (6 Bit)."),
                io.Combo.Input("target_profile", display_name="Zielmodell", options=list(TARGET_PROFILES),
                               default="z_image"),
                io.DynamicCombo.Input("references", display_name="Bildeingänge",
                                      options=[_reference_option(n) for n in counts]),
                io.Int.Input("seed", default=0, min=0, max=MAX_REFERENCE_SEED,
                             control_after_generate=io.ControlAfterGenerate.fixed),
                io.String.Input("ollama_url", default=DEFAULT_OLLAMA_URL, advanced=True,
                                tooltip="Basisadresse des lokalen Ollama-Servers."),
                io.Combo.Input("context_length", options=list(OLLAMA_CONTEXT_LENGTH_CHOICES),
                               default="8192", advanced=True),
                io.Float.Input("temperature", default=DEFAULT_TEMPERATURE, min=0.0, max=2.0, step=0.01,
                               optional=True, tooltip="Niedrigere Werte machen die Wortwahl vorhersehbarer."),
                io.Float.Input("top_p", default=DEFAULT_TOP_P, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Begrenzt die Wortauswahl nach kumulierter Wahrscheinlichkeit."),
                io.Int.Input("top_k", default=DEFAULT_TOP_K, min=0, max=262144, optional=True,
                             tooltip="Anzahl der wahrscheinlichsten Token zur Auswahl. 0 hebt diese Grenze auf."),
                io.Combo.Input("detail_level", display_name="Detailgrad", options=list(DETAIL_GUIDANCE),
                               default=DEFAULT_DETAIL, optional=True,
                               tooltip="Steuert die Ausführlichkeit der Beschreibung oder Tagliste. "
                                       "Eine Längenangabe in deiner Anweisung hat Vorrang."),
                io.Combo.Input("output_mode", display_name="Ausgabe", options=list(OUTPUT_MODES),
                               default=OUTPUT_MODES[0], optional=True,
                               tooltip="Prompt liefert fertigen Text, Präprompt die sechs Refiner-Eingaben. "
                                       "Beides aktiviert alle sieben Ausgänge. Inaktive Zweige werden übersprungen."),
                io.Combo.Input("fill_mode", display_name="Präprompt-Füllung", options=list(FILL_MODES),
                               default=FILL_MODES[0], optional=True,
                               tooltip="Nur Vorgaben lässt unbelegte Bereiche leer. Alle Felder ergänzen fügt "
                                       "passende Umgebung und Gestaltung hinzu. Gilt für Präprompt und Beides."),
                *style.inputs(),
                io.Boolean.Input("protect_expression", display_name="Mimik absichern", optional=True, default=True,
                                 tooltip="Für Gesichtsausdruck. Prüft beide Augen, Brauen, Lippen, Zähne und "
                                         "Mundwinkel einzeln. Bei einer Vorlage pro Position ergänzt die Node "
                                         "die Mimik nach der Szene. Anima, Krea 2 und MOSS prüfen dabei auch "
                                         "Kleidung und Accessoires aus dem Szenentext."),
            ],
            outputs=[io.String.Output(key, display_name=key) for key in OUTPUT_KEYS],
        )

    @classmethod
    def validate_inputs(cls, ollama_model):
        # A workflow can select an installed model from its own Ollama URL.
        return True if isinstance(ollama_model, str) and ollama_model.strip() else "Select an Ollama model."

    @classmethod
    def execute(cls, instruction, ollama_model, target_profile, references, seed=0,
                ollama_url=DEFAULT_OLLAMA_URL, context_length="8192", temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P, top_k=DEFAULT_TOP_K, detail_level=DEFAULT_DETAIL,
                output_mode=OUTPUT_MODES[0], fill_mode=FILL_MODES[0], style_medium=True, style_technique=True,
                style_ornaments=False, style_shape_language=False, protect_expression=True, *,
                _regional_axes=None, _regional_expressions=None):
        frames = list(_reference_frames(references))
        instruction = instruction.strip()
        if not instruction and not frames:
            raise ValueError("Enter an instruction or connect a reference image.")
        if target_profile not in TARGET_PROFILES:
            raise ValueError(f"Unknown target profile: {target_profile}")
        if detail_level not in DETAIL_GUIDANCE:
            raise ValueError(f"Unknown detail level: {detail_level}")
        if output_mode not in OUTPUT_MODES or fill_mode not in FILL_MODES:
            raise ValueError(f"Ungültige Ausgabe oder Präprompt-Füllung: {output_mode}, {fill_mode}")
        if frames:
            capabilities = _ollama_model_capabilities(ollama_url, ollama_model)
            if capabilities and "vision" not in capabilities:
                raise ValueError(f"{ollama_model} does not accept images. Select a vision model.")
        options = {"seed": seed, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                   "num_ctx": int(context_length)}
        prompt_format = "tags" if target_profile in TAG_PROFILES else "prose"
        brief = MOSS_QUOTED_PATTERN.sub(" ", instruction) if target_profile in ("moss_image", "anima", "krea2") else instruction
        requested_length = bool(LENGTH_REQUEST.search(brief))
        sentence_request = ONE_SENTENCE.search(brief)
        one_sentence = bool(sentence_request and not re.search(
            r"(?:mehr als|mindestens|nicht nur|more than|at least|not just)\s*$",
            brief[:sentence_request.start()], re.IGNORECASE))
        guidance = DETAIL_GUIDANCE[detail_level][prompt_format]
        if target_profile == "krea2":
            guidance = krea2.DETAILS[detail_level] + " No padding. Shorter is fine."
        max_chars = None
        if requested_length:
            guidance = "Follow the length and format specified in the requested scene exactly."
            if one_sentence:
                guidance += " Put all required subjects, positions and visual facts in the opening sentence."
        elif detail_level == "Kompakt" and output_mode != "Präprompt" and target_profile != "krea2":
            max_chars = 360 if prompt_format == "prose" else 280
            if target_profile == "moss_image":
                max_chars += sum(len(text) + 2 for text in _moss_visible_literals(instruction))

        fixed_people = len({pos for _, role, _, pos in frames if role == "Person" and pos})
        skipped = []
        selection = style.Selection(style_medium, style_technique, style_ornaments, style_shape_language)
        cues = tuple(dict.fromkeys(scene_text.written_cues(instruction)))

        def compose(mode, notes, refiner_inputs=None, *, request_seed=seed):
            field = {"Prompt": "prompt", "Präprompt": "preprompt", "Beides": "both"}[mode]
            system = (
                "Return a single JSON object in English with these string fields: " + ", ".join(RESPONSE_FIELDS[field]) + ". "
                "The user's scene defines the content. Reference observations are supporting visual evidence. "
                "Describe the resulting scene directly, with concrete visual details and no instructions, "
                "headings, model names, image numbers or commentary. Only include lettering and dialogue when "
                "explicitly requested, verbatim. Never quote scene instructions as visible text. "
                "Honor explicit length and format requests."
            )
            if mode != "Präprompt":
                system += " Write one finished positive generation prompt in the prompt field."
            if mode != "Prompt":
                system += " Write the other fields as inputs to a prompt refiner, all describing one continuous scene."
            if mode != "Präprompt" and max_chars:
                system += " Keep the action, subjects and positions in the compact output."
            phrases = list(_reference_phrases(instruction, notes)) if not (requested_length or max_chars) else []
            request = _scene_message(instruction, notes, target_profile, guidance, mode, fill_mode, detail_level,
                                     phrases=phrases, cues=cues, separate_styles=styles, reserved_faces=locked_faces)
            if refiner_inputs:
                request["content"] += ("\n\nMatch the composition of these scene notes in the finished prompt:\n"
                                       + json.dumps(refiner_inputs, ensure_ascii=False))
            nonempty = empty = ()
            if mode != "Prompt":
                nonempty, empty = _note_requirements(instruction, notes, fill_mode)
                if None in styles:
                    nonempty = tuple(k for k in nonempty if k != "style_anchor")
                    empty = (*empty, "style_anchor")
            compact_notes = (mode != "Prompt" and detail_level == "Kompakt" and not requested_length
                             and not MOSS_QUOTED_PATTERN.search(instruction))
            draft = None
            missing = []
            score = None

            def written_gaps(result):
                if not locked_faces or not result:
                    return [] if requested_length or max_chars else _missing_phrases(result, cues)
                gaps = _missing_phrases(result, (*cues, *accessories), compact_positions=True)
                prompt = result if isinstance(result, str) else result.get("prompt")
                if prompt:
                    gaps.extend(f'prompt "{word}"' for word in missing_details(instruction, prompt))
                return gaps

            def finish(value, *, retry):
                nonlocal draft, missing, score
                if styles:
                    if isinstance(value, str):
                        value = _trim_at_limit(value, max_chars)
                    else:
                        if "prompt" in value:
                            value["prompt"] = _trim_at_limit(value["prompt"], max_chars)
                        if compact_notes:
                            for key in REFINER_KEYS:
                                value[key] = _trim_at_limit(value[key], 480 if key == "word_salad" else 240)
                elif compact_notes and target_profile == "moss_image":
                    _finish_compact_moss_notes(value, max_chars)
                result = _finish_scene(value, target_profile, instruction, one_sentence,
                                       constrained=bool(requested_length or max_chars), fixed_people=fixed_people,
                                       skipped=skipped if retry and draft is None else None)
                if (target_profile == "krea2" and len(notes) == 1 and notes[0]["role"] in ("Motiv", "Szene")
                        and not notes[0].get("placement") and not instruction):
                    if isinstance(result, str) or "prompt" in result:
                        krea2.validate(result if isinstance(result, str) else result["prompt"], notes[0]["details"])
                    if isinstance(result, dict) and "word_salad" in result:
                        krea2.validate("\n".join(result[key] for key in REFINER_KEYS), notes[0]["details"])
                # This check is advisory. Spend at most the existing text retry and retain
                # the validated draft if the correction fails or loses more information.
                if locked_faces and result:
                    fields = result if isinstance(result, dict) else {"prompt": result}
                    scene_text.clean_face_scene(fields, accessories)
                    result = fields["prompt"] if isinstance(result, str) else fields
                requested = written_gaps(result)
                gaps = _missing_phrases(result, phrases)
                # Never trade a written requirement for several more reference details.
                current = (len(requested), len(gaps))
                if draft is not None and current >= score:
                    return draft
                score = current
                missing = requested + gaps
                if missing and not retry:
                    draft = result
                    raise ValueError("Restore the missing visual phrases in their assigned fields without "
                                     "changing the scene: " + ", ".join(missing))
                return result

            try:
                result = _chat_text(ollama_url, ollama_model, request, field,
                                    {**options, "seed": request_seed, "num_predict": 1400 if field == "prompt" else 2600},
                                    system=system, max_chars=max_chars if mode != "Präprompt" else None,
                                    nonempty=nonempty, empty=empty, compact_notes=compact_notes,
                                    postprocess=finish, separate_style=bool(styles))
            except RuntimeError:
                if draft is None:
                    raise
                result = draft
            restore = target_profile not in TAG_PROFILES and not (
                requested_length or max_chars or detail_level == "Kompakt")
            if missing and result and (restore or accessories):
                fields = result if isinstance(result, dict) else {"prompt": result}
                if accessories:
                    scene_text.restore_accessories(fields, instruction, accessories)
                if restore and cues and target_profile in ("anima", "moss_image", "krea2"):
                    scene_text.restore_omissions(fields, instruction, cues)
                if restore:
                    expression.restore_effects(fields, phrases, _contains_phrase)
                result = fields["prompt"] if isinstance(result, str) else fields
                missing = written_gaps(result) + _missing_phrases(result, phrases)
            if missing:
                more = f" (+{len(missing) - 1})" if len(missing) > 1 else ""
                skipped.append("Wortlaut prüfen – " + missing[0] + more)
            if field == "prompt":
                return {} if result is None else {"prompt": result}
            return result

        try:
            # Regional Conditioning owns its switch, overrides, timing and head texts.
            detailed_faces = protect_expression and _regional_axes is None
            notes = _observe_scene(frames, instruction, ollama_url, ollama_model, options,
                                   krea_scene=target_profile == "krea2", skipped=skipped,
                                   expressions=_regional_expressions, detailed_faces=detailed_faces)
            notes = list(scene_text.prioritize_text(instruction, notes))
            reserved = {}
            if _regional_expressions is not None:
                notes = _regional_expressions.take(notes, instruction)
            elif detailed_faces:
                notes, reserved = expression.split_caption(
                    notes, instruction, separate=not requested_length and target_profile not in TAG_PROFILES
                    and target_profile != "wan2_2_video")
            separate = _regional_axes is not None or (
                target_profile in ("anima", "krea2", "moss_image") and not requested_length)
            notes, styles = style.split(notes, selection, separate=separate)
            locked_faces = reserved if instruction and target_profile in ("anima", "krea2", "moss_image") else {}
            accessories = tuple(scene_text.accessory_cues(instruction)) if locked_faces else ()
            try:
                if styles and not instruction and not notes:
                    # Permit extracting just the style without inventing a scene.
                    keys = {"Beides": OUTPUT_KEYS, "Prompt": ("prompt",), "Präprompt": REFINER_KEYS}
                    values = dict.fromkeys(keys[output_mode], "")
                else:
                    values = compose(output_mode, notes) if instruction or notes else {}
            except _CombinedResponseTruncated as error:
                # These are two parts of one replacement, using the same observations.
                values = compose("Präprompt", notes, request_seed=error.retry_seed)
                values.update(compose("Prompt", notes, values, request_seed=error.retry_seed))
            expression.apply_caption(values, reserved)
            if styles or locked_faces:
                values = {key: scene_text.clean_outfit(text) for key, text in values.items()}
            if styles:
                style.apply(values, styles, target_profile, axes=_regional_axes, warnings=skipped,
                            scene_first=bool(_regional_expressions and _regional_expressions.cues))
            if target_profile in TAG_PROFILES and "word_salad" in values:
                # The tag profiles ignore spatial sockets. Preserve their contents in the global text too.
                spatial = _spatial_fallback_text("z_image", existing_text=values["word_salad"],
                                                  **{key: values[key] for key in SPATIAL_INPUT_KEYS})
                if spatial:
                    values["word_salad"] = values["word_salad"].rstrip(". ") + ". " + spatial
        except Exception:
            try:
                _unload_ollama_model(ollama_url, ollama_model)
            except Exception as unload_error:
                logging.warning("Ollama Reference Prompt: %s", unload_error)
            raise
        _unload_ollama_model(ollama_url, ollama_model)
        for warning in skipped:
            logging.warning("Ollama Reference Prompt: %s", warning)
        return io.NodeOutput(*(values[key] if key in values else ExecutionBlocker(None) for key in OUTPUT_KEYS),
                             ui={"reference_warnings": skipped})


NODE_CLASS_MAPPINGS = {"OnekoOllamaReferencePrompt": OnekoOllamaReferencePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoOllamaReferencePrompt": "Ollama Reference Prompt (Oneko)"}
