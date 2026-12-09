import json
import logging
import re
import urllib.error
import urllib.request

from comfy_api.latest import io
from PIL import ImageColor

from .ollama_prompt_refiner import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_STYLE_CLUSTER,
    OLLAMA_CONTEXT_LENGTH_CHOICES,
    TARGET_PROFILES,
    _normalize_generate_url,
    _ollama_model_capabilities,
    _ollama_model_names,
    _unload_ollama_model,
)
from .ollama_vision_captioner import _image_tensor_to_pil, _image_to_base64_jpeg


DEFAULT_MODEL = "hf.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive:Q6_K_P"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 64
DEFAULT_DETAIL = "Ausführlich"
MAX_SOCKETS = 16
TIMEOUT_SECONDS = 240
RESPONSE_FIELDS = {
    "details": {
        "source_only": {"type": "string", "description": "Incidental lettering and source elements outside the assigned role."},
        "details": {"type": "string", "description": "Transferable visual evidence. Describe markings by appearance. "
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
}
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
    "anima": "Anima: open with a short illustration-style tag prefix and continue in clear natural English. "
             "Move from the main figure's appearance and action to the environment and atmosphere.",
    "wan2_2_video": "Wan 2.2: write one continuous shot. Establish the opening frame, describe the subject's "
                    "motion and camera behavior over time, and end with the resulting composition.",
    "krea2": "Krea 2: use neutral, subject-first photographic prose with concrete framing, materials and light.",
    "moss_image": "MOSS-Image: write a natural caption with precise counts, spatial relations and exact visible text.",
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


def _reference_option(count):
    fields = []
    for number in range(1, count + 1):
        fields.extend((
            io.Image.Input(f"image_{number}", optional=True),
            io.String.Input(f"role_{number}", optional=True, multiline=True, default="",
                            placeholder="z. B. Motiv links, nur die Farben, Hintergrund …",
                            tooltip="Eine Rolle für das ganze Bild bzw. den Batch, oder eine Zeile pro Batchbild."),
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
        roles = (references.get(f"role_{number}") or "").splitlines()
        if len(roles) > 1 and len(roles) != len(images):
            raise ValueError(f"role_{number}: enter one shared role or one line for each of the {len(images)} images.")
        for index, frame in enumerate(images):
            role = roles[index if len(roles) > 1 else 0].strip() if roles else ""
            label = f"image_{number}" if len(images) == 1 else f"image_{number}[{index + 1}]"
            yield label, role or "General visual reference", frame


def _post_chat(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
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
    for boundary in re.finditer(r"""[.!?]+["”’']?(?=\s+\S)""", prompt):
        first = prompt[:boundary.end()]
        if first.count('"') % 2 or first.count("“") > first.count("”"):
            continue
        if first.endswith(('"', "”", "’", "'")) and prompt[boundary.end():].lstrip()[:1].islower():
            continue
        if re.search(r"\b(?:Mr|Mrs|Ms|Dr|St|e\.g|i\.e|[A-Z])\.$", first):
            continue
        return first
    return prompt


def _chat_text(ollama_url, model, message, field, options, *, system=None, max_chars=None):
    schema = {
        "type": "object",
        "properties": RESPONSE_FIELDS[field],
        "required": list(RESPONSE_FIELDS[field]),
        "additionalProperties": False,
    }
    if max_chars is not None:
        schema["properties"] = {"prompt": {"type": "string", "maxLength": max_chars}}
    messages = [message] if system is None else [{"role": "system", "content": system}, message]
    payload = {"model": model, "messages": messages, "format": schema, "options": options,
               "think": False, "stream": False, "keep_alive": "5m"}
    url = _normalize_generate_url(ollama_url).removesuffix("/generate") + "/chat"
    answer = _post_chat(url, payload)
    if answer.get("done_reason") == "length":
        # Some Gemma GGUFs spend part of the output budget on reasoning even with think=False.
        available = options["num_ctx"] - (answer.get("prompt_eval_count") or 0)
        larger_budget = min(available, options["num_predict"] * 2)
        if larger_budget > options["num_predict"]:
            payload["options"] = {**options, "num_predict": larger_budget}
            answer = _post_chat(url, payload)
        if answer.get("done_reason") == "length":
            raise RuntimeError(f"Ollama {model} truncated the {field} response. Try a larger context or a shorter instruction.")
    try:
        result = json.loads(answer["message"]["content"])
        if field == "attributes":
            facts = result["details"]
            if not isinstance(facts, list) or not all(isinstance(f, dict) and isinstance(f.get("attribute"), str)
                                                       for f in facts):
                raise ValueError("invalid reference attributes")
            return [f["attribute"].strip() for f in facts if f["attribute"].strip()]
        text = result[field]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty or invalid {field}")
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Ollama {model} returned no usable structured answer: {error}") from error
    return (UNCERTAIN_READING.sub("", text) if field == "details" else text).strip()


class OnekoOllamaReferencePrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list(dict.fromkeys([DEFAULT_MODEL, *_ollama_model_names()]))
        counts = [2, 1, 0, *range(3, MAX_SOCKETS + 1)]
        return io.Schema(
            node_id="OnekoOllamaReferencePrompt",
            display_name="Ollama Reference Prompt (Oneko)",
            category="Oneko/02 Text/Ollama",
            description="Erstellt einen englischen Bild- oder Videoprompt aus Text und Bildreferenzen mit eigenen Rollen.",
            inputs=[
                io.String.Input("instruction", display_name="Anweisung", multiline=True, default="",
                                placeholder="Was soll entstehen? Welche Details oder Bewegungen sind wichtig?"),
                io.Combo.Input("ollama_model", display_name="Ollama-Modell", options=models, default=DEFAULT_MODEL,
                               tooltip=f"Für Bildanalyse und Prompt-Erstellung empfehlen wir {DEFAULT_MODEL} (6 Bit)."),
                io.Combo.Input("target_profile", display_name="Zielmodell", options=list(TARGET_PROFILES),
                               default="z_image"),
                io.DynamicCombo.Input("references", display_name="Bildeingänge",
                                      options=[_reference_option(n) for n in counts]),
                io.Int.Input("seed", default=0, min=0, max=0x7fffffffffffffff,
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
            ],
            outputs=[io.String.Output("prompt", display_name="prompt")],
        )

    @classmethod
    def validate_inputs(cls, ollama_model):
        # A workflow can select an installed model from its own Ollama URL.
        return True if isinstance(ollama_model, str) and ollama_model.strip() else "Select an Ollama model."

    @classmethod
    def execute(cls, instruction, ollama_model, target_profile, references, seed=0,
                ollama_url=DEFAULT_OLLAMA_URL, context_length="8192", temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P, top_k=DEFAULT_TOP_K, detail_level=DEFAULT_DETAIL):
        frames = list(_reference_frames(references))
        instruction = instruction.strip()
        if not instruction and not frames:
            raise ValueError("Enter an instruction or connect a reference image.")
        if target_profile not in TARGET_PROFILES:
            raise ValueError(f"Unknown target profile: {target_profile}")
        if detail_level not in DETAIL_GUIDANCE:
            raise ValueError(f"Unknown detail level: {detail_level}")
        if frames:
            capabilities = _ollama_model_capabilities(ollama_url, ollama_model)
            if capabilities and "vision" not in capabilities:
                raise ValueError(f"{ollama_model} does not accept images. Select a vision model.")
        options = {"seed": seed, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                   "num_ctx": int(context_length)}
        prompt_format = "tags" if target_profile in TAG_PROFILES else "prose"
        requested_length = bool(LENGTH_REQUEST.search(instruction))
        sentence_request = ONE_SENTENCE.search(instruction)
        one_sentence = bool(sentence_request and not re.search(
            r"(?:mehr als|mindestens|nicht nur|more than|at least|not just)\s*$",
            instruction[:sentence_request.start()], re.IGNORECASE))
        guidance = DETAIL_GUIDANCE[detail_level][prompt_format]
        system = None
        max_chars = None
        if requested_length:
            guidance = "Follow the explicit length or format in this creative brief exactly: " + instruction
            system = "Edit the generation prompt to fit the user's stated length. Write only the finished prompt."
            if one_sentence:
                guidance += " Put all required subjects, positions and visual facts in the opening sentence."
        elif detail_level == "Kompakt":
            system = ("You are editing a small prompt field. Follow the compact format exactly. Keep the assigned "
                      "shapes and positions, and omit headings and model names. " + guidance)
            max_chars = 360 if prompt_format == "prose" else 280
        notes = []
        try:
            for label, role, frame in frames:
                field = "attributes" if _light_color_only(role) else "details"
                if field == "attributes" and not LIGHT_TERMS.intersection(re.findall(r"[^\W\d_]+", role.casefold())):
                    swatch = _solid_swatch(frame)
                    if swatch is not None:
                        note = {"image": label, "role": role, "details": [swatch]}
                        last_word = re.findall(r"[^\W\d_]+", role.casefold())[-1]
                        if last_word in PLACEMENTS:
                            note["placement"] = PLACEMENTS[last_word]
                        notes.append(note)
                        continue
                image, _, _ = _image_to_base64_jpeg(frame)
                if field == "attributes":
                    observation = (
                        "Read only the assigned light and color properties. In details give one record per "
                        "transferable property. For color, attribute is a standalone color name. For lighting, "
                        "attribute is its observed direction, quality of highlights or fall of shadows. Put the "
                        "source object in seen_on. Keep object and material names out of attribute."
                    )
                else:
                    observation = (
                        "Inspect the image and record concrete evidence for its assigned role in English.\n"
                        "details: identify the specific subject or basic geometric shape when requested. For a "
                        "subject reference capture the visible identifying features, pose, expression, clothing, "
                        "colors, material and construction details that apply. For a role limited to light, color, "
                        "texture or style, describe just those attributes independently of the source objects. "
                        "For light, trace its direction, softness, highlights and shadows when visible. "
                        "For a single color assignment the observed basic color is sufficient. Placement given "
                        "by the role is the intended destination. Describe markings by shape, color and placement. "
                        "Transcribe a marking only if its wording is explicitly requested and clearly readable. "
                        "Leave uncertain names or characters out of your notes.\n"
                        "source_only: incidental lettering and source elements excluded by the role, if any."
                    )
                message = {
                    "role": "user", "images": [image],
                    "content": observation + "\nIntended scene (context for selecting details): " + instruction
                               + "\nAssigned role: " + role,
                }
                # Attribute records take more tokens than a paragraph, especially with thinking GGUFs.
                budget = 1536 if field == "attributes" else 1024
                details = _chat_text(ollama_url, ollama_model, message, field, {**options, "num_predict": budget})
                notes.append({"image": label, "role": role, "details": details})
            placements = [f"{n['role']} → {n['placement']}" for n in notes if "placement" in n]
            if placements:
                guidance += (" In your opening sentence explicitly give each named target its color and English "
                             "position (left, right, top or bottom as assigned): " + ", ".join(placements) + ".")
            request = {
                "role": "user",
                "content": (
                    "Write the finished positive image or video generation prompt in the JSON string field prompt. "
                    "Write in English, preserving literal lettering or dialogue supplied by the user exactly. Describe the "
                    "final scene directly. Follow each reference's assigned role. Carry its concrete observations "
                    "into the scene, keeping features, color and placement attached to the correct subject. "
                    "When a role assigns a color to a named shape, specify the shape with that color and placement. "
                    "Keep established subject colors unless recoloring is requested. Apply other palette notes "
                    "to the illumination, shadows and setting. Describe incidental badges or lettering by their "
                    "visual appearance. Reproduce words from an image only if the user or role explicitly asks "
                    "for its text and the observation identifies it with certainty. "
                    "Where the instruction leaves artistic decisions open, develop compatible framing, lighting "
                    "and rendering choices. Preserve the subject count, requested setting and medium. Omit "
                    "irrelevant source props, invented lettering, generic quality claims and commentary.\nTarget convention: "
                    + PROFILE_STYLE[target_profile]
                    + "\nUser instruction and ordered reference observations:\n"
                    + json.dumps({"instruction": instruction, "references": notes}, ensure_ascii=False)
                    + "\nDetail guidance (an explicit length or format in the user's instruction takes priority): "
                    + guidance
                ),
            }
            prompt = _chat_text(ollama_url, ollama_model, request, "prompt", {**options, "num_predict": 1400},
                                system=system, max_chars=max_chars)
            heading = PROFILE_STYLE[target_profile].partition(":")[0] + ":"
            if prompt.casefold().startswith(heading.casefold()):
                prompt = prompt[len(heading):].lstrip()
            if one_sentence:
                # The model can append an explanation even when its opening sentence answers the brief.
                # Keep quoted lettering, decimal points and common abbreviations within the sentence.
                prompt = _opening_sentence(prompt)
        except Exception:
            try:
                _unload_ollama_model(ollama_url, ollama_model)
            except Exception as unload_error:
                logging.warning("Ollama Reference Prompt: %s", unload_error)
            raise
        _unload_ollama_model(ollama_url, ollama_model)
        return io.NodeOutput(prompt)


NODE_CLASS_MAPPINGS = {"OnekoOllamaReferencePrompt": OnekoOllamaReferencePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoOllamaReferencePrompt": "Ollama Reference Prompt (Oneko)"}
