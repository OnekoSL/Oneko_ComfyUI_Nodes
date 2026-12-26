"""Krea 2 caption rules shared by the Oneko text and vision nodes."""

import re
from dataclasses import dataclass

from .moss_subject import MOSS_QUOTED_PATTERN


DETAILS = {
    "Automatisch": "Use the shortest complete description that fits the scene. Simple subjects can take one sentence.",
    "Kompakt": "Aim for 40-80 words.",
    "Normal": "Aim for 80-150 words.",
    "Ausführlich": "Aim for 150-230 words.",
    "Sehr ausführlich": "Aim for 230-350 words.",
}
VARIANTS = ("Turbo", "RAW")
_CAPTION = (
    "Write a natural English image description. Begin directly with the main subject, its quantity, position "
    "and action. Describe one composition. Preserve the requested medium, including illustration, photography "
    "or graphic design. Mention shape, color, material, texture, relative size, framing and light where relevant. "
    "Keep spatial relationships and exclusions exact. Never add people, objects or lettering to fill space. "
    "Copy requested visible text verbatim in double quotes, including punctuation, case, underscores and line "
    "breaks, and identify its surface. {style_rule} Avoid tags, headings, model "
    "names, generic quality labels, repetitions and contradictory details."
)
CAPTION = _CAPTION.format(style_rule="Do not print instructions or style cues.")
STYLE_CAPTION = _CAPTION.format(style_rule="Translate style cues into visible features. Omit instructions.")


@dataclass(frozen=True)
class Settings:
    detail: str = "Automatisch"
    variant: str = "Turbo"
    thinking: bool = False

    def schema(self):
        # Ollama follows property order. Generate the subject before the style.
        fields = ("foreground_prompt", "background_prompt", "base_prompt", "negative", "report")
        props = {key: {"type": "string"} for key in fields}
        props["foreground_prompt"]["minLength"] = 1
        # A free-form summary can absorb details missing from the actual image fields.
        props["report"]["enum"] = ["Krea 2"]
        if self.variant == "Turbo":
            props["negative"]["enum"] = [""]
        return {"type": "object", "properties": props, "required": list(fields), "additionalProperties": False}

    def system(self):
        negative = ('Return an empty string for negative.' if self.variant == "Turbo" else
                    'For negative include only explicit exclusions, or an empty string. Never exclude requested content.')
        return (
            "You write Krea 2 image prompts. " + CAPTION + "\n" + DETAILS[self.detail] +
            " This guidance is for the entire positive, never a minimum. No filler. "
            "Return only one JSON object with string fields foreground_prompt, background_prompt, "
            "base_prompt, negative and report. Write complete sentences, not lists or field labels. "
            'Never repeat a fact across fields. Put every inscription and its carrier in foreground_prompt. '
            'Set report to "Krea 2". ' + negative
        )


# Accept single-quoted lettering but keep apostrophes in words.
QUOTES = re.compile(MOSS_QUOTED_PATTERN.pattern + r"|(?<!\w)'[^'\n]+'(?!\w)|‘[^’\n]+’")


def _key(value):
    return re.sub(r"[\s_-]+", "", value).casefold()


def normalize(text, literals=(), seen=None):
    """Protect lettering during cleanup. Restore only unambiguous spelling/spacing variants."""
    seen = set() if seen is None else seen
    quoted = []

    def mask(match):
        original = match[0]
        content = original[1:-1]
        matches = [item for item in literals if _key(item) == _key(content)]
        if content in literals or len(matches) == 1:
            original = '"' + (content if content in literals else matches[0]) + '"'
        quoted.append(original)
        return f"\x00{len(quoted)-1}\x00"

    text = QUOTES.sub(mask, str(text).replace("\x00", ""))
    text = re.sub(r"^\s*(?:\(none\)|none|n/a|null)\s*(?:[,.:;-]\s*|$)", "", text, flags=re.I)
    for literal in literals:
        # Unquoted labels after a lettering cue are common with small models.
        if literal and not any(literal == item[1:-1] for item in quoted):
            cue = r"(\b(?:reads?|reading|says?|saying|text|lettering|inscription|displaying|labelled|labeled)\s*[:=]?\s+)"
            match = re.search(cue + re.escape(literal) + r"(?!\w)", text)
            if match:
                text = text[:match.end(1)] + f"\x00{len(quoted)}\x00" + text[match.end():]
                quoted.append('"' + literal + '"')
    text = re.sub(r"(?im)^\s*(?:base_prompt|foreground_prompt|background_prompt|positive|subject|environment)\s*[:=]\s*", "", text)
    text = re.sub(r"\b(?:score_\d+(?:_up)?|rating_[\w]+|style_cluster_\d+|source_[\w]+|masterpiece|best[ _]quality)\b\s*,?\s*", "", text, flags=re.I)
    text = re.sub(r"^(?:(?:in|within) (?:this|the) (?:image|photo|picture),?|(?:this|the) (?:image|photo|picture|scene) (?:shows?|depicts?|presents?|contains?))\s+", "", text.strip(), flags=re.I)
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        sentence = re.sub(r"\x00(\d+)\x00", lambda m: quoted[int(m[1])], sentence).strip(" ,")
        key = sentence.rstrip(".!?")
        if not QUOTES.search(key):
            key = key.casefold()
        if key and key not in seen:
            parts.append(sentence)
            seen.add(key)
    result = " ".join(parts)
    return result[:1].upper() + result[1:] if result else ""


_NUMBER = {word: n for n, word in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))}
_COUNT = re.compile(
    r"\b(" + "|".join(_NUMBER) + r"|[1-9]\d?)\s+"
    r"(?:(?:vertically|horizontally|stacked|adult|young|small|large|tiny|tall|short|identical|bright|dark|light|red|green|blue|white|black|"
    r"yellow|orange|purple|brown|gray|grey|ceramic|wooden|metal|glass|round|square|stylized|vibrant)\s+){0,5}"
    r"([a-z]{3,})\b", re.I
)


def _counts(text):
    counts = {}
    for match in _COUNT.finditer(MOSS_QUOTED_PATTERN.sub(" ", text.lower())):
        n, noun = match.groups()
        if noun in {"the", "with", "and", "standing", "side", "each", "more", "other", "only", "behind"}:
            continue
        noun = re.sub(r"(?<=x)es$|(?<=ch)es$|(?<!s)s$", "", noun)
        counts.setdefault(noun, set()).add(int(n) if n.isdigit() else _NUMBER[n])
    return counts


def _positions(text):
    """Only use explicit placement, not gaze, handedness or movement."""
    positions = {}
    for clause in re.split(r"[.;,\n]|\b(?:while|whereas|and a|and the)\b", QUOTES.sub("", text.lower())):
        match = re.search(r"\b(?:on|at|to|occupying|stands?|sits?|placed|positioned)\s+(?:the\s+)?"
                          r"(left|right)(?:\s+and\s+(left|right))?\b(?!\s+(?:hand|eye|arm|leg|foot|of))", clause)
        if not match:
            continue
        # A leading placement precedes the subject. Otherwise it follows it.
        subject = clause[:match.start()].strip() or clause[match.end():]
        for token in re.findall(r"\b[a-z]{3,}\b", subject):
            if token not in {"the", "and", "are", "right", "left", "stands", "stand", "side", "sits", "two",
                             "red", "white", "black", "blue", "green", "one", "small", "large", "frame"}:
                positions.setdefault(token, set()).update(side for side in match.groups() if side)
    return positions


def validate(text, source, literals=()):
    quoted = {match[0][1:-1] for match in QUOTES.finditer(text)}
    missing = [value for value in literals if value not in quoted]
    if missing:
        raise ValueError(f"Krea 2 visible text missing or changed. Copy exactly in double quotes: {missing!r}")
    expected, actual = _counts(source), _counts(text)
    for noun in sorted(expected.keys() & actual.keys()):
        if len(expected[noun]) == len(actual[noun]) == 1 and expected[noun] != actual[noun]:
            raise ValueError(f"Krea 2 count changed for {noun}. Keep {next(iter(expected[noun]))}.")
    wanted, found = _positions(source), _positions(text)
    for key in sorted(wanted.keys() & found.keys()):
        if len(wanted[key]) == 1 and not found[key] <= wanted[key]:
            raise ValueError(f"Krea 2 placement changed for {key}. Keep it on the {next(iter(wanted[key]))}.")
    palette = r"\b(?:(?:two|2)[- ]colou?r(?:ed|s)?|zweifarbig\w*)\b"
    if (re.search(palette, QUOTES.sub("", source), re.I)
            and re.search(r"\bmonochrome\b", QUOTES.sub("", text), re.I)
            and not re.search(r"\bmonochrome\b", source, re.I)):
        raise ValueError("Keep the requested two-color palette.")
    if re.search(r"\b(?:the main subject combines|the surrounding scene includes|the visual direction uses|"
                 r"exact pose action expression|random word salad|foreground_prompt|background_prompt|base_prompt)\b",
                 QUOTES.sub("", text), re.I):
        raise ValueError("Krea 2 caption contains a field label or a list of instructions. Write the scene directly.")
