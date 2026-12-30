"""Bind visible facial movement to a region without passing source identity to the caption writer."""

import re

from . import reference_scene


_WRITTEN = re.compile(
    r"\b(?:zwinker\w*|schmunzel\w*|schmoll\w*|zorn\w*|ernst\w*|grimass\w*|entsetzt\w*|überrasch\w*|"
    r"wink(?:s|ed|ing)?|smirk\w*|frown\w*|scowl\w*|pout\w*|surpris\w*|serious|expressionless|"
    r"(?:offen\w*|geschlossen\w*|zugekniffen\w*) (?:augen?|mund)|(?:open|closed|shut) (?:eyes?|mouth)|"
    r"(?:augen?|mund) (?:bleib\w* |sind |ist )?(?:offen|geschlossen|zu)|(?:eyes?|mouth) (?:are |is )?(?:open|closed|shut)|"
    r"(?:sichtbare\w* zähne|zähne zeig\w*|visible teeth|showing teeth))\b"
)
_MOOD = re.compile(
    r"\b(?:fear|terror|horror|shock|surprise|amazement|anger|rage|sadness|sorrow|worry|concern|joy|"
    r"happiness|delight|disgust|confusion|embarrassment|contempt|determination|suspicion|boredom|"
    r"disbelief|distress|excitement|relief|curiosity|pain|awe|frustration|amusement|anticipation|"
    r"contentment|longing|shyness|shame|panic|dread|doubt|exhaustion|envy|despair|dizziness|annoyance)\b"
)
_SMILE = re.compile(r"\b(?:grin\w*|smil(?:e|es|ing)|laugh\w*|smirk\w*)\b")
_LOCATION = {"left": "On the left", "right": "On the right", "top": "At the top", "bottom": "At the bottom"}
_WINK = "a wink with one eye firmly closed, the other naturally open with the iris visible"


def _eyes(detail, mood):
    if detail.get("anime_eyes"):
        return detail["anime_eyes"]
    a, b = detail.get("eye_left"), detail.get("eye_right")
    eyes = detail.get("eyes_and_brows", "").casefold()
    # Some vision models repeatedly fill the two enums with "open" even when
    # their description explicitly identifies a squint or closed lids.
    if a == b == "open" or not (a or b):
        if re.search(r"\b(?:eyes (?:are )?(?:squeezed |tightly )?(?:closed|shut)|(?:closed|shut) eyes)\b", eyes):
            return "both eyes closed"
        if re.search(r"\b(?:narrowed|squinting)\b", eyes):
            return "both eyes narrowed"
        if re.search(r"\bwide open\b", eyes):
            return "both eyes wide open"
    if a and a == b:
        return f"both eyes {a}"
    if "closed" in (a, b):
        other = b if a == "closed" else a
        if other == "wide open":
            return "a wink with one eye firmly closed, the other wide open with the iris and pupil clearly visible"
        if other == "open":
            return _WINK
        if other:
            return f"one eye closed and the other {other}"
    if a and b:
        return f"one eye {a} and the other {b}"
    # Older vision servers can return just the original descriptive fields.
    both = re.search(r"\bboth eyes (?:are )?(shut|closed|wide open|open|narrowed)\b", eyes)
    if both:
        return "both eyes " + both[1]
    if re.search(r"\bwink(?:s|ing)?\b", mood + " " + eyes) or (
            re.search(r"\bone eye (?:closed|shut)\b", eyes) and "open" in eyes):
        return _WINK
    return ""


def _mouth(detail, mood):
    if detail.get("anime_mouth"):
        return detail["anime_mouth"]
    lips, corners, teeth = (detail.get(key) for key in ("lips", "corners", "teeth"))
    mouth = detail.get("mouth_and_cheeks", "").casefold()
    if re.search(r"\b(?:tongue (?:sticking |poking )?out|(?:sticking|poking) out (?:the )?tongue)\b", mouth):
        return "tongue sticking out"
    if not lips and re.search(r"\b(?:closed (?:mouth|lips)|lips closed)\b", mouth):
        lips = "closed"
    seen = re.search(r"\b(?:showing teeth|teeth visible|visible teeth|toothy|bared teeth)\b", mouth)
    if not teeth and seen:
        teeth = "visible"
    if teeth == "clenched":
        return "clenched teeth"
    # Showing teeth during a scream or grimace does not imply a smile.
    explicit = _SMILE.search(mood + " " + mouth)
    compatible = not mood or re.search(r"\b(?:joy|happy|happiness|amusement|wink|playful|delight|shy)\b", mood)
    smirk = "smirk" in mood or (compatible and corners == "one raised")
    smile = explicit or smirk or (compatible and corners == "both raised")
    if teeth == "visible" and lips != "closed" and (seen or _SMILE.search(mouth) or "wink" in mood):
        return "a toothy smile" if smile else "parted lips showing teeth"
    if corners == "downturned":
        return "downturned mouth corners" + (" with parted lips" if lips in ("parted", "open") else "")
    if smile and lips not in ("pursed", "pressed together"):
        form = "smirk" if smirk else "smile"
        if lips == "closed":
            form = "closed-lip " + form
        elif lips in ("open", "wide open"):
            form = "open-mouthed " + form
        if smirk:
            form += " with one mouth corner raised"
        return "a " + form
    return {"closed": "closed lips", "parted": "parted lips", "open": "an open mouth",
            "wide open": "a wide open mouth", "pursed": "pursed lips",
            "pressed together": "lips pressed together"}.get(lips, "")


def _description(detail):
    mood = detail.get("expression", "").casefold()
    eyes, mouth = _eyes(detail, mood), _mouth(detail, mood)
    brow = detail.get("brows")
    brows = {"one raised": "one eyebrow raised", "inner ends raised": "inner brows lifted",
             "lowered": "sharply lowered brows"}.get(brow, f"{brow} brows" if brow else "")
    intensity = detail.get("intensity", "")
    emotion = _MOOD.search(mood)
    lead = " ".join(filter(None, (intensity, emotion[0]))) if emotion else ""
    if not lead:
        tone = re.search(r"\b(?:confident|playful|mischievous|sly|cheeky|warm|gentle|nervous|forced|shy)\b", mood)
        adjective = " ".join(filter(None, (intensity, tone[0] if tone else "")))
        if adjective:
            article = "an " if adjective.startswith("intense") else "a "
            if eyes.startswith("a wink"):
                eyes = article + adjective + " " + eyes[2:]
            elif mouth.startswith("a "):
                mouth = article + adjective + " " + mouth[2:]
    marks = detail.get("anime_symbol") or detail.get("face_marks")
    cheeks = detail.get("mouth_and_cheeks", "").casefold()
    blush = "flushed cheeks" if re.search(r"\b(?:flushed cheeks|cheeks flushed|blushing|rosy cheeks)\b", cheeks) else ""
    if "wink" in eyes:
        cues = [eyes, mouth, brows]
    else:
        cues = [mouth, eyes, brows]
    return ", ".join(filter(None, (lead, *cues, blush, marks))), eyes, mouth


class RegionalExpressions:
    """One execution only. Resolve ownership before the language model can swap the faces."""

    def __init__(self, sides, enabled, report):
        self.sides = sides
        self.enabled = enabled
        self.report = report
        self.cues = {}

    def take(self, notes, instruction):
        remaining = list(notes)
        clauses = list(reference_scene.placed_clauses(instruction))
        for i, side in enumerate(self.sides):
            matches = [n for n in notes if n["role"] == "Gesichtsausdruck" and n.get("placement") == side]
            if not matches:
                continue
            label = f"Mimik · Region {i + 1}"
            written = any((pos is None or pos == side) and (reference_scene.has_expression(text) or _WRITTEN.search(text))
                          for pos, text in clauses)
            if not self.enabled[i] or written:
                self.report.append(f"{label} · " + ("Szenentext hat Vorrang" if written else "Detailvorgabe oder inaktiv"))
                for note in matches:
                    remaining.remove(note)
                continue
            if len(matches) != 1:
                self.report.append(f"{label} · mehrere Vorlagen, keine zusätzliche Festlegung")
                continue
            note = matches[0]
            detail = note["details"]
            cue, eyes, mouth = _description(detail)
            if not cue:
                self.report.append(f"{label} · keine eindeutigen Merkmale für die Absicherung")
                continue
            self.cues[side] = (cue, eyes, mouth)
            states = f" · Augen L/R {detail.get('eye_left', '?')} / {detail.get('eye_right', '?')}"
            self.report.append(f"{label} · {detail.get('intensity') or '–'}{states} · {cue}")
            remaining.remove(note)
        # Keep a subject for the writer when the only inputs are facial expressions.
        if not instruction.strip() and not any(n["role"] != "Style" for n in remaining):
            return notes
        return remaining

    def apply(self, prompt, details, profile):
        if not self.cues:
            return prompt, details
        details = list(details)
        shared = []
        wink = opened = None
        for i, side in enumerate(self.sides):
            if side not in self.cues:
                continue
            cue, eyes, mouth = self.cues[side]
            sentence = f"{_LOCATION[side]}, {cue}."
            details[i] = (sentence + " " + (details[i] or "")).rstrip()
            where = _LOCATION[side].lower()
            if "wink" in eyes:
                shared.insert(0, sentence)
                wink = f"Only the one {where} winks" + (f" with {mouth}" if mouth else "") + "."
            else:
                shared.append(sentence)
                if eyes in ("both eyes open", "both eyes wide open"):
                    opened = f"The one {where} keeps {eyes}" + (f", with {mouth}" if mouth else "") + "."
        # A long opening about a wink can give both faces the same expression in Anima.
        # Keep the action first and shorten only the global text for an unambiguous pair.
        if profile == "anima" and wink and opened:
            self.report.append("Mimik · Anima · Zwinkern nur einer Figur zugeordnet")
            return f"{prompt.rstrip()} {opened} {wink}", details
        header, sep, body = prompt.partition("\n")
        prefix = " ".join(shared) + " "
        if profile == "anima" and sep and not header.endswith((".", "!", "?")):
            return header + sep + prefix + body, details
        return prefix + prompt, details
