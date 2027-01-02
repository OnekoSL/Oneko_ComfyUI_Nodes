"""Written scene cues for Ollama Reference Prompt, independent of image observations."""

import re
from dataclasses import dataclass

from .anima_tags import wants_full_body
from .krea2_prompt import QUOTES


REGION_HINTS = {
    "left": r"links\w*|linke[nmrs]?|left(?:most)?",
    "right": r"rechts\w*|rechte[nmrs]?|right(?:most)?",
    "top": r"oben\w*|obere[nmrs]?|oberhalb|oberrand|top|upper(?:most)?|above|overhead",
    "bottom": r"unten\w*|untere[nmrs]?|unterhalb|unterrand|bottom|lower(?:most)?|below|beneath",
}
_REGION = re.compile(r"\b(?:" + "|".join(
    f"(?P<{key}>{pattern})" for key, pattern in
    {**REGION_HINTS, "center": r"mittig|mitte|cent(?:er|re)"}.items()
) + r")\b(?!\s+(?:hand|arm|eye|leg|foot|ear|lip|brow|auge|bein|ohr|fuss|of)\b)")
_LITERAL = re.compile(QUOTES.pattern + r"|(?<!\w)@[\w.-]+", re.S)
_NEGATIVE = re.compile(r"\b(?:no|not|never|without|avoid|exclude|kein\w*|nicht|ohne|statt|vermeide)\b[^.,;!?\n]*")
_CONTINUATION = re.compile(
    r"^(?:sie|er|ihr\w*|sein\w*|she|he|her|his|their|they|mit beiden händen|with both hands)\b"
)


def _parts(instruction):
    """Keep distinct subjects apart even when their introductions share one line."""
    plain = _LITERAL.sub(" ", instruction).casefold()
    for sentence in re.split(r"[.!?;\n]+", plain):
        pieces = re.split(r"(\s+(?:while|whereas|während|und|and)\s+|,\s*)", sentence.strip())
        current = pieces[0]
        for join, piece in zip(pieces[1::2], pieces[2::2]):
            if _REGION.search(piece) and _REGION.search(current):
                yield current
                current = piece
            else:
                current += join + piece
        if current:
            yield current


def placed_clauses(instruction):
    """Resolve a repeated subject only when its noun identifies one position."""
    clauses = list(_parts(instruction))
    places = {}
    for text in clauses:
        positions = {m.lastgroup for m in _REGION.finditer(text)}
        if len(positions) == 1:
            for word in re.findall(r"\b[\w-]{3,}\b", text):
                places.setdefault(word, set()).update(positions)
    previous = None
    for text in clauses:
        positions = {m.lastgroup for m in _REGION.finditer(text)}
        if not positions:
            subject = re.match(r"(?:die|der|das|the)\s+([\w-]+)\b", text)
            if subject:
                positions = places.get(subject[1], set())
            elif previous and _CONTINUATION.search(text):
                positions = {previous}
        previous = next(iter(positions)) if len(positions) == 1 else None
        yield previous, text


def target_clause(instruction, placement):
    plain = _LITERAL.sub(" ", instruction).casefold()
    if not placement or not _REGION.search(plain):
        return plain
    return ". ".join(text for pos, text in placed_clauses(instruction) if pos == placement)


_TIME = re.compile(
    r"\b(?:mitternacht\w*|nacht\w*|nächtlich\w*|mittags?|tag(?:s|es\w*)?|morgen\w*|abend\w*|"
    r"sonnen\w*|dämmer\w*|midnight|night\w*|day\w*|morning|evening|twilight|sun\w*|dawn|dusk|noon)\b"
)
_MIDNIGHT = re.compile(r"\b(?:mitternachts?|midnight)\b(?![- ](?:blue|black)\b)")
_NIGHT = re.compile(
    r"\b(?:dusk|dawn|twilight|(?<=at )night|night(?=,| (?:scene|setting|conditions|background)))\b", re.I
)
_EXPRESSION = re.compile(
    r"\b(?:lächel\w*|lach\w*|fröh\w*|freud\w*|wüt\w*|wut|ärger\w*|ängst\w*|angst|"
    r"traur\w*|weint|weinen\w*|grins\w*|smil\w*|laugh\w*|happy|joy\w*|angry|anger|fear\w*|"
    r"panik|panisch\w*|scared|terrified|furious|frightened|sad\w*|cry\w*|neutral\w*)\b"
)
_INTENSE_FEAR = re.compile(r"\b(?:voller angst|grosse[rn]? angst|panik|panisch\w*|terrified|intense fear)\b")
_INTENSE_ANGER = re.compile(r"\b(?:ausser sich vor wut|voller wut|rasend\w* vor wut|furious|intense anger)\b")
_FACE_EXCLUSION = re.compile(
    r"\b(?:tränen\w*|schweiss\w*|schmollbacken|katzenmund|herzaugen|spiralaugen|schocklinien|"
    r"tears?|sweat\w*|puffed cheeks|cat mouth|heart[- ](?:shaped )?eyes|spiral eyes|"
    r"(?:anime|comic|manga)(?:[- ]?(?:symbol\w*|effekt\w*|effects?|zeichen|mimik))?)\b"
)


def has_time(text):
    return bool(_TIME.search(text))


def has_expression(text):
    return bool(_EXPRESSION.search(text))


def _midnight(plain):
    # Do not replace a transition or a contrast between different times of day.
    return _MIDNIGHT.search(_NEGATIVE.sub(" ", plain)) and not re.search(
        r"\b(?:dusk|dawn|evening|sunset|sunrise|noon|morning|mittag|morgen|abend|dämmerung|"
        r"sonnenaufgang|sonnenuntergang|before midnight|after midnight|vor mitternacht|nach mitternacht)\b", plain)


def prioritize_text(instruction, notes):
    """Remove conflicting evidence before it can also enter the placement instructions."""
    plain = target_clause(instruction, None)
    for note in notes:
        detail = note["details"]
        if isinstance(detail, dict):
            if note["role"] == "Hintergrund" and has_time(plain):
                detail = dict(detail)
                detail.pop("time_of_day", None)
                if _midnight(plain):
                    detail["time_of_day"] = "midnight"
                    for field in ("landmark", "details"):
                        if field in detail:
                            detail[field] = clean_translation(detail[field], instruction)
            elif note["role"] == "Gesichtsausdruck":
                subject = target_clause(instruction, note.get("placement"))
                if has_expression(subject):
                    # Incompatible eyes, lips and tears would still imply the old emotion.
                    # Keep the role and destination, including for regional refiner notes.
                    detail = {}
                    emotion = _strong_emotion(_NEGATIVE.sub(" ", subject))
                    if emotion:
                        detail = {"expression": emotion, "intensity": "intense"}
                elif any(k.startswith("anime_") for k in detail):
                    # A forbidden effect must not reappear via the exact-phrase repair.
                    if any(_FACE_EXCLUSION.search(m[0]) for m in _NEGATIVE.finditer(subject)):
                        detail = {k: v for k, v in detail.items() if k in {"expression", "intensity"}}
        yield {**note, "details": detail}


@dataclass(frozen=True)
class Cue:
    position: str | None
    phrase: str
    patterns: tuple[str, ...]
    prop: str = ""

    def present(self, text):
        plain = _NEGATIVE.sub(" ", _LITERAL.sub(" ", text).casefold())
        return all(re.search(rf"\b(?:{pattern})\b", plain) for pattern in self.patterns)


_CROUCH = re.compile(r"\b(?:hockt|hocken|hockend\w*|kauert|kauern|kauernd\w*|in der hocke|crouch\w*|squat\w*)\b")
_EARS = re.compile(r"\b(?:spitze[nmrs]?|pointed|pointy)\s+(?:ohren|ears)\b")
_FULL = re.compile(
    r"\b(?:beide|alle|zwei|both|all|two)\s+(?:figuren|personen|charaktere|figures|people|characters|subjects)"
    r"\s+(?:(?:sind|sollen|are|must be)\s+)?(?:vollständig sichtbar|ganz zu sehen|(?:fully|entirely) visible)\b"
)
_FRAMING = Cue(None, "full-body framing, head to toe with feet in frame",
               (r"full[ -]?(?:body|length|shot)|head[ -]to[ -](?:toes?|foot)|(?:fully|entirely) visible|"
                r"entire (?:body|figure)|feet in frame|below (?:both |the )?(?:feet|boots|shoes)",))
_HELD = re.compile(r"\b(?:hält|halten|umklammert|greift|hold(?:s|ing)?|clutch(?:es|ing)?|grips?|gripping)\b")
_PROPS = {"schlüssel": "key", "buch": "book", "brief": "letter", "schirm": "umbrella",
          "laterne": "lantern", "schwert": "sword", "blume": "flower", "kugel": "orb", "stab": "staff"}


def _strong_emotion(text):
    fear, anger = bool(_INTENSE_FEAR.search(text)), bool(_INTENSE_ANGER.search(text))
    if fear != anger:
        return "fear" if fear else "anger"


def _held_object(pos, text, action):
    # Bind qualifiers only to a single, identified object of the holding verb.
    # Ignore later props and outfit colors outside the object phrase.
    tail = re.split(r",|\b(?:and|und|while|während|wearing|trägt)\b", text[action.end():], maxsplit=1)[0]
    objects = [m for m in re.finditer(r"\w+", tail) if m[0] in _PROPS or m[0] in _PROPS.values()]
    hands = re.search(r"\b(?:beiden? händen|both hands)\b", text)
    if len(objects) != 1 and not hands:
        return
    phrase, noun = "holding", ""
    tests = [r"hold\w*|clutch\w*|grip\w*|grasp\w*|cradl\w*|clasp\w*|press\w*"]
    if len(objects) == 1:
        match, = objects
        noun = _PROPS.get(match[0], match[0])
        before = tail[:match.start()]
        if re.search(r"\b(?:two|several|zwei|mehrere|\d+)\b", before) or re.match(
                r"\s+(?:role|part|position|ingredient|factor|element|to success)\b", tail[match.end():]):
            return
        modifiers = []
        if re.search(r"\b(?:gross\w*|large|big)\b", before):
            modifiers.append("large")
            tests.append(r"large|big|oversized|huge")
        if re.search(r"\b(?:gold|golden\w*)\b", before):
            modifiers.append("golden")
            tests.append(r"gold(?:en)?")
        obj = " ".join([*modifiers, noun])
        phrase += (" an " if obj[0] in "aeiou" else " a ") + obj
        tests.append(noun)
    else:
        phrase += " the requested object"
    if hands:
        phrase += " with both hands"
        tests.append(r"(?:both|two)(?: of)?(?: her| his| their)? hands|two-handed")
    if re.search(r"\b(?:vor|an)\s+(?:der|die|ihrer?|seiner?) brust\b|\b(?:to|against|before) (?:her|his|their) chest\b", text):
        phrase += " at chest level"
        tests.append(r"chest|breast|sternum")
    yield Cue(pos, phrase, tuple(tests), noun if hands else "")


def written_cues(instruction):
    """Short English cues for explicit requests. Never derive new requirements from references."""
    plain = target_clause(instruction, None)
    if _midnight(plain):
        yield Cue(None, "midnight", ("midnight",))
    if wants_full_body(instruction) or _FULL.search(_NEGATIVE.sub(" ", plain)):
        yield _FRAMING
    for pos, part in placed_clauses(instruction):
        text = _NEGATIVE.sub(" ", part)
        if _CROUCH.search(text):
            yield Cue(pos, "crouching low", (r"crouch\w*|squat\w*",))
        if _EARS.search(text):
            yield Cue(pos, "pointed ears", (r"(?:pointed|pointy|tapered)[ -]ears?",))
        emotion = _strong_emotion(text)
        if emotion == "fear":
            yield Cue(pos, "intense fear", (r"(?:intense|strong|great|overwhelming|sheer|deep) fear|"
                                            r"terrified|terrifying|terror|panic\w*|petrified",))
        if emotion == "anger":
            yield Cue(pos, "intense anger", (r"(?:intense|strong|great|overwhelming|sheer) anger|"
                                             r"furious\w*|fury|enraged|rage|livid",))
        if re.search(r"\b(?:zeigefinger|index finger)\b", text) and re.search(r"\b(?:zeigt|point(?:s|ing)?)\b", text):
            yield Cue(pos, "pointing with an index finger", (r"point(?:s|ing)?|(?:index |fore)?finger",))
        if action := _HELD.search(text):
            yield from _held_object(pos, text, action)


_GLASSES = r"(?:eye)?glasses|spectacles"
_HAIR_CLIP = r"hair[ -]?(?:clip|pin)|barrette"
_FRAME_TERMS = {"rund": "round", "oval": "oval", "schwarz": "black", "rot": "red",
                "blau": "blue", "grün": "green", "golden": "golden", "silbern": "silver"}


def accessory_cues(instruction):
    """Keep written accessories with their wearer, even when the prompt is compact."""
    for pos, part in placed_clauses(instruction):
        text = _NEGATIVE.sub(" ", part)
        glasses = re.search(rf"\b(?:brille|{_GLASSES})\b", text)
        if glasses:
            words = []
            for term in reversed(text[:glasses.start()].split()):
                stem = re.sub(r"e[nmrs]?$", "", term)
                word = _FRAME_TERMS.get(stem, term)
                if word not in _FRAME_TERMS.values():
                    break
                words.insert(0, word)
            tests = tuple("round|circular" if w == "round" else w for w in words)
            yield Cue(pos, " ".join([*words, "glasses"]), (_GLASSES, *tests))
        if re.search(rf"\b(?:sternspange|star(?:[ -]shaped)? (?:{_HAIR_CLIP}))\b", text):
            yield Cue(pos, "a star hair clip", (_HAIR_CLIP, "star"))
        elif re.search(rf"\b(?:haarspange|{_HAIR_CLIP})\b", text):
            yield Cue(pos, "a hair clip", (_HAIR_CLIP,))


def clean_face_scene(fields, accessories):
    """Keep the other person's description out of a single-position refiner note."""
    for pos in ("left", "right"):
        text = fields.get(pos, "")
        sections = caption_sections(text)
        if pos in sections and not _LITERAL.search(text):
            fields[pos] = re.sub(r"\s+(?:while|whereas)$", "", sections[pos].strip(), flags=re.I).rstrip(",;")
    if any(c.patterns[0] == _GLASSES for c in accessories):
        def plural(part):
            return re.sub(r"\b(?:a|an) ((?:(?:round|oval|circular|thin|black|[\w-]+-framed) ){0,4})"
                          r"(?:eyeglass|eyeglasses|glasses)\b", r"\1glasses", part, flags=re.I)
        for key in fields:
            if key != "style_anchor":
                fields[key] = _outside_literals(fields[key], plural)


def restore_accessories(fields, instruction, accessories):
    """Only add a clearly worn item when absent. Never duplicate a swapped or conflicting one."""
    for cue in accessories:
        pos = cue.position
        if pos not in REGION_HINTS:
            continue
        subject = target_clause(instruction, pos)
        if not re.search(r"\b(?:trägt|tragend\w*|wears?|wearing)\b", subject) or _HELD.search(subject):
            continue
        noun = cue.patterns[0]
        conflict = "monocle" if noun == _GLASSES else "brooch"
        where = "on the " if pos in ("left", "right") else "at the "
        for key in ("prompt", pos):
            if key not in fields:
                continue
            text = fields[key].rstrip()
            check = text if key == "prompt" else " ".join(fields.get(k, "") for k in REGION_HINTS)
            if re.search(rf"\b(?:{noun}|{conflict})\b", _LITERAL.sub(" ", check), re.I):
                continue
            stop = "" if not text or text.endswith((".", "!", "?")) else "."
            fields[key] = f"{text}{stop} The figure {where}{pos} wears {cue.phrase}.".strip()


_HOCK_VERBS = {"hock": "crouch", "hocks": "crouches", "hockt": "crouches",
               "hocking": "crouching", "hocked": "crouched"}
_BAD_EARS = re.compile(r"\b(?:spit|spitze[nmrs]?|spitz)[ -](?:ears?|ohren)\b", re.I)
_BAD_CROUCH = re.compile(r"\b(?:hocks?|hockt|hocking|hocked)\b", re.I)
_NOTE_TAIL = re.compile(r"(?<=[.!?])\s+scene:\s*[^.!?\n]*?[,;]\s*scene:\s*[^.!?\n]+[.!?]?$", re.I)


def _outside_literals(text, fix):
    start = 0
    parts = []
    for literal in _LITERAL.finditer(text):
        parts.extend((fix(text[start:literal.start()]), literal[0]))
        start = literal.end()
    return "".join(parts) + fix(text[start:])


def translation_hints(instruction):
    vocabulary = {"Strickjacke": "knitted cardigan", "Sternspange": "star hair clip",
                  "Haarspange": "hair clip", "Rundhalsshirt": "crewneck shirt"}
    plain = _LITERAL.sub(" ", instruction).casefold()
    hints = [f"Translate {word} as {term}." for word, term in vocabulary.items() if word.casefold() in plain]
    if re.search(r"\bfast\s+identisch(?:e[nrms]?)?\b", _NEGATIVE.sub(" ", plain)):
        hints.append("Translate fast identisch as nearly identical.")
    return hints


def clean_outfit(text):
    def fix(part):
        part = re.sub(r"\b(s)(?:0lee?|le)ve(d|s)?\b", r"\1leeve\2", part, flags=re.I)
        return re.sub(r"\ba (?=(?:(?:round|black|thin|wire[ -]framed|circular) ){0,4}(?:eye)?glasses\b)",
                      "", part, flags=re.I)
    return _outside_literals(text, fix)


def clean_translation(text, instruction):
    """Repair known false friends only if requested. Leave lettering and artist handles intact."""
    source = target_clause(instruction, None)
    if "scene:" not in source and "scene:" in text.casefold():
        # A copied list of assignments must not count as a visible detail.
        tail = _NOTE_TAIL.search(text)
        if tail and not any(m.end() > tail.start() for m in _LITERAL.finditer(text)):
            text = text[:tail.start()]
    positive = _NEGATIVE.sub(" ", source)
    ears, crouch = _EARS.search(positive), _CROUCH.search(positive)
    midnight = _midnight(source)
    almost = re.search(r"\bfast (?:identisch|gleich|ähnlich)\w*", source)
    if not (ears or crouch or midnight or almost):
        return text

    def fix(part):
        if crouch:
            part = _BAD_CROUCH.sub(lambda m: _HOCK_VERBS[m[0].lower()], part)
            part = re.sub(r"\b(crouch(?:ed|es|ing)?) in the (left|right)\b", r"\1 on the \2", part)
        if ears:
            part = _BAD_EARS.sub("pointed ears", part)
        if midnight:
            part = _NIGHT.sub("midnight", part)
        if almost:
            part = re.sub(r"\bfast (?=identical\b)", "nearly ", part, flags=re.I)
        return part

    return _outside_literals(text, fix)


def caption_sections(prompt):
    """Split only distinct figure descriptions, never a left hand or a pointing direction."""
    plain = _LITERAL.sub(lambda m: " " * len(m[0]), prompt)
    sides = list(re.finditer(
        r"\b(?:(?:on|at|to) the |(?:standing|positioned|crouching) |(?=(?:left|right) figure is\b)|"
        r"(?<=[;.])\s*the (?=(?:left|right) figure\b))"
        r"(left|right)\b(?!\s+(?:hand|arm|eye|leg|of)\b)", plain, re.I))
    # "points a finger at the right figure" is an object, not a second introduction.
    sides = [m for m in sides if not re.search(
        r"\b(?:finger|points?|towards?(?: the (?:woman|man|figure))?)\s+$", plain[:m.start()], re.I)]
    if len(sides) != 2 or sides[0][1].lower() == sides[1][1].lower():
        return {}
    between = plain[sides[0].end():sides[1].start()]
    # A position can follow the description. Prefer a new clause immediately before
    # "on the right" over an earlier "while pointing" belonging to the first person.
    boundaries = list(re.finditer(r"[.!?;](?:\s+|$)|\b(?:while|whereas)\s+(?=(?:a|an|the|one)\b|$)", between, re.I))
    if not boundaries:
        return {}
    split = sides[0].end() + boundaries[-1].end()
    return {sides[0][1].lower(): prompt[:split], sides[1][1].lower(): prompt[split:]}


def _restore_grip(text, cue):
    """Complete an existing grip only when the object and hand usage are unambiguous."""
    plain = _LITERAL.sub(" ", text).casefold()
    if len(re.findall(rf"\b{cue.prop}\b", plain)) != 1 or re.search(r"\bhand\b", plain):
        return text
    pattern = (rf"\b(?:holds?|holding|clutches|clutching|grips?|gripping) (?:an?|the) "
               rf"(?:[\w-]+ ){{0,4}}{cue.prop}\b")
    if not re.search(r"\bhands\b", plain):
        pattern += r"(?: (?:pressed|tightly))? (?:against|to|before|in front of) (?:her|his|their) chest\b"
        addition = " with both hands"
    elif cue.phrase.endswith("at chest level") and not re.search(r"\b(?:chest|breast|sternum)\b", plain):
        pattern += r" (?:in|with) both hands(?=[.,;]|$)"
        addition = " at chest level"
    else:
        return text
    return _outside_literals(text, lambda part: re.sub(pattern, lambda m: m[0] + addition, part, flags=re.I))


def _restore_actor(text, subject, cues):
    """Keep edits within one identified figure. Do not combine incompatible poses."""
    emotion = _strong_emotion(subject)
    plain = _LITERAL.sub(" ", text).casefold()
    crouch = _CROUCH.search(subject) and not re.search(
        r"\b(?:crouch\w*|squat\w*|stand\w*|sitting|sits?|seated|kneel\w*|lying|walk\w*|running)\b", plain)

    def fix(part):
        if emotion:
            terms = "fear|worry|concern|sadness|distress" if emotion == "fear" else "anger|annoyance|irritation"
            part = re.sub(rf"\b(a )?(?:subtle|clear|mild|slight) (?:{terms})\b",
                          lambda m: ("an " if m[1] else "") + "intense " + emotion, part, flags=re.I)
            part = re.sub(rf"\b(showing|displaying|exhibiting|reacting with|recoiling in|scowling in) "
                          rf"(?:{terms})\b", rf"\1 intense {emotion}", part, flags=re.I)
        if crouch:
            part = re.sub(r"\b(on the (?:left|right),? )an? ", r"\1a crouching ", part, count=1, flags=re.I)
        if _EARS.search(subject) and not re.search(r"\bears?\b", plain) and len(re.findall(r"\belf\b", plain)) == 1:
            part = re.sub(r"\b(elf)\b(?!['’])( with\b)?",
                          lambda m: m[1] + " with pointed ears" + (" and" if m[2] else ""),
                          part, count=1, flags=re.I)
        return part

    text = _outside_literals(text, fix)
    for cue in cues:
        if cue.prop and not cue.present(text):
            text = _restore_grip(text, cue)
    return text


def restore_omissions(fields, instruction, cues):
    """After the advisory retry, supply only unambiguous omissions in unrestricted prose."""
    whole = _FULL.search(_NEGATIVE.sub(" ", target_clause(instruction, None)))
    sections = caption_sections(fields.get("prompt", ""))
    for pos in ("left", "right"):
        local = [c for c in cues if c.position == pos]
        if local:
            subject = _NEGATIVE.sub(" ", target_clause(instruction, pos))
            if pos in sections:
                sections[pos] = _restore_actor(sections[pos], subject, local)
            if pos in fields:
                fields[pos] = _restore_actor(fields[pos], subject, local)
    if sections:
        fields["prompt"] = "".join(sections.values())
    for primary in ("prompt", "word_salad"):
        if primary not in fields:
            continue
        combined = fields[primary] if primary == "prompt" else "\n".join(v for k, v in fields.items() if k != "prompt")
        plain = _LITERAL.sub(" ", combined).casefold()
        for cue in cues:
            pos = cue.position
            key = pos if primary == "word_salad" and pos else primary
            if not fields.get(key) or cue.present(combined):
                continue
            if cue == _FRAMING and whole and not re.search(
                    r"\b(?:close[ -]?up|cropped|waist[ -]up|upper body|out of frame)\b", plain):
                sentence = "The full-body view shows the figures from head to toe."
            elif cue.prop and pos in ("left", "right") and not re.search(
                    rf"\b(?:{cue.prop}s?|empty[ -]handed|empty hands|hands (?:are )?empty)\b", plain):
                if primary == "prompt" and not re.search(rf"\b{pos}\b", plain):
                    continue
                sentence = f"The {pos} figure is {cue.phrase}."
            else:
                continue
            stop = "" if fields[key].endswith((".", "!", "?")) else "."
            fields[key] += f"{stop} {sentence}"
