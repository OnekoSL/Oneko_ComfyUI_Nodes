"""Keep positioned wardrobe observations through the regional text rewrite."""

import re

from . import ollama_regional_sculpt as sculpt
from . import ollama_regional_xl as xl
from . import reference_scene


_MAIN = re.compile(
    r"t[- ]?shirts?|shirts?|blouses?|tops?|sweaters?|sweatshirts?|hoodies?|cardigans?|coats?|parkas?|jackets?|"
    r"blazers?|vests?|tunics?|dress(?:es)?|gowns?|robes?|suits?|uniforms?|armou?r|breastplates?|corsets?", re.I)
_HEAD = re.compile(
    r"eyeglasses|glasses|sunglasses|spectacles|goggles|hair[- ]?.*|barrettes?|beanies?|hats?|caps?|"
    r"head.*|bonnets?|crowns?|tiaras?|helmets?|earrings?|veils?|(?:sonnen)?brillen?|helme?|hauben?|"
    r"haar\w*|sternspangen?|ohrringe?|kopfschmuck|mützen?", re.I)
_HELD = re.compile(r"\b(?:held|holding|carrie[sd]|hand|hands|under (?:the |her |his )?arm|at (?:the )?waist)\b", re.I)
_UNSUITABLE = re.compile(
    r'["<>:{}\[\]()\\]|(?:\b(?:no|not|without|none|instead|ignore|prompt|image\s*\d+|background|'
    r'left|right|viewer|scene|unknown|unclear|unseen|excluded|unrelated)\b)', re.I)
_COLOR = re.compile(rf"\b(?:{sculpt._COLOR})\b", re.I)
_GENERIC = {"clothes", "clothing", "outfit", "outfits"}


def _items(text):
    """Use the same noun boundaries as regional Sculpt, including multiword accessories."""
    for pattern in (sculpt._CLOTHES, sculpt._EXTRAS):
        for item in pattern.finditer(text):
            if item["piece"].casefold() not in _GENERIC:
                yield item


def _is_head(item, text):
    return bool(_HEAD.fullmatch(item["piece"]) and not _HELD.search(text))


def _phrases(text):
    # Keep modifiers such as "with gold trim" attached. Split coordinated pieces
    # only if both sides name an item ("black and white" is a single modifier).
    for part in re.split(r"[,;\n.]+", text.replace("_", " ")):
        part = " ".join(part.split()).strip(" -")
        if not part or len(part) > 180 or _UNSUITABLE.search(part):
            continue
        part = re.sub(r"^(?:(?:s?he|the (?:woman|man|person)) )?(?:wears?|wearing) ", "", part, flags=re.I)
        for join in re.finditer(r"\s+(?:and|with)\s+", part, re.I):
            a, b = part[:join.start()], part[join.end():]
            if any(_items(a)) and any(_items(b)):
                yield from _phrases(a)
                yield from _phrases(b)
                break
        else:
            yield part


def _unique(values):
    found = {}
    for value in values:
        found.setdefault(value.casefold(), value)
    return list(found.values())


def _observations(notes, side):
    body, head = [], []
    for note in notes:
        if note.get("placement") != side:
            continue
        details = note["details"]
        if note["role"] == "Kleidung" and isinstance(details, str):
            for phrase in _phrases(reference_scene.clean_outfit(details)):
                items = list(_items(phrase))
                if items:
                    target = head if all(_is_head(item, phrase) for item in items) else body
                    target.append(phrase)
                elif re.search(r"\b(?:sword|scabbard|pouch)\b", phrase, re.I) and _HELD.search(phrase):
                    body.append(phrase)
        elif note["role"] in ("person", "Gesicht") and isinstance(details, dict):
            # A portrait supplies eyewear, never the source outfit or a pose.
            for phrase in _phrases(details.get("face", "")):
                for item in sculpt._EXTRAS.finditer(phrase):
                    if re.fullmatch(r"(?:eye|sun)?glasses|goggles|spectacles", item["piece"], re.I):
                        head.append(item[0])
    return _unique(body), _unique(head)


def _written(instruction, side):
    # A specific wardrobe request takes precedence in that area. Keep "Kleidung
    # beibehalten" and other generic references eligible for protection.
    text = " ".join(t for pos, t in reference_scene.placed_clauses(instruction) if pos in (None, side))
    body = head = False
    for item in _items(text):
        if item[0].lower() == "top" and re.search(r"\b(?:the|on|at)\s+$", text[:item.start()]):
            continue
        if _HEAD.fullmatch(item["piece"]):
            head = True
        else:
            body = True
    if re.search(r"\b(?:ohne|keine?|without|no)\s+(?:kleidung|outfits?|clothes|clothing|accessories|accessoires)\b", text):
        body = head = True
    if re.search(r"\b(?:mantel|mäntel|harnisch|panzer|stiefel|handschuhe?|pullover|"
                 r"\w*(?:kleid|rock|hemd|hose|jacke|mantel|anzug|rüstung|schürze))\b", text):
        body = True
    return body, head


def _without(text, replaced, *, wardrobe=False):
    """Drop stale descriptions, preserving e.g. face and hair next to glasses."""
    def remove(match):
        return " " if match["piece"].casefold() in replaced else match[0]

    kept = []
    for phrase in re.split(r"[,;\n]+", text):
        if '"' not in phrase and any(_items(phrase)):
            if wardrobe:
                continue
            for pattern in (sculpt._CLOTHES, sculpt._EXTRAS):
                phrase = pattern.sub(remove, phrase)
            phrase = re.sub(r"\b(?:with|and|wears?|wearing)\s*\.?$", "", phrase.strip(), flags=re.I)
        if phrase.strip(" .") and not re.fullmatch(r"(?:s?he|an?|with|and)\.?", phrase.strip(), re.I):
            kept.append(phrase.strip())
    return ", ".join(kept)


def _complete(fields, assigned, separate):
    """Keep good rewrites verbatim, including order, shared garment types and palette."""
    def norm(text):
        return " " + " ".join(re.findall(r"[^\W_]+", text.casefold())) + " "

    phrases = {i: {norm(p) for p in body + head} for i, (body, head, _, _) in assigned.items()}
    nouns = {i: {m["piece"].casefold() for part in parts for m in _items(part)} for i, parts in phrases.items()}
    if not any(phrases.values()):
        return False
    for i in (1, 2):
        body = norm(fields[f"body_{i}"])
        head = norm(fields[f"head_{i}"])
        own = phrases.get(i, set())
        other = phrases.get(3 - i, set())
        if any(p not in body and p not in head for p in own):
            return False
        if any(p in body or p in head for p in other - own):
            return False
        if i in assigned and not any(assigned[i][2:]):
            foreign = nouns.get(3 - i, set()) - nouns[i]
            if any(m["piece"].casefold() in foreign for m in _items(body + head)):
                return False
        if separate and i in assigned:
            local, details = assigned[i][:2]
            if any(norm(p) not in body for p in local) or any(norm(p) not in head for p in details):
                return False
    return True


def protect(fields, notes, instruction, sides, tagged, overrides, separate=False):
    """Repair the structured fields before palette, body/head masks and token selection."""
    log = []
    assigned = {}
    for i, side in enumerate(sides, 1):
        body, head = _observations(notes, side)
        if not body and not head:
            continue
        own_body, own_head = _written(instruction, side)
        assigned[i] = ([] if own_body else body, [] if own_head else head, own_body, own_head)
    if not assigned:
        return []
    if all(v is None for v in overrides) and _complete(fields, assigned, separate):
        return [f"Referenz · Region {i} · Kleidung und Zubehör vollständig"
                for i, (body, head, _, _) in assigned.items() if body or head]
    # Remove an accessory that the rewrite moved to the *other* head, too.
    # A helmet carried in the hand must not become a second helmet on a head.
    names = {m["piece"].casefold() for body, head, _, _ in assigned.values()
             for part in body + head for m in _items(part)}
    full_outfits = 0
    for i, (body, head, own_body, own_head) in assigned.items():
        if not body and not head:
            continue
        pieces = [m["piece"].casefold() for part in body for m in _items(part)]
        primary = next((name for name in pieces if _MAIN.fullmatch(name)), None)
        # A whole outfit supersedes an invented one. A belt or brooch by itself
        # only supersedes the same accessory; it cannot erase a coat or shirt.
        if primary:
            full_outfits += 1
            fields[f"garment_{i}"] = primary
            shades = _unique(m[0].lower() for part in body for m in _COLOR.finditer(part)
                             if m[0].lower() not in {"dark", "light", "pale", "bright", "deep"})
            fields[f"colors_{i}"] = ", ".join(shades)
            fields[f"pattern_{i}"] = ""
        if not own_body:
            key = f"body_{i}"
            rest = _without(fields[key], names, wardrobe=bool(primary))
            outfit = ", ".join(body)
            if outfit and not tagged:
                outfit = f"On the {sides[i - 1]}, {outfit}."
            fields[key] = (", " if tagged else " ").join(filter(None, (outfit, rest)))
        if overrides[i - 1] is not None:
            head = []
        elif not own_head:
            key = f"head_{i}"
            kept = _without(fields[key], names)
            fields[key] = ", ".join(filter(None, [kept.rstrip("."), *head])) if head else kept
        if body or head:
            log.append(f"Referenz · Region {i} · Kleidung und Zubehör {len(body)} · Am Kopf {len(head)}")
    if tagged and full_outfits == 2:
        # Rebuild the common garment types and palette from the corrected
        # fields in tag_fields. Preserve the shared action and literal text.
        shared = [part for part in xl._items(fields["scene"]) if '"' in part or not any(_items(part))]
        if shared:
            fields["scene"] = ", ".join(shared)
    return log
