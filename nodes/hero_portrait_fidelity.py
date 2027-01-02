"""Local, source-bound visual facts and checks for Helden Software portraits."""

import re

from .hero_equipment import describe_hand


# Only these visual labels leave the notes parser. Never send a complete note
# or a slice of free-form campaign history to the model.
_FEATURES = {
    "Leuchtend grüne Katzenaugen": (r"katzenaugen\s+leuchtend grün|leuchtend grüne katzenaugen", "glowing green cat eyes"),
    "Katzenaugen": (r"katzenaugen", "catlike eyes"),
    "Katzenohren": (r"katzenohren", "cat ears"),
    "Schnurrhaare": (r"schnurrhaare", "whiskers"),
    "Katzenhände": (r"katzenhände", "feline hands"),
    "Katzenähnliches Gesicht": (r"katzenähnliche[sm]? gesicht", "a catlike face"),
    "Magische Zeichen auf der Haut": (r"(?:körper mit magischen zeichen|magische[nr]? zeichen[^.;\n]{0,40}\bhaut)", "magical markings on the skin"),
    "Hellbraune Haut": (r"hellbraune[rn]? haut", "light brown skin"),
    "Dunkle Haut": (r"dunkle[rn]? haut", "dark skin"),
    "Helle Haut": (r"helle[rn]? haut", "fair skin"),
    "Langes Haar": (r"lange[srn]? haare?", "long hair"),
    "Kurzes Haar": (r"kurze[srn]? haare?", "short hair"),
    "Lockiges Haar": (r"lockige[srn]? haare?", "curly hair"),
    "Scharfe Gesichtszüge": (r"scharfe[nr]? gesichtszüge", "sharp facial features"),
    "Sommersprossen": (r"sommersprossen", "freckles"),
    "Spitze Ohren": (r"spitze[nr]? ohren", "pointed ears"),
    "Narbe über dem linken Auge": (r"narbe über dem linken auge", "scar above the left eye"),
    "Narbe über dem rechten Auge": (r"narbe über dem rechten auge", "scar above the right eye"),
}
_RANGE = re.compile(r"\b(\d{1,5})[ \t]*(?:bis|[-–])[ \t]*(\d{1,5})[ \t]*[:=][ \t]*([^;\n]*)", re.I)
_NONVISUAL = re.compile(
    r"\b(?:kein\w*|ohne|nicht|weder|früher|ehemals|verloren|entfernt|mutter|vater|großvater|großmutter|"
    r"bruder|schwester|begleiter\w*|vertraute\w*|träumt|wünscht|hätte|könnte|ignore|ignoriere)\b", re.I,
)


def _features(text):
    features = []
    for clause in re.split(r"[.;!\n]", text):
        if _NONVISUAL.search(clause):
            continue
        for label, (pattern, _) in _FEATURES.items():
            if label == "Katzenaugen" and "Leuchtend grüne Katzenaugen" in features:
                continue
            if re.search(rf"\b(?:{pattern})\b", clause, re.I):
                features.append(label)
    return list(dict.fromkeys(features))


def extract_visual_notes(notes):
    features, stages = [], []
    for text in notes:
        for match in _RANGE.finditer(text):
            start, end, description = match.groups()
            stages.append({"min": int(start), "max": int(end), "features": _features(description)})
        features.extend(_features(_RANGE.sub("", text)))
    return list(dict.fromkeys(features)), stages


def note_facts(hero, task, warnings):
    features = list(hero.get("visual_notes", ()))
    stages = hero.get("transformation_stages", ())
    if not task.get("use_visual_notes", True):
        if features or stages:
            warnings.append("Visuelle Notizen ausgeschaltet.")
        return []
    if stages:
        value = task.get("transformation_level", -1)
        if value < 0:
            warnings.append("Verwandlungsstufe offen. Für die Verwandlung einen XML-Wert wählen.")
        else:
            # At a shared boundary the range starting there wins.
            stage = max((s for s in stages if s["min"] <= value <= s["max"]),
                        key=lambda s: s["min"], default=None)
            if stage and stage["features"]:
                features.extend(stage["features"])
                warnings.append(f"Verwandlungswert {value} im Bereich {stage['min']}–{stage['max']}.")
            else:
                warnings.append(f"Verwandlungswert {value} ohne erkennbare Beschreibung. Keine Ergänzung.")
    if "Stigma" in hero.get("visible_traits", ()) and not features and not stages:
        warnings.append("Stigma ohne erkannte Beschreibung. Keine Merkmale erfunden.")

    rear = task.get("view", {}).get("selection") == "Von hinten"
    head = task.get("framing", {}).get("selection") in ("Nur Kopf", "Kopf und Schultern")
    facts = []
    for label in dict.fromkeys(features):
        if rear and re.search("augen|Auge|Gesicht|Schnurrhaare|Sommersprossen", label):
            warnings.append(f"Bei Rückansicht ausgelassen · {label}")
            continue
        if head and label == "Katzenhände":
            warnings.append(f"Außerhalb des Ausschnitts · {label}")
            continue
        translation = label if task.get("output_language") == "German" else _FEATURES[label][1]
        facts.append((label, translation))
    return facts


FIDELITY_MODES = {
    "Streng": "Never omit an XML fact or change a documented feature. Use only visible source facts. No embellishment.",
    "Ausgewogen": "Keep all XML facts unless additional_details explicitly replaces that specific feature.",
    "Kreativ": "Allow artistic interpretations of flexible descriptions within the detail policy. Keep protected facts.",
}
_LABELS = {
    "identity": "Spezies", "age": "Alter", "build": "Körperbau", "eyes": "Augen", "hair": "Haare",
    "appearance": "Aussehen", "trait": "Anatomie", "note": "Notizen", "equipment": "Ausrüstung",
    "profession": "Beruf", "description": "Heldentext",
}
_OVERRIDE_TERMS = {
    "eyes": r"aug(?:e|en)|eyes?|iris|pupill", "hair": r"haar|frisur|hair|bald|glatze|zopf|braid",
    "age": r"\balter\b|jahre|jünger|älter|\bage\b|years?|younger|older",
    "build": r"größe|gewicht|körper|statur|cm\b|kg\b|height|build|weight",
    "identity": r"spezies|geschlecht|mensch|elf|zwerg|species|gender|human|dwarf|orc",
    "note": r"stigma|auge|ohr|gesicht|haar|haut|zeichen|narbe|hand|marking|eyes?|ears?|face|hair|skin|scar",
    "trait": r"anatom|schwanz|klaue|kralle|horn|gehörn|flügel|gliedmaß|fell|tail|claw|wing|fur",
}


def protected_ids(plan, task, selection):
    """Keep automatic model omissions local to the feature the user actually changed."""
    mode = task["xml_fidelity"]
    labels = {part.strip().casefold() for part in re.split(r"[,;\n]", selection) if part.strip()}
    for unknown in sorted(labels - {v.casefold() for k, v in _LABELS.items() if k not in ("description", "equipment")}):
        plan["warnings"].append(f"Unbekanntes Merkmal · {unknown}")
    protected = []
    for key in plan["character_ids"]:
        group = key.split("_")[0]
        if group == "description":
            continue
        if mode == "Streng" or _LABELS[group].casefold() in labels:
            protected.append(key)
        elif mode == "Ausgewogen" and group in _OVERRIDE_TERMS:
            if not re.search(_OVERRIDE_TERMS[group], task["additional_details"], re.I):
                protected.append(key)
    return protected


def correct_descriptions(plan, localized, result, colors):
    """Correct literal conflicts before composing so no rejected phrase can be restored by the final check."""
    fixed = plan["fixed_translations"]
    protected = set(plan["protected"])
    changes = result["corrected"]
    fragments = [k for k in localized if k not in fixed and (
        k in ("pose", "expression", "additional_details") or k.startswith("appearance_")
    )]
    if not fragments:
        return
    for key, en, de in (("eyes", "eyes", "Augen"), ("hair", "hair", "Haar")):
        if key not in protected or key not in fixed:
            continue
        source = plan["fields"][key].partition(": ")[2]
        if source.casefold() not in colors:
            continue
        german = fixed[key] == plan["fields"][key]
        terms = colors.keys() if german else colors.values()
        names = "|".join(re.escape(c) for c in sorted(set(terms), key=len, reverse=True))
        color = source if german else colors[source.casefold()]
        noun = de + (r"e?" if key == "hair" else "") if german else en
        ending = r"(?P<ending>e[nrms]?)?" if german else ""
        patterns = (
            rf"\b(?P<color>{names}){ending}(?=\s+{noun}\b(?!\s+(?:ribbon|clip|tie|pin|band)\b))",
            rf"\b{noun}\s+(?:is|are|ist|sind)\s+(?P<color>{names})\b",
            rf"\b(?:{de}farbe|{en.rstrip('s')} colou?r)\s*:\s*(?P<color>{names})\b",
        )

        def correct(match):
            if match.group("color").casefold() == color.casefold():
                return match[0]
            changes.add(key)
            return match[0][:match.start("color") - match.start()] + color + (match.groupdict().get("ending") or "")

        for field in fragments:
            for pattern in patterns:
                localized[field] = re.sub(pattern, correct, localized[field], flags=re.I)
    if "age" in protected and "age" in fixed:
        age = fixed["age"].split()[0]
        for field in fragments:
            value = re.sub(r"\b\d+(?:[.,]\d+)?(?=([- ]years?[- ]old| Jahre alt)\b)", age, localized[field], flags=re.I)
            if value != localized[field]:
                changes.add("age")
                localized[field] = value


def _comparison(text):
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def verify_portrait(positive, plan, localized, result, task):
    """Check the final, formatted text against local anchors and selected translated fragments."""
    if "description" in plan["character_ids"]:
        return positive, "Heldentext ohne strukturierte XML-Merkmale."
    omitted = result["omitted_fact_ids"]
    changes = set(result["corrected"]) - set(omitted)
    german = task["output_language"] == "German"
    caption = task["prompt_format"]["selection"] in ("Anima", "MOSS-Image")
    fixed = plan["fixed_translations"]
    lines = []
    normalized = " " + _comparison(positive) + " "
    for key in plan["character_ids"] + result["equipment_ids"]:
        label = _LABELS[key.split("_")[0]]
        if key in omitted:
            lines.append(f"{label} · durch Zusatzvorgabe ersetzt")
            continue
        value = fixed.get(key, localized[key]).strip(" .,;\n")
        # Caption profiles inflect these German fields and join measurements with commas.
        check = value
        if caption and german:
            check = check.replace("Augenfarbe: ", "die Augen sind ").replace("Haarfarbe: ", "das Haar ist ")
            check = re.sub(r"^([^,;]+); (weiblich|männlich)$", r"eine \2e Figur der Spezies \1", check)
        check = describe_hand(check, plan["hands"].get(key), german)
        if " " + _comparison(check) + " " not in normalized:
            separator = ", " if task["prompt_format"]["selection"] == "Tags" else " "
            positive += separator + check + ("" if separator == ", " else ".")
            changes.add(key)
        status = "lokal" if key in fixed else "Modelltext"
        if key in result["local_equipment"]:
            status = "XML-Ersatztext"
        if key in changes:
            status += ", korrigiert"
        lines.append(f"{label} · {check} ({status})")
    heading = f"Promptprüfung · {len(lines) - len(omitted)} Merkmale im Text, {len(changes)} korrigiert."
    return positive, "\n".join([heading, *lines, *plan["warnings"]])
