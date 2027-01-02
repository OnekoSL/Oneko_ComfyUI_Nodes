"""Choose visible gear from the export without combining alternative loadouts."""

import re


EQUIPMENT_MODES = {
    "Sichtbare Ausrüstung": "Select plausible visible clothing, jewelry and carried equipment from the inventory. Not all items are worn at once.",
    "Nur Kleidung und Schmuck": "Use listed clothing and jewelry only. Omit weapons, tools, bags and other props.",
    "Ohne Ausrüstung": "Omit inventory props, weapons and jewelry. Keep simple appropriate clothing.",
    "XML-Ausrüstungsset": "Use the supplied selection from one equipped set.",
    "Alltagskleidung": "Use the supplied everyday clothes and jewelry.",
    "Reisekleidung": "Use the supplied travel clothes and accessories.",
    "Kampfausrüstung": "Use the supplied outfit and equipped combat gear.",
    "Manuelle Auswahl": "Use only the supplied inventory selection.",
}

_HEAD = re.compile(r"hut\b|mütze|kapuze\b|helm|kappe|kopftuch|stirnband|turban|barett|ohrring|schmuckkamm|krone|gugel", re.I)
_NECK = re.compile(r"amulett|halskette|halstuch|fibel|brosche|umhang|mantel|kragen", re.I)
_LEGS = re.compile(r"hose|beinschienen|strümpfe|rock\b|lendentuch", re.I)
_FEET = re.compile(r"stiefel|schuh|sandale", re.I)
_CLOTHES = re.compile(
    r"(?:hemd|bluse|tunika|brusttuch|weste|jacke|mantel|umhang|kleid|rock|hose|kutte|kittel|wams|robe|"
    r"stiefel|schuhe?|sandalen?|handschuhe?|hut|mütze|kapuze|gürtel|rüstung|panzer|harnisch|helm|kappe|"
    r"kopftuch|stirnband|turban|barett|gugel|halstuch|kaftan|mieder|korsett|lendentuch|strümpfe|gambeson|"
    r"\b(?:shirt|blouse|tunic|vest|jacket|coat|cloak|dress|skirt|trousers|boots?|shoes?|hat|armor|armour))\b", re.I,
)
_JEWELRY = re.compile(r"\b(?:ohrring|armreif|halskette|amulett|wappenring|ring|fibel|brosche|schmuckkamm|krone)\b", re.I)
_TRAVEL = re.compile(r"rucksack|gürteltasche|wasserschlauch|wanderstab|schultertasche", re.I)
_ARMOR = re.compile(r"rüstung|helm|panzer|harnisch|schienen|gambeson|kürass|platte\b|schwertgürtel", re.I)


def describe_hand(item, hand, german):
    if not hand:
        return item
    side = {"rechts": ("right", "rechten"), "links": ("left", "linken")}[hand][german]
    return item.rstrip(".") + (f" in der {side} Hand" if german else f" in the {side} hand")


def without_clothing(text):
    return ", ".join(part.strip() for part in re.split(r"[,;]", text)
                     if part.strip() and not _CLOTHES.search(part) and not _ARMOR.search(part))


def _visible(name, crop, role):
    if crop in ("Nur Kopf", "Kopf und Schultern"):
        if role in ("weapon", "shield"):
            return False
        return bool(_HEAD.search(name) or (crop == "Kopf und Schultern" and _NECK.search(name)))
    if crop == "Bis zum Bauch" and _LEGS.search(name):
        return False
    return crop == "Ganzer Körper" or not _FEET.search(name)


def select_equipment(hero, task, warnings):
    """Return candidate labels, explicit hand assignments and whether all labels are required."""
    inventory = hero.get("equipment", [])
    mode = task.get("equipment_mode", {}).get("selection", "Sichtbare Ausrüstung")
    crop = task.get("framing", {}).get("selection", "Bis zum Bauch")
    outfit = "clothing" in task.get("image_fields", ())
    if mode == "Ohne Ausrüstung":
        return [], {}, False
    if mode in ("Sichtbare Ausrüstung", "Nur Kleidung und Schmuck"):
        if mode == "Nur Kleidung und Schmuck":
            inventory = [n for n in inventory if (_CLOTHES.search(n) or _JEWELRY.search(n)) and not _ARMOR.search(n)]
        if outfit:
            inventory = [n for n in inventory if not _CLOTHES.search(n) and not _ARMOR.search(n)]
        return inventory, {}, False

    number = str(task.get("equipment_set", 0))
    entries = hero.get("equipment_sets", {}).get(number, [])
    selected, hands = [], {}

    def add(name, role="", hand=""):
        if name in selected:
            return
        if not _visible(name, crop, role):
            if mode == "Manuelle Auswahl":
                warnings.append(f"Außerhalb des Ausschnitts · {name}")
            return
        if outfit and (role == "armor" or _CLOTHES.search(name) or _ARMOR.search(name)):
            if mode == "Manuelle Auswahl":
                warnings.append(f"Durch Kleidungsbild ersetzt · {name}")
            return
        if hand and hand in hands.values():
            if mode == "Manuelle Auswahl":
                warnings.append(f"Hand bereits belegt · {name}")
            return
        selected.append(name)
        if hand:
            hands[name] = hand

    if mode == "Manuelle Auswahl":
        lookup = {name.casefold(): name for name in inventory}
        for line in task.get("equipment_selection", "").splitlines():
            key = line.strip().casefold()
            if not key:
                continue
            entry = next((e for e in entries if key in (e["position"].casefold(), e["item"].casefold())), None)
            if entry:
                add(entry["item"], entry["role"], entry.get("hand"))
            elif key in lookup:
                add(lookup[key])
            else:
                warnings.append(f"Nicht im Inventar oder Set {number} gefunden: {line.strip()}.")
        return selected, hands, True

    if mode in ("XML-Ausrüstungsset", "Kampfausrüstung"):
        if not entries:
            warnings.append(f"Keine Belegung für XML-Set {number}.")
        else:
            warnings.append(f"XML-Set {number}. Pro Hand gilt die erste passende Waffe.")
        for entry in entries:
            if entry["role"] == "armor":
                add(entry["item"], "armor")
        weapons = [e for e in entries if e["role"] == "weapon"]
        for entry in weapons:
            if entry.get("hand"):
                add(entry["item"], "weapon", entry["hand"])
        if not hands and weapons:
            add(weapons[0]["item"], "weapon")
        if len(hands) < 2:
            shield = next((e for e in entries if e["role"] == "shield"), None)
            if shield:
                add(shield["item"], "shield")
        if mode == "XML-Ausrüstungsset":
            return selected, hands, True

    # Keep one item per garment layer and do not dress the figure in a second
    # outfit under armor. Only use items actually present in this inventory.
    layers = (r"hemd|bluse|tunika|wams|kleid|robe|kaftan|brusttuch", r"hose|rock\b|lendentuch",
              r"schuhe|stiefel|sandalen", r"gürtel\b", r"umhang|mantel|jacke|weste", r"hut|kopftuch|mütze|turban")
    if mode != "Kampfausrüstung" or not any(e["role"] == "armor" for e in entries):
        for layer in layers:
            item = next((n for n in inventory if re.search(layer, n, re.I) and _visible(n, crop, "")
                         and not _ARMOR.search(n) and not re.search("unterhose|nachthemd|unterkleid", n, re.I)), None)
            if item:
                add(item)
    if mode == "Alltagskleidung":
        jewelry = next((n for n in inventory if _JEWELRY.search(n)), None)
        if jewelry:
            add(jewelry)
    if mode == "Reisekleidung":
        for item in inventory:
            if _TRAVEL.search(item):
                add(item)
    return selected, hands, True
