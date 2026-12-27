"""Manual sampling overrides and first-load observations shared by all Oneko samplers."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

import folder_paths


MODEL_FOLDERS = ("diffusion_models", "checkpoints")
TYPE_LABELS = {"anima": "Anima", "moss_image": "MOSS", "moss": "MOSS", "krea2": "Krea 2", "krea 2": "Krea 2"}
_MAX_BYTES = 4 * 1024 * 1024
_LOCK = threading.Lock()
_LIMITS = {"steps": (1, 10000), "switch_step": (1, 9999), "cfg": (0, 100), "shift": (0.01, 100)}
_TEXT = {"sampler_name", "sampler_name_2", "scheduler", "model_type", "variant"}


class DatabaseError(ValueError):
    pass


class DatabaseConflict(DatabaseError):
    pass


def database_path():
    root = (folder_paths.get_system_user_directory("oneko")
            if hasattr(folder_paths, "get_system_user_directory")
            else os.path.join(folder_paths.get_user_directory(), "__oneko"))
    return Path(root) / "model_database.json"


def _text(value, limit=128):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or not value.isprintable():
        raise DatabaseError("Bitte einen gültigen Namen eingeben.")
    return value.strip()


def type_name(value):
    label = value.strip()
    return TYPE_LABELS.get(label.casefold(), label)


def _match_key(section, name):
    label = type_name(name) if section == "model_types" else name.replace("\\", "/")
    return label.casefold()


def _key(section, value):
    if section == "model_types":
        return type_name(_text(value))
    if section != "models":
        raise DatabaseError("Unbekannter Bereich der Modelldatenbank.")
    key = _text(value, 1024).replace("\\", "/")
    if ":" in key or any(part in ("", ".", "..") for part in key.split("/")):
        raise DatabaseError("Bitte einen relativen Modellnamen ohne Laufwerk angeben.")
    return key


def model_key(path, name, category=None):
    """Keep identical filenames in different folders separate, without storing absolute paths."""
    if category in MODEL_FOLDERS and name and not os.path.isabs(name):
        return category + "/" + name.replace("\\", "/")
    if path:
        for folder in MODEL_FOLDERS:
            for root in folder_paths.get_folder_paths(folder):
                try:
                    return folder + "/" + Path(path).relative_to(root).as_posix()
                except ValueError:
                    continue
    clean = name.replace("\\", "/")
    if clean.startswith("/") or ":" in clean or ".." in clean.split("/"):
        return clean.rsplit("/", 1)[-1]
    return clean


def _entry(section, fields):
    if not isinstance(fields, dict):
        raise DatabaseError("Der Eintrag muss ein JSON-Objekt sein.")
    entry = {}
    for field, value in fields.items():
        if field in _LIMITS:
            low, high = _LIMITS[field]
            integer = field in ("steps", "switch_step")
            if (type(value) not in (int, float) or not low <= value <= high
                    or not math.isfinite(value) or (integer and not isinstance(value, int))):
                raise DatabaseError(f"{field} muss zwischen {low} und {high} liegen.")
            entry[field] = value if integer else float(value)
        elif field in _TEXT and not (section == "model_types" and field == "model_type"):
            text = _text(value)
            if field == "variant":
                text = text.casefold()
                if text not in ("auto", "turbo", "standard"):
                    raise DatabaseError("Variante muss auto, standard oder turbo sein.")
            entry[field] = text
        else:
            raise DatabaseError(f"Unbekanntes Feld {field}.")
    if entry.get("switch_step", 0) >= entry.get("steps", 10000):
        raise DatabaseError("Der Phasenwechsel muss vor dem letzten Schritt liegen.")
    return entry


def _revision(data):
    # A model finishing its first load must not invalidate an open editor or
    # trigger another load. Only manual settings affect sampling and conflicts.
    manual = [data["models"], data["model_types"]]
    return hashlib.sha256(json.dumps(manual, sort_keys=True).encode()).hexdigest()


def read_database():
    """Missing files mean factory settings. Never overwrite an unreadable database."""
    try:
        with database_path().open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        data = {"version": 1, "model_types": {}, "models": {}}
    except OSError as exc:
        raise DatabaseError("Modelldatenbank nicht lesbar.") from exc
    else:
        if len(raw) > _MAX_BYTES:
            raise DatabaseError("Modelldatenbank ist größer als 4 MiB.")
        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError) as exc:
            raise DatabaseError("Ungültiges JSON in model_database.json.") from exc
        if (not isinstance(data, dict) or data.get("version") != 1
                or not isinstance(data.get("models"), dict) or not isinstance(data.get("model_types"), dict)
                or not isinstance(data.get("detected", {}), dict)):
            raise DatabaseError("Unbekanntes Format in model_database.json.")
    return data, _revision(data)


def _file_settings(data, key):
    if not key:
        return {}
    names = [key]
    if key.partition("/")[0] in MODEL_FOLDERS:
        names.append(key.partition("/")[2])
    names.append(key.rsplit("/", 1)[-1])
    return _lookup(data["models"], "models", names)


def fingerprint(key=""):
    try:
        data, revision = read_database()
        if not key:
            return revision
        # A change to another file should not force this loader to reload weights.
        # Type information can come from the MODEL, which is not yet available here.
        relevant = [_file_settings(data, key), data["model_types"]]
        return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
    except DatabaseError as exc:
        return str(exc)


def _lookup(entries, section, candidates):
    normalized = {_match_key(section, k): k for k in entries}
    for name in candidates:
        key = normalized.get(_match_key(section, name))
        if key is not None:
            return _entry(section, entries[key])
    return {}


def _recorded(data, key):
    name = _match_key("models", key)
    return any(_match_key("models", existing) == name for existing in data.get("detected", {}))


def lookup(key, detected_type, requested_type):
    """An invalid entry must not halt an automatic queue or mask other models."""
    family = (requested_type or "").strip() or detected_type
    try:
        data, _ = read_database()
        item = _file_settings(data, key)
        family = type_name((requested_type or "").strip() or item.get("model_type") or detected_type)
        defaults = _lookup(data["model_types"], "model_types", [family])
        return family, defaults, item, "", _recorded(data, key)
    except DatabaseError as exc:
        return type_name(family), {}, {}, str(exc), False


def _write_database(data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > _MAX_BYTES:
        raise DatabaseError("Modelldatenbank wäre größer als 4 MiB.")
    target = database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # A concurrent reader sees either the complete old file or the complete new one.
    stream = tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp")
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def record_first_load(key, fields, profile, reason):
    """Insert once. Reading the latest data under the editor lock preserves concurrent edits."""
    key = _key("models", key)
    snapshot = _entry("models", fields)
    snapshot.update(profile=profile, reason=reason)
    with _LOCK:
        data, _ = read_database()
        if _recorded(data, key):
            return
        data.setdefault("detected", {})[key] = snapshot
        _write_database(data)


def save_entry(section, name, fields, revision):
    """An explicit editor action saves one entry. None deletes just that entry."""
    key = _key(section, name)
    entry = _entry(section, fields) if fields is not None else None
    if entry == {}:
        raise DatabaseError("Mindestens einen Wert eingeben oder den Eintrag löschen.")
    with _LOCK:
        data, current = read_database()
        if current != revision:
            raise DatabaseConflict("Die Datenbank wurde inzwischen geändert. Bitte neu öffnen.")
        items = data[section]
        previous = next((k for k in items if _match_key(section, k) == _match_key(section, key)), key)
        items.pop(previous, None)
        if entry is not None:
            items[key] = entry
        _write_database(data)
        return _revision(data)
