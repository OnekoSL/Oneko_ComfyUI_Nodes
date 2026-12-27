"""Choose sampler inputs from the loaded model without touching weights or the graph."""

import json
import math
import os
from pathlib import Path
import re
import struct
from dataclasses import dataclass

import comfy.samplers
import comfy.utils
from comfy_execution.graph import ExecutionBlocker
import folder_paths

from . import model_database as database
from . import model_database_routes  # Register the shared editor during ComfyUI startup.

_TYPE_INPUT = ("STRING", {"default": "", "advanced": True, "placeholder": "Automatisch",
                          "tooltip": "Freier Modelltyp für diesen Workflow. Leer lassen für die Modelldatenbank und die erkannte Architektur."})
_PROFILES = ["Oneko (2 Phasen)", "Core (1 Phase)"]
_MODES = ["Automatisch", "Standard", "Turbo"]
_MAX_HEADER = 16 * 1024 * 1024


def _basename(name):
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def _model_file(model, model_name, category=None):
    # Core stores the original diffusion/checkpoint path on the patcher and its
    # clones. Never invoke the factory or treat a supplied string as an absolute path.
    factory = getattr(model, "cached_patcher_init", None)
    if isinstance(factory, tuple) and len(factory) > 1 and isinstance(factory[1], tuple) and factory[1]:
        path = factory[1][0]
        if isinstance(path, (str, os.PathLike)) and os.path.isabs(path):
            return os.fspath(path), os.fspath(path)
    name = (model_name or "").strip().replace("\\", "/")
    if name and not re.search(r"(^/|:|\x00|(?:^|/)\.\.(?:/|$))", name):
        for folder in (category,) if category else database.MODEL_FOLDERS:
            path = folder_paths.get_full_path(folder, name)
            if path:
                return path, name
    return None, name


def _metadata(path):
    if not path or not path.lower().endswith(".safetensors"):
        return {}
    try:
        header = json.loads(comfy.utils.safetensors_header(path, max_size=_MAX_HEADER) or b"{}")
        if isinstance(header, dict) and isinstance(header.get("__metadata__"), dict):
            return header["__metadata__"]
    except (OSError, ValueError, RecursionError, struct.error):
        pass  # An unreadable header should not interrupt a batch.
    return {}


def _family(model, name):
    base = getattr(model, "model", None)
    config = getattr(getattr(base, "model_config", None), "unet_config", {}) or {}
    architecture = config.get("image_model")
    if isinstance(architecture, str) and architecture.strip():
        return database.type_name(architecture)
    # Legacy loaders may supply only a file name or the model class.
    label = type(base).__name__ + " " + "/".join(name.replace("\\", "/").split("/")[-2:])
    if re.search(r"krea[-_ ]?2", label, re.I):
        return "Krea 2"
    if re.search(r"moss", label, re.I):
        return "MOSS"
    if re.search(r"anima(?!t)", label, re.I):
        return "Anima"
    return "Andere"


def _variant(name):
    if not isinstance(name, str):
        return None
    label = _basename(name).casefold()
    if re.search(r"(?<![a-z])(?:non?|not|de|without|un)[-_ ]?turbo|un[-_ ]?distilled", label):
        return False
    if "turbo" in label:
        return True
    if re.search(r"(?:^|[^a-z]|krea)raw(?:$|[^a-z]|bf16|fp|int|v\d)|anima[-_ ]?(?:base|aesthetic)", label):
        return False
    return None


def _turbo_lora(loras):
    partial = False
    for name, strength in loras:
        if _variant(name) is not True:
            continue
        try:
            weight = float(strength)
        except (ValueError, TypeError, OverflowError):
            continue
        if weight >= 1:
            return True, _basename(name)
        partial |= weight > 0
    return None, "Turbo-LoRA mit Teilstärke" if partial else ""


def _saved_variant(prompt):
    """Follow only model inputs feeding a saved checkpoint, never previews or text."""
    try:
        graph = json.loads(prompt)
    except (ValueError, TypeError, RecursionError):
        return None, ""
    if not isinstance(graph, dict):
        return None, ""
    roots = [n for n in graph.values() if isinstance(n, dict)
             and n.get("class_type") in ("ModelSave", "CheckpointSave")]
    if len(roots) != 1:
        return None, ""
    cache = {}

    def trace(link, depth):
        if not isinstance(link, list) or len(link) != 2 or depth > 64:
            return None, ""
        key = str(link[0])
        if key in cache:
            return cache[key]
        cache[key] = (None, "")  # Cycle guard for malformed embedded graphs.
        node = graph.get(key)
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            inputs = node["inputs"]
            if node.get("class_type") == "ModelMergeSimple" and inputs.get("ratio") in (0, 1):
                selected = "model1" if inputs["ratio"] == 1 else "model2"
                cache[key] = trace(inputs.get(selected), depth + 1)
            else:
                cache[key] = inspect(inputs, depth)
        return cache[key]

    def inspect(inputs, depth):
        for field in ("unet_name", "ckpt_name"):
            name = inputs.get(field)
            if isinstance(name, str):
                return _variant(name), _basename(name)
        # Standard LoRA loaders, rgthree Power LoRA and LoRA Manager.
        loras = [(inputs.get("lora_name"), inputs.get("strength_model"))]
        stack = inputs.get("loras")
        if isinstance(stack, dict):
            stack = stack.get("__value__")
        entries = list(stack) if isinstance(stack, list) else []
        entries.extend(v for k, v in inputs.items() if k.startswith("lora_") and isinstance(v, dict))
        for entry in entries:
            if isinstance(entry, dict) and entry.get("on", entry.get("active", True)) is True:
                loras.append((entry.get("lora", entry.get("name")), entry.get("strength")))
        variant, source = _turbo_lora(loras)
        if source:
            return variant, source
        parents = [v for k, v in inputs.items() if re.fullmatch(r"model\d*", k) and isinstance(v, list)]
        if not parents:
            return None, ""
        sources = [trace(parent, depth + 1) for parent in parents]
        if len({s[0] for s in sources}) > 1 or (sources[0][0] is None and len(set(sources)) > 1):
            return None, "gemischte Modellquellen"
        return sources[0]

    inputs = roots[0].get("inputs")
    return trace(inputs.get("model"), 0) if isinstance(inputs, dict) else (None, "")


def _file_variant(path, filename):
    meta = _metadata(path)
    for field in ("is_turbo", "turbo"):
        value = str(meta.get(field, "")).strip().lower()
        if value in ("true", "false", "1", "0"):
            return value in ("true", "1"), f"Metadaten ({field})"
    for field, value in (("Dateiname", filename), ("Modelltitel", meta.get("modelspec.title"))):
        variant = _variant(value)
        if variant is not None:
            return variant, field
    # Some mergers store the applied LoRAs and multipliers in parallel fields.
    if meta.get("lora_paths") and meta.get("lora_multipliers"):
        paths = str(meta["lora_paths"]).split("|")
        weights = str(meta["lora_multipliers"]).split(",")
        if len(paths) == len(weights):
            variant, source = _turbo_lora(zip(paths, weights))
            if source:
                return variant, source
    variant, source = _saved_variant(meta.get("prompt", ""))
    if source:
        return variant, f"Gespeicherte Quelle ({source})" if variant is not None else source
    for field in ("base_model", "merged_from", "modelspec.merged_from"):
        base = meta.get(field)
        variant = _variant(base)
        if variant is not None:
            return variant, f"Basismodell ({_basename(base)})"
    return None, ""


def _nearby_source(path, source):
    # Check at most one more header. Never follow paths or links from metadata.
    if not path or not source.lower().endswith(".safetensors") or re.search(r"[/\\:\x00]", source):
        return None, ""
    try:
        current = Path(path).resolve(strict=True)
        candidate = current.with_name(source)
        if candidate == current or not candidate.is_file() or candidate.resolve(strict=True) != candidate:
            return None, ""
        return _file_variant(str(candidate), source)
    except (OSError, RuntimeError, ValueError):
        return None, ""


def _file_hint(path, filename):
    variant, reason = _file_variant(path, filename)
    if variant is None:
        inferred, evidence = _nearby_source(path, reason)
        if inferred is not None:
            return inferred, f"Abgeleitet über lokale Quelle {reason} – {evidence}"
    return variant, reason


def _automatic_variant(hint, family, defaults):
    variant, reason = hint
    if variant is not None:
        return variant, reason
    if defaults.get("variant") in ("standard", "turbo"):
        return defaults["variant"] == "turbo", "Modelldatenbank (Typvorgabe)"
    reason = reason or "keine eindeutige Kennzeichnung"
    return family == "Krea 2", f"Annahme für {family} ({reason})"


def _detect(path, filename, family, mode, rules, item, defaults, hint=None):
    if mode in ("Standard", "Turbo"):
        return mode == "Turbo", "manuell"
    for line in (rules or "").splitlines():
        target, sep, option = line.rpartition("=")
        option = option.strip().casefold()
        if sep and filename and target.strip().casefold() == filename.casefold() and option in ("turbo", "standard"):
            return option == "turbo", "Dateiregel"

    if item.get("variant") in ("standard", "turbo"):
        return item["variant"] == "turbo", "Modelldatenbank (Datei)"
    return _automatic_variant(hint or _file_hint(path, filename), family, defaults)


@dataclass(frozen=True)
class _Settings:
    steps: int
    cfg: float
    first: str = "euler"
    second: str = "euler"
    scheduler: str = "simple"


def _settings(family, turbo, dual):
    if turbo:
        return _Settings(10 if family == "Anima" else 8, 1.0)
    if family == "Anima":
        if dual:
            return _Settings(36, 4.5, "res_2m_ode", "sonar_euler", "beta57")
        return _Settings(36, 4.5, "er_sde", "er_sde")
    if family == "MOSS":
        if dual:
            return _Settings(30, 3.0, "res_2m_ode", "sonar_euler")
        return _Settings(25, 2.5, "er_sde", "er_sde")
    if family == "Krea 2":
        return _Settings(52, 4.5)  # RAW: Krea guidance 3.5 corresponds to Comfy CFG 4.5.
    return _Settings(25, 4.0)


def _available(plan, dual):
    # Extension samplers can be registered after Oneko imports.
    samplers = comfy.samplers.KSampler.SAMPLERS
    first = plan.first if plan.first in samplers else "er_sde" if "er_sde" in samplers else "euler"
    second = plan.second if plan.second in samplers else "euler"
    scheduler = plan.scheduler if plan.scheduler in comfy.samplers.KSampler.SCHEDULERS else "simple"
    return first, second if dual else first, scheduler


# Core uses the exponential Flux shift for Krea 2, AuraFlow expects the factor.
_SHIFTS = {"MOSS": 5.0, "Anima": 3.0, "Krea 2": math.exp(1.15)}


def _record_detection(key, architecture, hint, profile):
    """Keep the original recognition independent of local rules and manual overrides."""
    dual = profile == _PROFILES[0]
    turbo, reason = _automatic_variant(hint, architecture, {})
    plan = _settings(architecture, turbo, dual)
    first, second, scheduler = _available(plan, dual)
    fields = {
        "model_type": architecture, "variant": "turbo" if turbo else "standard",
        "sampler_name": first, "scheduler": scheduler, "steps": plan.steps, "cfg": plan.cfg,
    }
    if dual:
        fields.update(sampler_name_2=second, switch_step=round(plan.steps * 0.6))
    if architecture in _SHIFTS:
        fields["shift"] = round(_SHIFTS[architecture], 5)
    database.record_first_load(key, fields, profile, reason)


class OnekoAutoSamplerSettings:
    CATEGORY = "Oneko/05 Sampling"
    FUNCTION = "settings_with_info"
    DESCRIPTION = (
        "Erkennt Standard und Turbo. Die Modelldatenbank speichert eigene Werte pro Datei und freiem Modelltyp. "
        "info zeigt die Entscheidung in JSON View."
    )
    # As in Noise Profile Cycler, use the actual menu lists. These also connect
    # to legacy KSampler widgets, which validate the entire list as their type.
    RETURN_TYPES = (comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SAMPLERS,
                    comfy.samplers.KSampler.SCHEDULERS, "INT", "FLOAT", "INT", "FLOAT", "BOOLEAN", "STRING")
    RETURN_NAMES = ("sampler_name", "sampler_name_2", "scheduler", "steps", "cfg", "switch_step",
                    "shift_auraflow", "is_turbo", "info")
    OUTPUT_TOOLTIPS = (
        "Erster KSamplerSelect oder sampler_name am KSampler.",
        "Zweiter KSamplerSelect bei zwei Phasen.",
        "Scheduler für BasicScheduler oder KSampler.",
        "Gesamtschritte über beide Phasen.",
        "CFG für CFGGuider oder KSampler.",
        "Gleicher Wert für end_at_step der ersten und start_at_step der zweiten Phase.",
        "Nur für ModelSamplingAuraFlow mit sampling=flow. Bei Krea 2 entspricht 3,158 dem nativen Shift 1,15.",
        "Die tatsächlich verwendete Turbo-Auswahl, einschließlich manueller Regeln.",
        "Modell, Begründung und alle verwendeten Werte als JSON für JSON View (Oneko).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Direkt vom Loader, vor ModelSamplingAuraFlow."}),
                "mode": (_MODES, {"default": _MODES[0], "tooltip": "Standard oder Turbo erzwingt die Variante für alle Dateien."}),
                "profile": (_PROFILES, {"default": _PROFILES[0],
                                       "tooltip": "Zwei Phasen mit Wechsel nach etwa 60 % oder ein einzelner Core-Sampler."}),
            },
            "optional": {
                "model_name": ("STRING", {"forceInput": True, "tooltip": "Optional unet_name oder ckpt_name vom Cycler, falls dem Modell die Herkunft fehlt."}),
                "rules": ("STRING", {"default": "", "multiline": True, "advanced": True,
                                     "placeholder": "MeinModell.safetensors = turbo",
                                     "tooltip": "Optional eine Regel je Zeile. Exakter Dateiname mit Endung = turbo oder = standard. Gilt bei Automatisch."}),
                "model_type": _TYPE_INPUT,
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return database.fingerprint()

    def settings_with_info(self, **kwargs):
        result = self.settings(**kwargs)
        return {"result": result, "ui": {"oneko_sampling": [result[-1]]}}

    def settings(self, model, mode=_MODES[0], profile=_PROFILES[0], model_name="", rules="",
                 model_type="", category=None):
        path, name = _model_file(model, model_name, category)
        filename = _basename(name)
        key = database.model_key(path, model_name if category else name, category)
        architecture = _family(model, name)
        family, defaults, item, warning, recorded = database.lookup(key, architecture, model_type)
        hint = None
        # A Cycler reaches this point only after loading its model. For other
        # loaders, require a resolved model file rather than an arbitrary label.
        if not recorded and not warning and key and (category or (path and os.path.isfile(path))):
            hint = _file_hint(path, filename)
            try:
                _record_detection(key, architecture, hint, profile)
                recorded = True
            except (OSError, ValueError, RecursionError):
                warning = "Ersterkennung konnte nicht gespeichert werden. Die Berechnung läuft weiter."
        # A user-defined type may override just one field of a known architecture.
        builtin = family if family in database.TYPE_LABELS.values() else architecture
        turbo, reason = _detect(path, filename, builtin, mode, rules, item, defaults, hint)
        # A forced Turbo selection must not inherit e.g. 52 steps from a RAW-only entry.
        values = {}
        sources = []
        for label, entry in (("Modelltyp", defaults), ("Datei", item)):
            if entry and entry.get("variant", "auto") in ("auto", "turbo" if turbo else "standard"):
                values.update(entry)
                sources.append(label)
        dual = profile == _PROFILES[0]
        base = _settings(builtin, turbo, dual)
        if dual and values.get("steps") == 1:
            warning = "Zwei Phasen benötigen mindestens zwei Schritte. Die Schrittzahl wurde auf 2 erhöht."
        plan = _Settings(max(2 if dual else 1, values.get("steps", base.steps)), values.get("cfg", base.cfg),
                         values.get("sampler_name", base.first), values.get("sampler_name_2", base.second),
                         values.get("scheduler", base.scheduler))
        first, second, scheduler = _available(plan, dual)
        switch = values.get("switch_step", round(plan.steps * 0.6)) if dual else plan.steps
        if dual and not 0 < switch < plan.steps:
            switch = round(plan.steps * 0.6)
            warning = "Phasenwechsel außerhalb der Schrittzahl. Es gelten 60 %."
        shift = values.get("shift", _SHIFTS.get(builtin, 1.0))
        data = {
            "Datei": filename, "Modell": family, "Variante": "Turbo" if turbo else "Standard",
            "Erkennung": reason, "Profil": profile, "Sampler": [first, second] if dual else [first],
            "Scheduler": scheduler, "Steps": plan.steps, "CFG": plan.cfg, "Wechsel": switch,
            "Shift (AuraFlow)": round(shift, 5),
            "Architektur": architecture, "Modellschlüssel": key, "Datenbank": sources,
            "Ersterkennung gespeichert": recorded,
        }
        if warning:
            data["Warnung"] = warning
        wanted = (plan.first, plan.second) if dual else (plan.first,)
        missing = [s for s in dict.fromkeys(wanted) if s not in comfy.samplers.KSampler.SAMPLERS]
        if missing:
            data["Fehlende Sampler"] = missing
        if scheduler != plan.scheduler:
            data["Fehlender Scheduler"] = plan.scheduler
        if builtin == "MOSS" and turbo:
            data["Hinweis"] = "Experimentelle Turbo-Startwerte für MOSS. Angaben des Modellautors prüfen."
        if builtin not in database.TYPE_LABELS.values() and "shift" not in values:
            data["Hinweis"] = "Für diesen Modelltyp sind keine AuraFlow-Werte hinterlegt. shift_auraflow frei lassen."
        return first, second, scheduler, plan.steps, plan.cfg, switch, shift, turbo, json.dumps(data, ensure_ascii=False)


class SamplingLoader:
    """Keep the original loader functions and output indexes intact."""

    FUNCTION = "load_with_sampler"

    @staticmethod
    def sampling_inputs():
        return {
            "sampler_mode": (["Aus", *_MODES], {"default": "Aus", "tooltip": "Automatisch aktiviert die zusätzlichen Sampler-Ausgänge. Aus lässt sie inaktiv."}),
            "sampler_profile": (_PROFILES, {"default": _PROFILES[0]}),
            "model_type": _TYPE_INPUT,
        }

    @classmethod
    def IS_CHANGED(cls, sampler_mode="Aus", **kwargs):
        if sampler_mode == "Aus":
            return False
        for field, folder in (("unet_name", "diffusion_models"), ("ckpt_name", "checkpoints")):
            name = kwargs.get(field)
            if isinstance(name, str) and name:
                return database.fingerprint(database.model_key(None, name, folder))
        return database.fingerprint()

    def load_with_sampler(self, sampler_mode="Aus", sampler_profile=_PROFILES[0], model_type="", **inputs):
        if "unet_name" in inputs:
            outputs = self.load_models(**inputs)
            category, name = "diffusion_models", inputs["unet_name"]
        else:
            outputs = self.load_checkpoint(**inputs)
            category, name = "checkpoints", inputs["ckpt_name"]
        if sampler_mode == "Aus":
            # Only consumers of disabled settings are skipped. MODEL, CLIP and VAE remain usable.
            info = json.dumps({"Hinweis": "Sampler-Ausgänge inaktiv. sampler_mode auf Automatisch stellen."})
            extra = (ExecutionBlocker(None),) * (len(OnekoAutoSamplerSettings.RETURN_TYPES) - 1) + (info,)
        else:
            extra = OnekoAutoSamplerSettings().settings(outputs[0], sampler_mode, sampler_profile, name,
                                                        model_type=model_type, category=category)
        return {"result": outputs + extra, "ui": {"oneko_sampling": [extra[-1]]}}


NODE_CLASS_MAPPINGS = {"OnekoAutoSamplerSettings": OnekoAutoSamplerSettings}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoAutoSamplerSettings": "Auto Sampler Settings (Oneko)"}
