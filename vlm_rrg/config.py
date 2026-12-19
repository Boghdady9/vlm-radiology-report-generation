"""Experiment configuration: loading, explicit overrides and validation.

A null value means "no evidence was found for this setting". Such a value is
never replaced by a default: the run stops until the caller supplies it.
"""

import copy

import yaml

POSITIVE_INT = "a positive integer"
POSITIVE = "a positive number"
NON_NEGATIVE = "a non-negative number"
TEXT = "non-empty text"
BOOL = "true or false"
MODULES = "a list of module names, or 'auto'"

SCHEMA = {
    "model": {"name": TEXT},
    "prompt": {"instruction": TEXT},
    "lora": {
        "r": POSITIVE_INT, "lora_alpha": POSITIVE_INT, "lora_dropout": NON_NEGATIVE,
        "bias": TEXT, "use_rslora": BOOL, "target_modules": MODULES,
    },
    "training": {
        "seed": POSITIVE_INT, "per_device_train_batch_size": POSITIVE_INT,
        "gradient_accumulation_steps": POSITIVE_INT, "num_train_epochs": POSITIVE_INT,
        "warmup_steps": NON_NEGATIVE, "learning_rate": POSITIVE, "weight_decay": NON_NEGATIVE,
        "optim": TEXT, "lr_scheduler_type": TEXT, "logging_steps": POSITIVE_INT,
        "save_strategy": TEXT, "save_total_limit": POSITIVE_INT,
    },
    "decoding": {
        "max_new_tokens": POSITIVE_INT, "temperature": POSITIVE, "min_p": NON_NEGATIVE,
        "use_cache": BOOL,
    },
}
# The prompt system text and model revision are optional: null means "not used"
# and "not recorded", and the run reports the latter.
OPTIONAL = {"model": {"revision"}, "prompt": {"system"}}
DESCRIPTIVE = {"experiment", "provenance", "overrides"}
TRAINING_SECTIONS = ("model", "prompt", "lora", "training")
INFERENCE_SECTIONS = ("model", "prompt", "decoding")


class ConfigError(ValueError):
    """The configuration is malformed or still has unresolved settings."""


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


CHECKS = {
    POSITIVE_INT: lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
    POSITIVE: lambda v: _is_number(v) and v > 0,
    NON_NEGATIVE: lambda v: _is_number(v) and v >= 0,
    TEXT: lambda v: isinstance(v, str) and bool(v.strip()),
    BOOL: lambda v: isinstance(v, bool),
    MODULES: lambda v: v == "auto" or (
        isinstance(v, list) and bool(v) and all(isinstance(m, str) and m for m in v)),
}


def _check_structure(cfg):
    if not isinstance(cfg, dict):
        raise ConfigError("Expected a mapping at the top level")
    unknown = set(cfg) - set(SCHEMA) - DESCRIPTIVE
    if unknown:
        raise ConfigError(f"Unknown sections: {sorted(unknown)}")
    for section, fields in SCHEMA.items():
        values = cfg.get(section)
        if not isinstance(values, dict):
            raise ConfigError(f"Missing section: {section}")
        missing = set(fields) - set(values)
        extra = set(values) - set(fields) - OPTIONAL.get(section, set())
        if missing or extra:
            raise ConfigError(f"{section}: missing {sorted(missing)}, unknown {sorted(extra)}")
        for key, value in values.items():
            kind = fields.get(key, TEXT)
            if value is not None and not CHECKS[kind](value):
                raise ConfigError(f"{section}.{key} must be {kind}, got {value!r}")


def _parse_value(section, key, raw):
    """Keep text settings as typed, so a numeric revision stays text."""
    if SCHEMA[section].get(key, TEXT) == TEXT and raw != "null":
        return raw
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise ConfigError(f"Cannot read the value of {section}.{key}") from error


def _apply_overrides(cfg, overrides):
    updated = copy.deepcopy(cfg)
    applied = dict(updated.get("overrides") or {})
    for item in overrides:
        path, separator, raw = item.partition("=")
        section, dot, key = path.partition(".")
        allowed = set(SCHEMA.get(section, {})) | OPTIONAL.get(section, set())
        if not separator or not dot or key not in allowed:
            raise ConfigError(f"Cannot override {item!r}; use section.key=value")
        value = _parse_value(section, key, raw)
        updated[section] = {**updated[section], key: value}
        applied[path] = value
    return {**updated, "overrides": applied} if applied else updated


def load_config(path, overrides=()):
    """Read a YAML file, check its structure and apply explicit overrides."""
    with open(path, encoding="utf-8") as stream:
        try:
            cfg = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ConfigError(f"{path} is not valid YAML") from error
    _check_structure(cfg)
    updated = _apply_overrides(cfg, overrides)
    _check_structure(updated)
    return updated


def unresolved(cfg, sections):
    """List required settings in these sections that have no recorded value."""
    return [f"{section}.{key}" for section in sections for key in SCHEMA[section]
            if cfg[section][key] is None]


def require_resolved(cfg, sections):
    missing = unresolved(cfg, sections)
    if missing:
        raise ConfigError(
            "No evidence was found for these settings, and no default is assumed: "
            + ", ".join(missing) + ". Supply each one with --set section.key=value.")


def warnings_for(cfg):
    """Describe which settings are not directly evidenced for this experiment."""
    provenance = cfg.get("provenance") or {}
    messages = []
    if provenance.get("inherited"):
        messages.append("Taken from the shared recipe, not confirmed for this run: "
                        + ", ".join(provenance["inherited"]))
    messages.extend(f"Conflicting evidence: {note}" for note in provenance.get("conflicts") or [])
    if cfg["model"].get("revision") is None:
        messages.append("The base model revision was not recorded; the current one will be used")
    if cfg.get("overrides"):
        messages.append(f"Values supplied by the caller: {cfg['overrides']}")
    return messages
