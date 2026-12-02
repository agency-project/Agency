"""``--<namespace>.<field>=<value>`` overrides for an agconfig.

The namespace is an agconfig field name (``llm``) or its dataclass name
(``llmconfig``); the field is any public field of that namespace. Values are
coerced to the field's declared type.
"""

from __future__ import annotations

import json
from dataclasses import fields

from ..configs.agconfig import agconfig

_NAMESPACE_BY_CLASS_NAME = {
    namespace_type.__name__: field_name
    for namespace_type, field_name in agconfig._FIELD_BY_NAMESPACE_TYPE.items()
}


class ConfigOverrideError(ValueError):
    pass


def is_override(argument: str) -> bool:
    """Whether *argument* looks like ``--namespace.field=value``."""
    return argument.startswith("--") and "." in argument.split("=", 1)[0] and "=" in argument


def _namespace_name(name: str) -> str:
    known = set(_NAMESPACE_BY_CLASS_NAME.values())
    if name in known:
        return name
    if name in _NAMESPACE_BY_CLASS_NAME:
        return _NAMESPACE_BY_CLASS_NAME[name]
    raise ConfigOverrideError(f"unknown config namespace {name!r}; expected one of {sorted(known)}")


def _coerce(raw: str, annotation: str, label: str):
    text = annotation.replace("'", "").replace('"', "")
    lowered = raw.strip().lower()
    if lowered in ("none", "null") and "None" in text:
        return None
    attempts = []
    if "bool" in text:
        attempts.append(lambda: {"true": True, "false": False}[lowered])
    if "int" in text:
        attempts.append(lambda: int(raw))
    if "float" in text:
        attempts.append(lambda: float(raw))
    if any(word in text for word in ("dict", "list", "tuple")):

        def structured():
            value = json.loads(raw)
            if not isinstance(value, (dict, list)):
                raise ValueError
            return tuple(value) if text.startswith("tuple") and isinstance(value, list) else value

        attempts.append(structured)
    for attempt in attempts:
        try:
            return attempt()
        except (KeyError, ValueError):
            continue
    if "str" in text:
        return raw
    raise ConfigOverrideError(f"{label}: cannot read {raw!r} as {text}")


def apply_override(config: agconfig, assignment: str) -> None:
    """Apply one ``namespace.field=value`` (leading ``--`` allowed)."""
    key, separator, raw = assignment.removeprefix("--").partition("=")
    if not separator:
        raise ConfigOverrideError(f"{assignment!r}: expected namespace.field=value")
    namespace_name, dot, field_name = key.partition(".")
    if not dot or not field_name:
        raise ConfigOverrideError(f"{assignment!r}: expected namespace.field=value")
    namespace = getattr(config, _namespace_name(namespace_name))
    declared = {f.name: f for f in fields(namespace) if not f.name.startswith("_")}
    if field_name not in declared:
        raise ConfigOverrideError(
            f"{type(namespace).__name__} has no field {field_name!r}; "
            f"expected one of {sorted(declared)}"
        )
    annotation = declared[field_name].type
    annotation = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", "")
    setattr(namespace, field_name, _coerce(raw, annotation, key))
