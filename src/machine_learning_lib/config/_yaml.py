"""Read trusted project YAML and retain the origin of every winning value."""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import ValidationError

from ._schema import Recipe, Schema, Template


class ConfigError(ValueError):
    """An invalid project marker, template, or invocation."""


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str) or not key.strip():
                raise ConfigError(
                    f"line {key_node.start_mark.line + 1}: expected a string key, got {key!r}"
                )
            if key in result:
                raise ConfigError(f"line {key_node.start_mark.line + 1}: duplicate key {key!r}")
            result[key] = self.construct_object(value_node, deep=True)
        return result


# Keep unquoted ISO dates in the same form as quoted ones.
_Loader.add_constructor("tag:yaml.org,2002:timestamp", _Loader.construct_scalar)


def read_yaml(path: Path) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
        data = yaml.load(raw, Loader=_Loader)
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a YAML mapping, got {data!r}")
    return data, sha256(raw).hexdigest()


S = TypeVar("S", bound=Schema)


@dataclass
class Document:
    path: Path
    data: dict = field(default_factory=dict)
    sources: dict[str, Path] = field(default_factory=dict)
    parent_digests: dict[Path, str] = field(default_factory=dict)

    def error(self, key: str, value: object, message: str) -> ConfigError:
        prefix = key
        while prefix and prefix not in self.sources:
            prefix = prefix.rpartition(".")[0]
        origin = self.sources.get(prefix, self.path)
        return ConfigError(f"{origin}: {key} = {value!r}: {message}")

    def validate(self, schema: type[S], *, key: str = "") -> S:
        data = self.data
        for part in key.split(".") if key else ():
            data = data.get(part, {})
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise self._invalid(exc.errors()[0], key) from None

    def _invalid(self, issue: dict, prefix: str = "") -> ConfigError:
        key = ".".join(filter(None, (prefix, *map(str, issue["loc"]))))
        value = "<missing>" if issue["type"] == "missing" else issue["input"]
        return self.error(key, value, issue["msg"])

    def check_partial(self) -> None:
        # A partial map can be completed by another parent. List elements
        # cannot, because whole lists are replaced during inheritance.
        try:
            Template.model_validate(self.data)
        except ValidationError as exc:
            for issue in exc.errors():
                if issue["type"] != "missing" or any(isinstance(x, int) for x in issue["loc"]):
                    raise self._invalid(issue) from None

    def merge(self, target: dict, patch: dict, path: Path, prefix: str = "") -> None:
        for name, value in patch.items():
            key = f"{prefix}.{name}" if prefix else name
            old = target.get(name)
            if (
                isinstance(old, dict)
                and isinstance(value, dict)
                and ("name" not in value or "name" not in old or value["name"] == old["name"])
            ):
                # Copy on write so editing one YAML alias leaves its siblings intact.
                target[name] = old.copy()
                self.merge(target[name], value, path, key)
                continue
            if name in target:
                for previous in list(self.sources):
                    if previous.startswith(key + "."):
                        del self.sources[previous]
            target[name] = value
            self._record(key, value, path)

    def _record(self, key: str, value: object, path: Path) -> None:
        self.sources[key] = path
        if isinstance(value, (list, dict)):
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for name, child in items:
                self._record(f"{key}.{name}", child, path)


def load_template(path: Path) -> Document:
    result = Document(path.resolve())
    active = []

    def visit(current: Path) -> None:
        if current in active:
            chain = " -> ".join(map(str, [*active, current]))
            raise ConfigError(f"extends cycle: {chain}")
        if current in result.parent_digests:
            return

        data, digest = read_yaml(current)
        parents = data.pop("extends", [])
        if isinstance(parents, str):
            parents = [parents]
        if not isinstance(parents, list):
            raise ConfigError(f"{current}: extends = {parents!r}: expected a path or list of paths")
        active.append(current)
        for parent in parents:
            if not isinstance(parent, str) or not parent.strip() or Path(parent).is_absolute():
                raise ConfigError(f"{current}: extends = {parent!r}: expected a relative path")
            target = (current.parent / parent).resolve()
            if not target.is_file():
                raise ConfigError(f"{current}: extends = {parent!r}: missing parent {target}")
            visit(target)
        active.pop()
        if current != result.path:
            Document(current, data).check_partial()
            data = {k: v for k, v in data.items() if k in Recipe.model_fields}
            result.parent_digests[current] = digest
        result.merge(result.data, data, current)

    visit(result.path)
    return result
