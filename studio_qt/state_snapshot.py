"""Read-only project values and a path-copying map for frequent keyed edits."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType


class FrozenList(tuple):
    """Keep list and tuple semantics when replaying a history value."""


@dataclass(frozen=True)
class FrozenRecord:
    record_type: type
    values: tuple


def freeze(value):
    if isinstance(value, (MappingProxyType, FrozenList, FrozenRecord, MapVersion)):
        return value
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return FrozenList(freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(value)
    if is_dataclass(value) and not isinstance(value, type):
        return FrozenRecord(type(value), tuple((field.name, freeze(getattr(value, field.name)))
                                               for field in fields(value) if field.init))
    return value


def thaw(value):
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, FrozenList):
        return [thaw(item) for item in value]
    if isinstance(value, tuple):
        return tuple(thaw(item) for item in value)
    if isinstance(value, frozenset):
        return set(value)
    if isinstance(value, FrozenRecord):
        return value.record_type(**{key: thaw(item) for key, item in value.values})
    return value


def json_value(value):
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


_EMPTY = (None,) * 8
_MISSING = object()
# 30 hash bits, read in three-bit strides. The last bucket also handles collisions.
_HASH_BITS = 30


def _updated(node, key, value, digest, shift=0):
    if shift == _HASH_BITS:
        bucket = dict(node or ())
        if value is _MISSING:
            bucket.pop(key, None)
        else:
            bucket[key] = value
        return MappingProxyType(bucket) if bucket else None
    node = node or _EMPTY
    index = (digest >> shift) & 7
    child = _updated(node[index], key, value, digest, shift + 3)
    result = (*node[:index], child, *node[index + 1:])
    return result if any(part is not None for part in result) else None


def _items(node, shift=0):
    if node is None:
        return
    if shift == _HASH_BITS:
        yield from node.items()
        return
    for child in node:
        yield from _items(child, shift + 3)


@dataclass(frozen=True, eq=False)
class MapVersion(Mapping):
    """Share unchanged branches across versions, even during background writes."""

    root: tuple | None = None
    count: int = 0

    def __getitem__(self, key):
        node = self.root
        digest = hash(key)
        for shift in range(0, _HASH_BITS, 3):
            if node is None:
                raise KeyError(key)
            node = node[(digest >> shift) & 7]
        if node is None:
            raise KeyError(key)
        return node[key]

    def __iter__(self):
        return (key for key, _ in self.items())

    def __len__(self):
        return self.count

    def items(self):
        return _items(self.root)

    def __eq__(self, other):
        if isinstance(other, MapVersion):
            if self.root is other.root:
                return True
            if self.count != other.count:
                return False
        return super().__eq__(other)

    def with_item(self, key, value):
        current = self.get(key, _MISSING)
        if current == value:
            return self
        return MapVersion(_updated(self.root, key, value, hash(key)), self.count + (current is _MISSING))

    def without_item(self, key):
        if key not in self:
            return self
        return MapVersion(_updated(self.root, key, _MISSING, hash(key)), self.count - 1)


class SnapshotDict(dict):
    """Mutable records with an independently immutable, incrementally updated view."""

    def __init__(self, values=(), *, encode=freeze):
        super().__init__()
        self.encode = encode
        self.version = MapVersion()
        self.update(values)

    def __setitem__(self, key, value):
        self.version = self.version.with_item(key, self.encode(value))
        super().__setitem__(key, value)

    def __deepcopy__(self, memo):
        return deepcopy(dict(self), memo)

    def __delitem__(self, key):
        super().__delitem__(key)
        self.version = self.version.without_item(key)

    def pop(self, key, default=_MISSING):
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = self[key]
        del self[key]
        return value

    def clear(self):
        super().clear()
        self.version = MapVersion()

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, values=(), **kwargs):
        items = values.items() if isinstance(values, Mapping) else values
        for key, value in items:
            self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def popitem(self):
        if not self:
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(self))
        return key, self.pop(key)

    def __ior__(self, other):
        self.update(other)
        return self
