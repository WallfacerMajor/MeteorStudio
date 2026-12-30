"""Transactional cache for source-only same-screen image layers."""
from __future__ import annotations


_SECTIONS = ("selected", "suppressed", "native")
_INACTIVE_BYTES = 384 * 1024 ** 2


class SourceLayerCache:
    def __init__(self, target, source, *, inactive_bytes=_INACTIVE_BYTES):
        self.target = target
        self.source = source
        self.inactive_bytes = inactive_bytes
        previous = target if target is not None and target.get("source") == source else {}
        self.data = {section: dict(previous.get(section, {})) for section in _SECTIONS}
        self.keys = dict(previous.get("keys", {}))
        self.order = dict.fromkeys(previous.get("order", ()))
        self.active = set()
        self.stats = {name: 0 for name in ("reused_tracks", "extracted_tracks", "suppression_frames",
                                          "decoded_frames", "native_frames")}

    def touch(self, section, index, key):
        identity = section, index
        if self.keys.get(identity) != key:
            self.data[section].pop(index, None)
            self.keys[identity] = key
        self.active.add(identity)
        self.order.pop(identity, None)
        self.order[identity] = None

    @staticmethod
    def _size(section, value):
        if section == "native":
            return sum(layer.residual.nbytes for layer in value.values() if layer is not None)
        clip = value[2] if section == "suppressed" else value
        return (sum(layer.residual.nbytes for layer in clip.layers) +
                sum(layer.residual.nbytes for layer in clip.margin_layers or ()))

    def commit(self):
        if self.target is None:
            return
        inactive = {}
        for identity in self.order:
            section, index = identity
            if identity not in self.active and index in self.data[section]:
                inactive[identity] = self._size(section, self.data[section][index])
        used = sum(inactive.values())
        for identity, size in inactive.items():
            if used <= self.inactive_bytes:
                break
            section, index = identity
            self.data[section].pop(index)
            used -= size
        # Active layers are already needed by the playback plan. Bound only
        # the extra pixels retained from historical selections.
        order = tuple(identity for identity in self.order if identity[1] in self.data[identity[0]])
        self.target.update(self.data, source=self.source,
                           keys={identity: self.keys[identity] for identity in order},
                           order=order, stats=self.stats.copy())
