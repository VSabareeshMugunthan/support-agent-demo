"""Who may read what. The answer is decided here in code, never by the model."""
from __future__ import annotations

from dataclasses import dataclass


def _check(tenant_id, groups) -> None:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    # a plain string or list is rejected: frozenset("hr") would silently mean {"h", "r"}
    if not isinstance(groups, frozenset):
        raise TypeError("groups must be a frozenset of group names")
    if not all(isinstance(g, str) and g.strip() for g in groups):
        raise ValueError("group names must be non-empty strings")


@dataclass(frozen=True)
class Identity:
    """The caller, as verified by the server. Never build this from chat text or tool arguments."""
    user_id: str
    tenant_id: str
    groups: frozenset[str] = frozenset()

    def __post_init__(self):
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        _check(self.tenant_id, self.groups)


@dataclass(frozen=True)
class AccessLabel:
    """Attached to a document and copied to each of its chunks. No groups means nobody can read it."""
    tenant_id: str
    allowed_groups: frozenset[str] = frozenset()

    def __post_init__(self):
        _check(self.tenant_id, self.allowed_groups)


def can_read(identity: Identity | None, label: AccessLabel | None) -> bool:
    """Default deny: True only for the same tenant and at least one shared group."""
    if not isinstance(identity, Identity) or not isinstance(label, AccessLabel):
        return False
    if identity.tenant_id != label.tenant_id:
        return False
    return not identity.groups.isdisjoint(label.allowed_groups)
