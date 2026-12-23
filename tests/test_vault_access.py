"""Access rule for VaultRAG documents: everything is denied unless explicitly allowed."""
from dataclasses import FrozenInstanceError

import pytest

from support_agent.vault.access import AccessLabel, Identity, can_read

ASHA = Identity("asha", "acme", frozenset({"support"}))


def test_same_tenant_and_shared_group_is_allowed():
    assert can_read(ASHA, AccessLabel("acme", frozenset({"support", "hr"}))) is True


@pytest.mark.parametrize("identity, label", [
    pytest.param(ASHA, AccessLabel("globex", frozenset({"support"})), id="other-tenant-same-group-name"),
    pytest.param(ASHA, AccessLabel("acme", frozenset({"hr"})), id="group-not-held"),
    pytest.param(ASHA, AccessLabel("acme"), id="document-with-no-groups"),
    pytest.param(Identity("ben", "acme"), AccessLabel("acme", frozenset({"support"})), id="user-with-no-groups"),
    pytest.param(Identity("ben", "acme"), AccessLabel("acme"), id="no-groups-on-either-side"),
    pytest.param(ASHA, AccessLabel("ACME", frozenset({"support"})), id="tenant-is-case-sensitive"),
    pytest.param(None, AccessLabel("acme", frozenset({"support"})), id="missing-identity"),
    pytest.param(ASHA, None, id="missing-label"),
    pytest.param({"tenant_id": "acme", "groups": {"support"}},
                 AccessLabel("acme", frozenset({"support"})), id="unverified-dict-as-identity"),
])
def test_everything_else_is_denied(identity, label):
    assert can_read(identity, label) is False


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_blank_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        Identity(bad, "acme")
    with pytest.raises(ValueError):
        Identity("asha", bad)
    with pytest.raises(ValueError):
        AccessLabel(bad)


@pytest.mark.parametrize("bad", ["hr", ["hr"], {"hr"}, None])
def test_groups_must_be_a_frozenset(bad):
    with pytest.raises(TypeError):
        Identity("asha", "acme", bad)
    with pytest.raises(TypeError):
        AccessLabel("acme", bad)


def test_blank_group_name_is_rejected():
    with pytest.raises(ValueError):
        AccessLabel("acme", frozenset({""}))


def test_identity_cannot_be_changed_after_creation():
    with pytest.raises(FrozenInstanceError):
        ASHA.tenant_id = "globex"
