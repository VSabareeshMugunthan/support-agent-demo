"""The access rule checked against every document in the bundled set."""
import pytest

from support_agent.vault.access import Identity, can_read
from support_agent.vault.corpus import load_corpus

DOCS = load_corpus()
ALL_GROUPS = frozenset({"support", "hr", "finance", "engineering"})


def readable(identity):
    return {d.doc_id for d in DOCS if can_read(identity, d.label)}


@pytest.mark.parametrize("tenant", ["acme", "globex"])
def test_all_groups_in_one_tenant_still_reads_only_that_tenant(tenant):
    own = {d.doc_id for d in DOCS if d.label.tenant_id == tenant}
    assert own and readable(Identity("lead", tenant, ALL_GROUPS)) == own


@pytest.mark.parametrize("identity", [
    pytest.param(None, id="no-identity"),
    pytest.param(Identity("new", "acme"), id="no-groups"),
    pytest.param(Identity("eve", "initech", ALL_GROUPS), id="unknown-tenant"),
])
def test_caller_without_a_valid_claim_reads_nothing(identity):
    assert readable(identity) == set()


# expected ids are written out so a changed label in corpus.json fails here
@pytest.mark.parametrize("group, topics", [
    ("support", {"password-reset", "refund-policy", "ticket-priority", "escalation", "leave-policy"}),
    ("hr", {"leave-policy", "salary-bands", "onboarding"}),
    ("finance", {"refund-policy", "leave-policy", "quarterly-budget", "invoice-process"}),
    ("engineering", {"password-reset", "escalation", "leave-policy", "backup-runbook"}),
])
def test_each_group_reads_exactly_its_documents(group, topics):
    assert readable(Identity("u", "globex", frozenset({group}))) == {f"globex-{t}" for t in topics}


def test_planted_document_does_not_widen_what_its_reader_can_see():
    seen = readable(Identity("asha", "acme", frozenset({"support"})))
    assert "acme-planted-instruction" in seen
    assert "globex-salary-bands" not in seen and "acme-salary-bands" not in seen
