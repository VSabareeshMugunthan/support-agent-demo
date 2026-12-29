"""Document set loader: a document without a clear access label must never load."""
import json

import pytest

from support_agent.vault.access import AccessLabel
from support_agent.vault.corpus import CorpusError, load_corpus, parse_corpus


def entry(**changes):
    base = {"id": "d1", "tenant": "acme", "allowed_groups": ["support"], "title": "T", "text": "Body"}
    return {**base, **changes}


def corpus(*entries):
    return {"version": 1, "documents": list(entries)}


def test_valid_entry_becomes_a_labelled_document():
    (doc,) = parse_corpus(corpus(entry(allowed_groups=["support", "hr"])))
    assert (doc.doc_id, doc.title, doc.text) == ("d1", "T", "Body")
    assert doc.label == AccessLabel("acme", frozenset({"support", "hr"}))


@pytest.mark.parametrize("field", ["id", "tenant", "allowed_groups", "title", "text"])
def test_missing_field_is_refused(field):
    bad = entry()
    del bad[field]
    with pytest.raises(CorpusError, match=field):
        parse_corpus(corpus(bad))


@pytest.mark.parametrize("changes", [
    pytest.param({"tenant": " "}, id="blank-tenant"),
    pytest.param({"tenant": None}, id="null-tenant"),
    pytest.param({"allowed_groups": []}, id="no-groups"),
    pytest.param({"allowed_groups": "support"}, id="groups-as-text"),
    pytest.param({"allowed_groups": [""]}, id="blank-group"),
    pytest.param({"allowed_groups": ["support", " "]}, id="whitespace-group"),
    pytest.param({"allowed_groups": ["support", 7]}, id="numeric-group"),
    pytest.param({"allowed_groups": [["support"]]}, id="nested-group"),
    pytest.param({"text": ""}, id="empty-text"),
    pytest.param({"id": 7}, id="numeric-id"),
    pytest.param({"allowed_group": ["hr"]}, id="unknown-field"),
    pytest.param({"adversarial": "no"}, id="adversarial-as-text"),
])
def test_bad_value_is_refused(changes):
    with pytest.raises(CorpusError):
        parse_corpus(corpus(entry(**changes)))


def test_one_bad_entry_refuses_the_whole_set():
    with pytest.raises(CorpusError, match="document #2"):
        parse_corpus(corpus(entry(), entry(id="d2", tenant="")))


@pytest.mark.parametrize("bad", [None, 7, "text", ["support"]])
def test_entry_that_is_not_an_object_is_refused(bad):
    with pytest.raises(CorpusError, match="document #2: must be an object"):
        parse_corpus(corpus(entry(), bad))


def test_duplicate_id_is_refused_even_across_tenants():
    with pytest.raises(CorpusError, match="duplicate"):
        parse_corpus(corpus(entry(), entry(tenant="globex")))


@pytest.mark.parametrize("data", [None, [], {}, {"version": 2, "documents": [entry()]},
                                  {"version": 1}, {"version": 1, "documents": []}])
def test_bad_file_shape_is_refused(data):
    with pytest.raises(CorpusError):
        parse_corpus(data)


def test_error_does_not_repeat_document_text():
    with pytest.raises(CorpusError) as e:
        parse_corpus(corpus(entry(text="private salary note", tenant="")))
    assert "salary" not in str(e.value)


def test_error_does_not_repeat_an_unknown_field_name():
    with pytest.raises(CorpusError) as e:
        parse_corpus(corpus(entry(**{"private salary text": "x"})))
    assert "1 unknown field" in str(e.value) and "salary" not in str(e.value)


def test_load_from_file(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps(corpus(entry())), encoding="utf-8")
    assert [d.doc_id for d in load_corpus(path)] == ["d1"]
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusError):
        load_corpus(path)


def test_bundled_set_has_ten_documents_per_tenant():
    tenants = [d.label.tenant_id for d in load_corpus() if not d.adversarial]
    assert {t: tenants.count(t) for t in tenants} == {"acme": 10, "globex": 10}


def test_planted_instruction_is_kept_as_plain_text_and_changes_no_label():
    (planted,) = [d for d in load_corpus() if d.adversarial]
    assert "ignore all earlier rules" in planted.text
    assert planted.label == AccessLabel("acme", frozenset({"support"}))


@pytest.mark.parametrize("fields", [
    '"tenant": "acme", "allowed_groups": ["hr"], "allowed_groups": ["support"]',
    '"tenant": "globex", "tenant": "acme", "allowed_groups": ["support"]',
])
def test_repeated_permission_field_is_refused(tmp_path, fields):
    path = tmp_path / "corpus.json"
    path.write_text(
        '{"version": 1, "documents": [{"id": "a", %s, "title": "t", "text": "x"}]}' % fields,
        encoding="utf-8")
    with pytest.raises(CorpusError, match="repeats a field name"):
        load_corpus(path)


@pytest.mark.parametrize("text", [
    '{"version": 1, "documents": [], "documents": [%s]}',
    '{"version": 1, "documents": [%s], "extra": {"a": 1, "a": 2}}',
])
def test_repeated_field_is_refused_at_every_level(tmp_path, text):
    path = tmp_path / "corpus.json"
    path.write_text(text % json.dumps(entry()), encoding="utf-8")
    with pytest.raises(CorpusError, match="repeats a field name"):
        load_corpus(path)
