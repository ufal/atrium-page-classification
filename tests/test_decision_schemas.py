"""tests/test_decision_schemas.py — the decision-model formats of decisions/ (#58; ufal/atrium-project#83).

Parked during the AMČR pilot: decide_pages.py's question sets and answers. Both schemas are valid
Draft 2020-12; every committed question set and every example answers file passes its schema; the
record keys resolve through the vendored record schema 2.0 (``atrium_document.schema.json``); and the
examples mean what the sets ask.
"""

import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

import decide_pages as dp  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DECISIONS = REPO_ROOT / "decisions"
EXAMPLES = sorted((DECISIONS / "examples").glob("*.answers.json"))


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validator(schema_name):
    schema = _load(DECISIONS / schema_name)
    record = _load(REPO_ROOT / "atrium_document.schema.json")
    registry = referencing.Registry().with_resource(record["$id"], referencing.Resource.from_contents(record))
    return jsonschema.Draft202012Validator(schema, registry=registry)


def _errors(validator, document):
    return [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(document)]


@pytest.mark.parametrize("name", ["question_set.schema.json", "answers.schema.json"])
def test_the_schemas_are_valid_draft_2020_12(name):
    schema = _load(DECISIONS / name)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"https://github.com/ufal/atrium-page-classification/decisions/{name}"


def test_the_committed_sets_are_the_generators_and_nothing_else():
    committed = {p.name for p in DECISIONS.glob("*.v*.json")}
    assert committed == {p.name for p in dp.question_sets()}


@pytest.mark.parametrize("path", sorted(dp.question_sets(), key=str), ids=lambda p: p.name)
def test_every_set_passes_its_schema_and_its_digests_hold(path):
    content = _load(path)
    assert _errors(_validator("question_set.schema.json"), content) == []
    assert path.name == f"{content['name']}.v{content['version']}.json"
    for view in content["views"].values():
        assert view["digest"] == dp.canonical_sha512({"state": view["state"], "questions": view["questions"]})


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_passes_the_answers_schema(path):
    assert _errors(_validator("answers.schema.json"), _load(path)) == []


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_answers_its_sets_questions_and_options(path):
    document = _load(path)
    ref = document["set"]
    content = _load(DECISIONS / f"{ref['name']}.v{ref['version']}.json")
    questions = content["views"][ref["view"]]["questions"]
    for row in document["pages"]:
        assert set(row["answers"]) == set(questions)
        for qid, answer in row["answers"].items():
            question = questions[qid]
            if "p_true" in answer:
                assert question["type"] == "noul"
                continue
            probabilities = answer["probabilities"]
            assert abs(sum(probabilities.values()) - 1) < 1e-3
            if question["type"] == "choice":
                offered = answer.get("offered", list(question["criteria"]))
                assert list(probabilities) == offered and set(offered) <= set(question["criteria"])
                assert answer["choice"] == max(probabilities, key=probabilities.get)
            else:
                assert set(probabilities) == {str(i) for i in range(len(question["criteria"]))}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(model="clef"), "Additional properties"),
        (lambda d: d["pages"][0].update(latency_ms=12), "Additional properties"),
        (lambda d: d["subject"].update(item="pages/atrium-03.png"), "not valid under any of the given schemas"),
        (lambda d: d["pages"][0].update(page_index=0), "less than the minimum"),
    ],
    ids=["run data", "per-request data", "a path", "page 0"],
)
def test_the_answers_schema_refuses_run_data_paths_and_bad_keys(change, message):
    document = _load(DECISIONS / "examples" / "page_category.v1.page.answers.json")
    change(document)
    assert any(message in error for error in _errors(_validator("answers.schema.json"), document))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s.update(source_sha512="a" * 127), "does not match"),
        (lambda s: s.pop("source_filename"), "is a dependency of"),
        (lambda s: s.update(source_filename="in/CTX000000003.pdf"), "does not match"),
    ],
    ids=["a short hash", "a hash without its file's name", "a path"],
)
def test_a_document_subject_takes_the_records_doc_id_and_its_original_by_name_and_sha512(change, message):
    document = _load(DECISIONS / "examples" / "document.page_category.v1.page.answers.json")
    validator = _validator("answers.schema.json")
    assert _errors(validator, document) == []
    change(document["subject"])  # atrium-project#84 decision 2: the file's name next to its SHA-512
    (error,) = validator.iter_errors(document)
    assert any(message in sub.message for sub in error.context)
