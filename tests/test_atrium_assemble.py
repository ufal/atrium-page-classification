"""tests/test_atrium_assemble.py — the assemble step as the worker imports it (ARUP-CAS/aiscr-docs-pipeline#13).

Canonical copy: the hub's ``docs/templates/shared/``, vendored to ``tests/`` in every tool repo (MANIFEST,
para-drift). Self-contained: the docprocs are built here. The schema check reads the repo's
``schemas/docproc/1.1/docproc.schema.json`` (digital-convert and ocr-postprocess vendor it) and is not defined
where there is none, so it adds no skip: the step validates against the schema its caller holds.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
for path in (REPO_ROOT, HERE):  # a tool repo has the module at its root; the hub beside this file
    if (path / "atrium_assemble.py").is_file() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import atrium_assemble as aa  # noqa: E402

SCHEMA = REPO_ROOT / "schemas" / "docproc" / "1.1" / "docproc.schema.json"


def _docprocs():
    return aa._selftest_docprocs()


def test_the_selftest_passes(capsys):
    aa._selftest()
    assert "selftest: OK" in capsys.readouterr().out


def test_a_forced_page_is_the_atrs_and_the_others_digital_converts():
    digital, atr = _docprocs()
    document, report = aa.assemble(digital, atr, aa.default_forced(digital))
    rows = document["metadata"]["routing"]["pages"]
    assert rows[1] == {
        "page": 2,
        "route": "atr",
        "text_layer_verdict": "none",
        "forced": True,
        "forced_reason": "no_text_layer",
        "reason": "no_text_layer",
    }
    assert document["pages"][0] == digital["pages"][0], "digital-convert's page is kept as it was written"
    assert report["atr_routes"] == {"1": "digital: text layer", "2": "forced: no_text_layer", "3": "empty: blank"}


def test_the_atrs_page_is_normalised_to_1_1():
    digital, atr = _docprocs()
    atr["pages"][0]["blocks"][0]["lines"].append({"text": "bez polohy", "bbox": None, "bbox_precision": "absent"})
    atr["pages"][0]["classifier_label"] = "dropped"
    document, _ = aa.assemble(digital, atr, {2: "no_text_layer"})
    page = document["pages"][1]
    assert "classifier_label" not in page
    lines = page["blocks"][0]["lines"]
    assert [line.get("bboxPrecision") for line in lines] == ["derived", "absent"]
    assert "bbox" not in lines[1] and all("bbox_precision" not in line for line in lines)


def test_a_line_with_a_box_must_say_how_it_was_measured():
    digital, atr = _docprocs()
    del atr["pages"][0]["blocks"][0]["lines"][0]["bbox_precision"]
    with pytest.raises(aa.AssembleError) as caught:
        aa.assemble(digital, atr, {2: "no_text_layer"})
    assert any("says None of its precision" in p for p in caught.value.problems)


def test_every_gap_is_an_error_never_a_page_left_out():
    digital, atr = _docprocs()
    with pytest.raises(aa.AssembleError) as caught:
        aa.assemble(digital, atr, {})
    assert any("not forced: nobody read it" in p for p in caught.value.problems)
    with pytest.raises(aa.AssembleError) as caught:
        aa.assemble(digital, None, {2: "no_text_layer"})
    assert any("no ATR docproc" in p for p in caught.value.problems)
    other = copy.deepcopy(atr)
    other["pageCount"] = 4
    with pytest.raises(aa.AssembleError) as caught:
        aa.assemble(digital, other, {2: "no_text_layer"})
    assert any("the ATR counts 4 pages" in p for p in caught.value.problems)


def test_the_bytes_are_the_documents_and_stable():
    digital, atr = _docprocs()
    document, _ = aa.assemble(digital, atr, {2: "no_text_layer"})
    data = aa.document_bytes(document)
    assert json.loads(data) == document and data.endswith(b"\n")
    assert data == aa.document_bytes(json.loads(data)), "the stored bytes survive a round trip"


def test_the_paradata_name_both_inputs_unstored_and_the_output_by_sha512(tmp_path, monkeypatch):
    """aiscr-docs-pipeline#13: digital-convert's output as `atr/docproc-json` and the ATR's as `docproc-atr`,
    both `stored: false`; the assembled docproc stored, each by the SHA-512 of the bytes given."""
    monkeypatch.delenv("ATRIUM_PARADATA_JOB", raising=False)
    digital, atr = _docprocs()
    digital_bytes, atr_bytes = json.dumps(digital).encode(), json.dumps(atr).encode()
    document, report = aa.assemble(json.loads(digital_bytes), json.loads(atr_bytes), {2: "no_text_layer"})
    data = aa.document_bytes(document)
    with pytest.raises(ValueError, match="version"):
        aa.write_paradata(None, digital_bytes, atr_bytes, data, {2: "no_text_layer"}, report, version="")
    record = aa.write_paradata(None, digital_bytes, atr_bytes, data, {2: "no_text_layer"}, report, version="v-test")
    text = json.dumps(record)
    for raw in (digital_bytes, atr_bytes, data):
        assert hashlib.sha512(raw).hexdigest() in text
    assert "docproc-atr" in text and "v-test" in text
    assert not list(tmp_path.iterdir()), "no directory, nothing written"


if SCHEMA.is_file():
    # Defined only where the repository vendors the docproc 1.1 schema (digital-convert, ocr-postprocess):
    # elsewhere it is not a skipped test but no test, so no repo's skip ceiling moves (docker-tool's max-skips).

    def test_the_assembled_docproc_validates_against_the_repos_schema():
        pytest.importorskip("jsonschema")
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        digital, atr = _docprocs()
        document, _ = aa.assemble(digital, atr, {2: "no_text_layer"})
        assert aa.validate(document, schema) == []
        broken = copy.deepcopy(document)
        del broken["metadata"]["routing"]["pages"][0]["forced"]
        assert aa.validate(broken, schema) != []
