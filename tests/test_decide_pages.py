"""tests/test_decide_pages.py — the #58 track-1 experiment CLI (B1–B4, triage), against a fake server.

No model, GPU or network: ``decision_client.FakeSystemOne`` answers on 127.0.0.1, the pages are the
public ``small_data_samples``, and B2's CNN table is synthetic.
"""

import csv
import json
import sys
from pathlib import Path

import pytest

import decide_pages as dp
import decision_client as dc
from model_registry import CATEGORIES

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "small_data_samples"


def _client(fake):
    return dc.DecisionClient(fake.url, "fake-model", timeout_s=20, retries=0)


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ── question sets ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", sorted(dp.question_sets(), key=str), ids=lambda p: p.name)
def test_committed_question_sets_match_the_generator(path):
    expected = dp.render_question_set(dp.question_sets()[path])
    assert path.read_text(encoding="utf-8") == expected, (
        f"{path.name} drifted from decide_pages.py; run `python3 decide_pages.py --write-question-sets`"
    )


def test_the_category_choice_lists_the_registry_in_order_with_definitions():
    criteria = dp.page_questions()["page_category"]["criteria"]
    assert list(criteria) == list(CATEGORIES)
    assert all(criteria.values())


def test_processor_gold_follows_the_hubs_next_step_table():
    routes_of = {label: {r for r, labels in dp.PROCESSOR_GOLD.items() if label in labels} for label in CATEGORIES}
    assert routes_of["TEXT"] == {"ocr", "htr"}
    assert routes_of["TEXT_P"] == routes_of["TEXT_T"] == {"ocr"}
    assert routes_of["TEXT_HW"] == {"htr"}
    assert routes_of["LINE_P"] == routes_of["LINE_T"] == {"tables", "ocr"}
    assert routes_of["LINE_HW"] == {"tables", "htr"}
    assert routes_of["DRAW"] == routes_of["PHOTO"] == {"graphics"}
    assert routes_of["DRAW_L"] == routes_of["PHOTO_L"] == {"graphics", "tables"}
    assert set(dp.PROCESSOR_GOLD) == set(dp.PROCESSORS) == set(dp.PROCESSOR_ELEMENTS)


def test_the_primary_gold_is_one_of_the_processors_the_label_implies():
    assert set(dp.PRIMARY_GOLD) == set(CATEGORIES)
    for label, accepted in dp.PRIMARY_GOLD.items():
        assert accepted and set(accepted) <= {r for r, labels in dp.PROCESSOR_GOLD.items() if label in labels}, label


def test_every_element_feeds_exactly_one_processor_and_the_stamp_goes_with_tables():
    fed = [e for elements in dp.PROCESSOR_ELEMENTS.values() for e in elements]
    assert sorted(fed) == sorted(dp.ELEMENTS)
    assert "has_stamp" in dp.PROCESSOR_ELEMENTS["tables"] and "has_filled_fields" in dp.PROCESSOR_ELEMENTS["tables"]


def test_element_gold_comes_from_the_vocabulary_collections():
    import atrium_vocab

    table = dp.element_gold()
    collections = atrium_vocab.COLLECTIONS["page-category"]
    assert set(table["has_handwriting"]["present"]) == set(collections["handwritten"]["members"])
    assert set(table["has_table_form"]["present"]) == set(collections["tabular"]["members"])
    assert set(table["has_printed_text"]["present"]) == set(collections["printed"]["members"]) | set(
        collections["typed"]["members"]
    )
    # "only …" labels rule an element out; nothing else does, and no label says anything about stamps
    assert table["has_printed_text"]["absent"] == ["TEXT_HW"]
    assert table["has_handwriting"]["absent"] == ["TEXT_P", "TEXT_T"]
    assert table["has_stamp"] == table["has_filled_fields"] == {"present": [], "absent": []}
    for entry in table.values():
        assert not set(entry["present"]) & set(entry["absent"])
    assert dp.gold_of(table, "has_photo", "PHOTO_L") == "1"
    assert dp.gold_of(table, "has_photo", "TEXT_P") == "0"
    assert dp.gold_of(table, "has_photo", "TEXT") == ""  # "minor graphical elements": unknown


def test_the_question_sets_fit_one_request_and_triage_merges_them():
    content, condition = dp.processor_questions(), dp.condition_questions()
    assert len(content) == len(dp.ELEMENTS) + 1 and len(condition) == len(dp.DEFECT_IDS) + 1 + len(dp.SCORES)
    triage = dp.task_questions("triage")
    assert len(triage) == len(content) + len(condition) <= dc.MAX_QUESTIONS
    assert all(condition[qid]["type"] == "score" and len(condition[qid]["criteria"]) == 5 for qid in dp.SCORES)
    assert set(dp.SYNTHETIC_DEFECTS) <= set(dp.DEFECT_IDS)
    assert len(dp.DEFECT_IDS) == len(set(dp.DEFECT_IDS)) == 15


def test_damage_indices_are_aspect_means():
    p = {d: 0.0 for d in dp.DEFECT_IDS}
    p.update(dict.fromkeys(dp.DEFECTS["content"], 1.0))
    indices = dp.damage_indices(p)
    assert indices["content_index"] == 1.0 and indices["paper_index"] == 0.0
    assert indices["damage_index"] == pytest.approx(len(dp.DEFECTS["content"]) / len(dp.DEFECT_IDS), abs=1e-4)


def test_spearman_handles_ties_and_degenerate_input():
    assert dp.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert dp.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert dp.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(0.8944, abs=1e-4)
    assert dp.spearman([1, 1, 1], [1, 2, 3]) is None and dp.spearman([1, 2], [1, 2]) is None


def test_binary_scores_leave_precision_out_without_known_negatives():
    only_positives = dp.binary_scores([(0.9, "1"), (0.2, "1"), (0.8, "")])
    assert only_positives["known"] == 2 and only_positives["recall"] == 0.5 and only_positives["precision"] is None
    mixed = dp.binary_scores([(0.9, "1"), (0.7, "0"), (0.1, "0")])
    assert (mixed["precision"], mixed["recall"], mixed["f1"]) == (0.5, 1.0, pytest.approx(0.6667, abs=1e-4))


# ── inputs ────────────────────────────────────────────────────────────────────────────────────


def test_pages_from_dir_reads_the_label_folders_only():
    pages = dp.pages_from_dir(SAMPLES)
    assert {label for _, label in pages} == set(CATEGORIES)
    assert all(path.parent.name == label for path, label in pages)


def test_sample_per_label_is_bounded_and_reproducible():
    pages = dp.pages_from_dir(SAMPLES)
    first = dp.sample_per_label(pages, 2, seed=7)
    assert first == dp.sample_per_label(pages, 2, seed=7)
    counts = {label: sum(1 for _, lab in first if lab == label) for label in CATEGORIES}
    assert max(counts.values()) <= 2 and min(counts.values()) >= 1


def test_top_n_breaks_ties_by_registry_order():
    probs = dict.fromkeys(CATEGORIES, 0.0)
    probs.update({"TEXT": 0.4, "DRAW": 0.3, "PHOTO": 0.3})
    assert dp.top_n(probs, 3) == ["TEXT", "DRAW", "PHOTO"]


def test_read_cnn_raw_refuses_a_table_without_label_columns(tmp_path):
    bad = tmp_path / "x.csv"
    bad.write_text("FILE,PAGE,CLASS-1\nA,1,TEXT\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        dp.read_cnn_raw(bad)


# ── runs ──────────────────────────────────────────────────────────────────────────────────────

RUN_FIELDS = {
    "model",
    "served_on",
    "status",
    "error",
    "lane",
    "latency_ms",
    "attempts",
    "input_tokens",
    "schema_digest",
}


def _two_pages():
    pages = dp.pages_from_dir(SAMPLES)
    return [next(p for p in pages if p[1] == "PHOTO"), next(p for p in pages if p[1] == "TEXT_P")]


def _answers(out_dir, name):
    path = dp.answers_path(out_dir, name)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _answers_validator():
    import referencing
    from jsonschema import Draft202012Validator

    record = json.loads((REPO_ROOT / "atrium_document.schema.json").read_text(encoding="utf-8"))
    registry = referencing.Registry().with_resource(record["$id"], referencing.Resource.from_contents(record))
    schema = json.loads((REPO_ROOT / "decisions" / "answers.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema, registry=registry)


def _keys(value):
    """Every key of a JSON value, at any depth."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def _assert_clean_answers(documents, name, pages):
    validator = _answers_validator()
    for document, (path, _label) in zip(documents, pages):
        assert list(validator.iter_errors(document)) == []
        assert document["set"] == {"name": name, "version": dp.SET_VERSIONS[name], "view": "page"}
        assert document["subject"]["item"] == path.name and document["subject"]["dataset"] == dp.DATASET_PID
        assert document["subject"]["sha512"] == dp.sha512_file(path)
        assert not _keys(document) & RUN_FIELDS


def test_b1_writes_answers_and_resumes_only_what_is_missing(tmp_path):
    pages = _two_pages()
    with dc.FakeSystemOne() as fake:
        outcome = dp.run(_client(fake), "b1", pages[:1], 128, tmp_path, progress=False)
        assert outcome.answered == 1 and len(fake.requests) == 1
        with pytest.raises(SystemExit):
            dp.run(_client(fake), "b1", pages, 128, tmp_path, progress=False)
        again = dp.run(_client(fake), "b1", pages, 128, tmp_path, resume=True, progress=False)
    assert (again.resumed, again.answered) == (1, 1) and len(fake.requests) == 2
    documents = _answers(tmp_path, "page_category")
    _assert_clean_answers(documents, "page_category", pages)
    assert all(len(request["questions"]["page_category"]["criteria"]) == 11 for request in fake.requests)
    assert all("images" in request for request in fake.requests)
    rows = dp.table_rows("b1", pages, dp.read_answers(tmp_path, "b1"))
    table = _read(dp.write_table(tmp_path, "b1", rows))
    assert list(table[0]) == dp.columns_for("b1")
    assert {"FILE", "PAGE", "TRUE", "CLASS-1"} <= set(table[0])  # what eval_by_document_overlap.py reads
    assert all(r["CLASS-1"] in CATEGORIES for r in table)
    assert all(abs(sum(float(r[f"P_{c}"]) for c in CATEGORIES) - 1) < 0.01 for r in table)


def test_b2_asks_only_unsure_pages_and_only_the_classifiers_top_three(tmp_path):
    pages = _two_pages()
    keys = [dp.page_key(path) for path, _ in pages]
    sure = dict.fromkeys(CATEGORIES, 0.0)
    sure["PHOTO"] = 0.99
    unsure = dict.fromkeys(CATEGORIES, 0.0)
    unsure.update({"TEXT": 0.5, "TEXT_P": 0.3, "TEXT_T": 0.2})
    cnn = {keys[0]: sure, keys[1]: unsure}
    with dc.FakeSystemOne() as fake:
        outcome = dp.run(_client(fake), "b2", pages, 128, tmp_path, cnn_raw=cnn, tau=0.9, progress=False)
    assert (outcome.answered, outcome.not_selected, len(fake.requests)) == (1, 1, 1)
    assert list(fake.requests[0]["questions"]["page_category"]["criteria"]) == ["TEXT", "TEXT_P", "TEXT_T"]
    (document,) = _answers(tmp_path, "page_category")
    _assert_clean_answers([document], "page_category", pages[1:])
    (row,) = document["pages"]
    assert row["selected_by"] == ["below_tau"]
    answer = row["answers"]["page_category"]
    assert answer["offered"] == ["TEXT", "TEXT_P", "TEXT_T"] and list(answer["probabilities"]) == answer["offered"]
    first, second = dp.table_rows("b2", pages, dp.read_answers(tmp_path, "b2"), cnn, 0.9)
    assert first["deferred"] == 0 and first["CLASS-1"] == "PHOTO" and first["options"] == ""
    assert second["deferred"] == 1 and second["options"] == "TEXT|TEXT_P|TEXT_T"
    assert second["CLASS-1"] in ("TEXT", "TEXT_P", "TEXT_T")


def test_b2_a_failed_request_writes_nothing_and_is_reported(tmp_path):
    pages = _two_pages()[1:]
    probs = dict.fromkeys(CATEGORIES, 0.0)
    probs.update({"TEXT": 0.5, "TEXT_P": 0.5})
    cnn = {dp.page_key(pages[0][0]): probs}
    with dc.FakeSystemOne(lambda r: (500, {"error": "down"})) as fake:
        outcome = dp.run(_client(fake), "b2", pages, 128, tmp_path, cnn_raw=cnn, tau=0.9, progress=False)
    assert outcome.answered == 0 and [p for p, _ in outcome.failed] == [pages[0][0]]
    assert outcome.failed[0][1].startswith("error") and outcome.statuses == {"error": 1}
    assert _answers(tmp_path, "page_category") == []
    assert dp.table_rows("b2", pages, dp.read_answers(tmp_path, "b2"), cnn, 0.9) == []


def test_b2_a_page_without_a_classifier_row_fails_without_a_request(tmp_path):
    with dc.FakeSystemOne() as fake:
        outcome = dp.run(_client(fake), "b2", _two_pages()[:1], 128, tmp_path, cnn_raw={}, tau=0.9, progress=False)
    assert not fake.requests and outcome.failed[0][1] == "no row in the classifier's table"


def test_b3_answers_the_elements_and_the_primary_processor_and_the_table_adds_the_gold(tmp_path):
    pages = _two_pages()
    with dc.FakeSystemOne() as fake:
        dp.run(_client(fake), "b3", pages, 128, tmp_path, progress=False)
    assert set(fake.requests[0]["questions"]) == set(dp.processor_questions())
    documents = _answers(tmp_path, "page_processors")
    _assert_clean_answers(documents, "page_processors", pages)
    assert set(documents[0]["pages"][0]["answers"]) == set(dp.processor_questions())
    photo, text = dp.table_rows("b3", pages, dp.read_answers(tmp_path, "b3"))
    assert photo["GOLD_processor_graphics"] == 1 and photo["GOLD_processor_ocr"] == 0
    assert text["GOLD_processor_ocr"] == 1 and text["GOLD_processor_tables"] == 0
    assert photo["GOLD_has_photo"] == "1" and text["GOLD_has_photo"] == "0" and text["GOLD_has_stamp"] == ""
    assert photo["GOLD_primary"] == "graphics" and text["GOLD_primary"] == "ocr"
    for row in (photo, text):
        for processor, elements in dp.PROCESSOR_ELEMENTS.items():
            assert row[f"P_processor_{processor}"] == pytest.approx(max(float(row[f"P_{e}"]) for e in elements))
        assert row["primary_processor"] in dp.PROCESSORS
    entry = dp.summarise("b3", [photo, text])["processors"]
    assert set(entry["processors"]) == set(dp.PROCESSORS) and set(entry["elements"]) == set(dp.ELEMENTS)
    assert entry["elements"]["has_stamp"]["known"] == 0


def test_b4_answers_the_defects_orientation_and_scores_and_the_table_adds_the_indices(tmp_path):
    pages = _two_pages()[:1]
    with dc.FakeSystemOne() as fake:
        dp.run(_client(fake), "b4", pages, 128, tmp_path, progress=False)
    assert set(fake.requests[0]["questions"]) == set(dp.condition_questions())
    documents = _answers(tmp_path, "page_condition")
    _assert_clean_answers(documents, "page_condition", pages)
    answers = documents[0]["pages"][0]["answers"]
    assert all(0 <= answers[q]["score"] <= dp.SCORE_MAX for q in dp.SCORES)
    assert set(answers["paper_condition"]["probabilities"]) == {"0", "1", "2", "3", "4"}
    (row,) = dp.table_rows("b4", pages, dp.read_answers(tmp_path, "b4"))
    assert all(0 <= float(row[f"P_{d}"]) <= 1 for d in dp.DEFECT_IDS)
    assert row["orientation"] in dp.ORIENTATIONS
    assert float(row["damage_score"]) == pytest.approx(float(row["E_overall_damage"]) / dp.SCORE_MAX, abs=1e-4)
    assert float(row["damage_index"]) == pytest.approx(
        sum(float(row[f"P_{d}"]) for d in dp.DEFECT_IDS) / len(dp.DEFECT_IDS), abs=1e-3
    )


def test_triage_asks_both_sets_in_one_request_and_writes_both_answers_files(tmp_path):
    pages = _two_pages()
    with dc.FakeSystemOne() as fake:
        dp.run(_client(fake), "triage", pages, 128, tmp_path, progress=False)
    assert len(fake.requests) == 2
    assert set(fake.requests[0]["questions"]) == set(dp.task_questions("triage"))
    _assert_clean_answers(_answers(tmp_path, "page_processors"), "page_processors", pages)
    _assert_clean_answers(_answers(tmp_path, "page_condition"), "page_condition", pages)
    rows = dp.table_rows("triage", pages, dp.read_answers(tmp_path, "triage"))
    assert all(r["primary_processor"] and r["orientation"] and r["damage_score"] != "" for r in rows)


def test_a_failed_triage_request_leaves_no_answers(tmp_path):
    pages = _two_pages()[:1]
    with dc.FakeSystemOne(lambda r: (500, {"error": "down"})) as fake:
        outcome = dp.run(_client(fake), "triage", pages, 128, tmp_path, progress=False)
    assert outcome.failed and outcome.answered == 0
    assert _answers(tmp_path, "page_processors") == _answers(tmp_path, "page_condition") == []


def _degraded(tmp_path, defects="skewed,rotated_text", levels="1,3"):
    sys.path.insert(0, str(REPO_ROOT / "data_scripts"))
    import degrade_pages

    stage = tmp_path / "stage"
    for path, label in _two_pages():
        (stage / label).mkdir(parents=True, exist_ok=True)
        (stage / label / path.name).write_bytes(path.read_bytes())
    out = tmp_path / "degraded"
    assert degrade_pages.main(["--dir", str(stage), "--out", str(out), "--defects", defects, "--levels", levels]) == 0
    return out / "degradations.csv"


def test_b4_reads_a_degradation_manifest_and_pairs_copies_with_originals(tmp_path):
    manifest = _degraded(tmp_path)
    pages, variants = dp.read_degradations(manifest)
    assert len(pages) == 2 * (1 + 2 + 3)  # original, skewed at 2 levels, 3 orientations
    out = tmp_path / "run"
    with dc.FakeSystemOne() as fake:
        dp.run(_client(fake), "b4", pages, 128, out, dataset=dp.SYNTHETIC_DATASET, progress=False)
    documents = _answers(out, "page_condition")
    assert {d["subject"]["dataset"] for d in documents} == {dp.SYNTHETIC_DATASET}
    assert len({d["subject"]["item"] for d in documents}) == len(pages)  # every copy is its own item
    rows = dp.table_rows("b4", pages, dp.read_answers(out, "b4"), variants=variants)
    originals = [r for r in rows if r["VARIANT"] == "original"]
    assert len(originals) == 2 and {r["LEVEL"] for r in originals} == {"0"}
    # a copy keeps its source's FILE and PAGE, so it pairs with the original
    by_source = {}
    for r in rows:
        by_source.setdefault(r["SOURCE"], set()).add((r["FILE"], r["PAGE"]))
    assert all(len(keys) == 1 for keys in by_source.values())
    assert {r["GOLD_orientation"] for r in rows if r["VARIANT"] == "rotated_text"} == {"cw90", "upside_down", "ccw90"}
    condition = dp.summarise("b4", rows)["condition"]
    assert set(condition["injected"]) == {"skewed", "rotated_text"}
    assert condition["injected"]["skewed"]["paired"] == 4 and condition["injected"]["rotated_text"]["paired"] == 6
    assert condition["orientation_pages"] == 6  # the TEXT_P page and its five copies; PHOTO is not judged


def test_main_refuses_per_label_sampling_of_a_manifest(tmp_path):
    manifest = _degraded(tmp_path, defects="blurred", levels="1")
    with pytest.raises(SystemExit):
        dp.main(
            ["--task", "b4", "--degradations", str(manifest), "--per-label", "1", "--url", "http://x", "--model", "m"]
        )
    with pytest.raises(SystemExit):
        dp.main(["--task", "b1", "--degradations", str(manifest), "--url", "http://x", "--model", "m"])


def test_summarise_counts_fixed_and_broken_pages():
    rows = [
        {"TRUE": "TEXT", "CNN_CLASS": "TEXT_T", "CLASS-1": "TEXT", "deferred": "1"},  # fixed
        {"TRUE": "TEXT", "CNN_CLASS": "TEXT", "CLASS-1": "TEXT_P", "deferred": "1"},  # broken
        {"TRUE": "DRAW", "CNN_CLASS": "DRAW", "CLASS-1": "DRAW", "deferred": "0"},
    ]
    entry = dp.summarise("b2", rows)
    assert (entry["deferred"], entry["fixed"], entry["broken"]) == (2, 1, 1)
    assert entry["cnn_top1"] == pytest.approx(2 / 3, abs=1e-4) and entry["top1"] == pytest.approx(2 / 3, abs=1e-4)
    assert entry["mcnemar_p"] == 1.0


def _main(fake, out_dir, *extra):
    return dp.main(
        ["--task", "b1", "--dir", str(SAMPLES), "--per-label", "1", "--max-side", "128"]
        + ["--url", fake.url, "--model", "fake-model", "--model-revision", "test", "--out-dir", str(out_dir), *extra]
    )


def test_main_end_to_end_writes_answers_table_summary_and_paradata(tmp_path):
    out = tmp_path / "run"
    with dc.FakeSystemOne() as fake:
        assert _main(fake, out) == 0
    assert len(_answers(out, "page_category")) == len(CATEGORIES)
    assert len(_read(out / dp.TABLE_NAME)) == len(CATEGORIES)
    summary = json.loads((out / dp.SUMMARY_NAME).read_text(encoding="utf-8"))
    assert summary["this_run"]["statuses"] == {"ok": len(CATEGORIES)} and summary["max_side"] == 128
    (record_path,) = (out / "paradata").glob("*.json")
    text = record_path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert fake.url not in text and fake.url not in json.dumps(summary)  # the server by kind, never its URL
    assert "sha256" not in text
    assert record["config"] == {
        "mode": "decide_b1",
        "decision_model": "fake-model",
        "decision_revision": "test",
        "image_style": "data_uri",
        "max_side": 128,
    }  # only what shaped the answers (atrium-project#84 decision 1)
    assert summary["this_run"]["served_on"] == "local"  # where it ran: this run's fact, not a setting
    (note,) = record["limits"]  # the per-label draw is explicit sampling (atrium-project#84 §4)
    drawn_out = len(dp.pages_from_dir(SAMPLES)) - len(CATEGORIES)
    assert (note["limit"], note["value"], note["effect"], note["count"]) == ("per_label", 1, "sampled", drawn_out)
    params = record["parameters"]
    assert params["sets"] == [{"name": "page_category", "version": 1, "view": "page"}]
    assert params["selection"]["rule"] == "per_label" and params["dataset"] == dp.DATASET_PID
    inputs = {entry["name"]: entry for entry in record["inputs"]}
    assert "page_category.v1.json" in inputs and all(len(e["sha512"]) == 128 for e in record["inputs"])
    assert len(record["inputs"]) == 1 + len(CATEGORIES)
    outputs = {entry["name"] for entry in record["outputs"]}
    assert outputs == {"page_category.v1.page.answers.jsonl", dp.TABLE_NAME, dp.SUMMARY_NAME}
    assert all(entry["stored"] is False for entry in record["inputs"] + record["outputs"])
    assert any(c["name"] == "decision_model" for c in record["components"])


def test_main_exits_1_when_a_page_fails_and_names_it_in_the_paradata(tmp_path):
    out = tmp_path / "run"
    with dc.FakeSystemOne(lambda r: (500, {"error": "down"})) as fake:
        assert _main(fake, out, "--limit", "1") == 1
    (record_path,) = (out / "paradata").glob("*.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert len(record["skipped_files_detail"]) == 1 and record["skipped_files_detail"][0]["reason"].startswith("error")
    assert _answers(out, "page_category") == []


def test_served_on_names_the_server_without_its_url():
    assert dp.served_on("http://127.0.0.1:30000") == "local"
    assert dp.served_on("http://decide.example:8000") == "other"
    assert dp.served_on("http://decide.example:8000", "ufal-endpoint") == "ufal-endpoint"


def test_main_refuses_an_unconfigured_server(monkeypatch):
    monkeypatch.delenv("DECISION_MODEL_URL", raising=False)
    with pytest.raises(SystemExit):
        dp.main(["--task", "b1", "--dir", str(SAMPLES), "--url", "", "--model", "m"])


@pytest.mark.parametrize(
    "thresholds, message",
    [
        (["--accept-at", "0.9"], "--accept-at and --review-below go together"),
        (["--accept-at", "1.5", "--review-below", "0.5"], "--accept-at 1.5 is outside [0, 1]"),
        (["--accept-at", "0.9", "--review-below", "-0.1"], "--review-below -0.1 is outside [0, 1]"),
        (["--accept-at", "nan", "--review-below", "0.5"], "--accept-at nan is outside [0, 1]"),
        (["--accept-at", "0.5", "--review-below", "0.8"], "--review-below (0.8) must not exceed --accept-at (0.5)"),
    ],
)
def test_main_refuses_lane_thresholds_before_any_request(thresholds, message, capsys, tmp_path):
    # A usage error at the start, before a page is read: the URL is unreachable, so a run past the
    # check would fail its one page and exit 1, never raise SystemExit.
    with pytest.raises(SystemExit) as excinfo:
        dp.main(
            ["--task", "b1", "--dir", str(SAMPLES), "--per-label", "1", "--limit", "1", "--retries", "0"]
            + ["--url", "http://127.0.0.1:9", "--model", "m", "--out-dir", str(tmp_path / "run"), *thresholds]
        )
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_main_accepts_lane_thresholds_on_the_bounds(tmp_path):
    out = tmp_path / "run"
    with dc.FakeSystemOne() as fake:
        assert _main(fake, out, "--limit", "1", "--accept-at", "1", "--review-below", "0") == 0
    (row,) = _read(out / dp.TABLE_NAME)
    assert row["lane"] in ("accept", "escalate")  # nothing is below 0
    (record_path,) = (out / "paradata").glob("*.json")
    assert json.loads(record_path.read_text(encoding="utf-8"))["parameters"]["lanes"] == {
        "accept_at": 1.0,
        "review_below": 0.0,
    }


def test_main_limit_asks_only_the_first_pages(tmp_path):
    out = tmp_path / "run"
    with dc.FakeSystemOne() as fake:
        assert _main(fake, out, "--limit", "3") == 0
        assert len(fake.requests) == 3
    assert len(_answers(out, "page_category")) == 3
