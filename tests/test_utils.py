"""
tests/test_utils.py
===================
Unit tests for utils.py – pure-Python utility functions.

Scope
-----
* directory_scraper  – filesystem traversal
* doc_id_and_page    – canonical doc_id + page split for a per-page image filename
* dataframe_results  – prediction → DataFrame conversion (top-1 and top-N)

No GPU, no trained model, and no network access required.
"""

from pathlib import Path

import pytest

from atrium_document import canonical_doc_id

# Project root is already on sys.path via conftest.py
from utils import dataframe_results, directory_scraper, doc_id_and_page

# ── shared fixture data ──────────────────────────────────────────────────────
ALL_CATEGORIES = [
    "DRAW",
    "DRAW_L",
    "LINE_HW",
    "LINE_P",
    "LINE_T",
    "PHOTO",
    "PHOTO_L",
    "TEXT",
    "TEXT_HW",
    "TEXT_P",
    "TEXT_T",
]


# ════════════════════════════════════════════════════════════════════════════
# directory_scraper
# ════════════════════════════════════════════════════════════════════════════
class TestDirectoryScraper:
    """directory_scraper(folder_path, file_format, file_list) should
    recursively collect all files matching file_format."""

    def test_counts_matching_files_in_flat_directory(self, tmp_path):
        (tmp_path / "a.png").touch()
        (tmp_path / "b.png").touch()
        (tmp_path / "c.jpg").touch()  # different extension – must be excluded
        result = directory_scraper(tmp_path, "png")
        assert len(result) == 2

    def test_returns_empty_list_when_no_format_match(self, tmp_path):
        (tmp_path / "a.jpg").touch()
        result = directory_scraper(tmp_path, "png")
        assert result == []

    def test_recurses_into_nested_subdirectories(self, tmp_path):
        sub = tmp_path / "subdir"
        sub.mkdir()
        (tmp_path / "top.png").touch()
        (sub / "nested.png").touch()
        result = directory_scraper(tmp_path, "png")
        assert len(result) == 2

    def test_accumulates_into_caller_supplied_list(self, tmp_path):
        (tmp_path / "new.png").touch()
        seed = ["pre_existing.png"]
        result = directory_scraper(tmp_path, "png", file_list=seed)
        assert len(result) == 2
        assert "pre_existing.png" in result

    def test_independent_calls_do_not_share_state(self, tmp_path):
        """Each call with file_list=None must start with a fresh list
        (guards against the mutable-default-argument anti-pattern)."""
        (tmp_path / "x.png").touch()
        r1 = directory_scraper(tmp_path, "png")
        r2 = directory_scraper(tmp_path, "png")
        assert len(r1) == 1
        assert len(r2) == 1


# ════════════════════════════════════════════════════════════════════════════
# doc_id_and_page  (atrium-project#10, D3)
# ════════════════════════════════════════════════════════════════════════════
class TestDocIdAndPage:
    """`doc_id_and_page()` composes `canonical_doc_id()` with this repo's page-suffix split.

    page-classification is the documented exception to "call canonical_doc_id() and nothing
    else": its inputs are per-page IMAGES, and KNOWN_PIPELINE_SUFFIXES lists no image
    extension, so the hub function cannot do the page split. These tests pin the composition
    — that a multi-dot image name now resolves to the SAME doc_id every other stage of the
    pipeline computes for the same document, which is what D3 found broken, while the
    page-split behaviour the repo depends on is unchanged.
    """

    @pytest.mark.parametrize(
        "sibling_name",
        [
            "CTX01.alto.xml",  # alto-postprocess
            "CTX01.teitok.xml",  # nlp-enrich / translator
            "CTX01.udpipe.conllu",  # nlp-enrich (longest-suffix-first ordering)
            "CTX01.document.json",  # the record itself
        ],
    )
    def test_multi_dot_image_agrees_with_the_rest_of_the_pipeline(self, sibling_name):
        """The bug D3 describes: `CTX01.scan_0007.png` used to yield doc_id `CTX01.scan`,
        so this tool's page_categories were written under a key no other stage ever reads."""
        doc_id, page = doc_id_and_page("CTX01.scan_0007.png")
        assert doc_id == canonical_doc_id(sibling_name) == "CTX01"
        assert page == 7

    def test_doc_id_is_the_canonical_id_of_the_page_stripped_name(self):
        """The whole composition, stated as one invariant: strip the page label (the only
        thing pc adds), then hand the rest to `canonical_doc_id()` verbatim. Nothing about
        the hub rule is reinterpreted here — `report.2021_003.png` resolves to `report`
        because "everything before the first dot" is what the hub does with an unknown
        suffix, and disagreeing with that is precisely the fork D3 is about."""
        assert doc_id_and_page("report.2021_003.png")[0] == canonical_doc_id("report.2021")
        assert doc_id_and_page("CTX01.scan_0007.png")[0] == canonical_doc_id("CTX01.scan")

    def test_single_dot_names_are_untouched(self):
        """The composition must not change what a correct derivation already produced."""
        assert doc_id_and_page("CTX193200994-24.png") == ("CTX193200994", 24)
        assert doc_id_and_page("report_012.tif") == ("report", 12)

    def test_page_label_is_split_before_canonicalisation(self):
        """Order is load-bearing. Canonical-first on `CTX01.scan_0007.png` returns `CTX01`
        with the page label already swallowed, collapsing every page of a multi-dot document
        onto page 1 — trading a doc_id fork for a worse page collision."""
        pages = {doc_id_and_page(f"CTX01.scan_{n:04d}.png")[1] for n in (1, 7, 42)}
        assert pages == {1, 7, 42}

    def test_no_page_label_returns_none_for_the_caller_to_decide(self):
        assert doc_id_and_page("coverpage.png") == ("coverpage", None)

    def test_full_path_uses_the_basename_only(self):
        assert doc_id_and_page("/data/input/sub dir/CTX01.scan_0007.png") == ("CTX01", 7)

    def test_batch_path_derives_identity_through_the_same_helper(self):
        """The -d batch path (dataframe_results) and the -f single-file path in run.py must
        agree, since both write into the same `<doc_id>.document.json`. run.py normalises the
        page to `str(page or 1)`; `dataframe_results` keeps the int, and the adapter
        stringifies — so both land on the same pages[] key."""
        df, _ = dataframe_results(["CTX01.scan_0007.png"], [0], ALL_CATEGORIES, top_N=1)
        doc_id, page = doc_id_and_page("CTX01.scan_0007.png")
        assert df.iloc[0]["FILE"] == doc_id
        assert str(df.iloc[0]["PAGE"]) == str(page if page is not None else 1)

    def test_page_suffix_regex_has_exactly_one_copy(self):
        """D3's other half: run.py and utils.py each carried their OWN copy of this regex.
        Two independent copies of one expression is the same drift risk that produced the
        eleven hand-rolled doc_id derivations in the first place, so the de-duplication is
        part of the fix and is worth pinning.

        Scoped to the modules that derive a doc_id for the DOCUMENT RECORD.
        the dataset-hygiene script on the `research` branch has its own `parse_stem()` —
        it never touches a document record, so it is deliberately out of scope here.
        """
        root = Path(__file__).parent.parent
        record_modules = [root / "run.py", root / "utils.py", root / "atrium_document_adapter.py"]
        record_modules += sorted((root / "service").glob("*.py"))

        carriers = [p.name for p in record_modules if r"[-_](\d+)$" in p.read_text(encoding="utf-8")]
        assert carriers == ["utils.py"], f"page-suffix regex duplicated in {carriers}"

    def test_run_py_routes_the_single_file_path_through_the_helper(self):
        """Companion to the above: proof the surviving copy is the one run.py uses. run.py
        imports it inside main() (heavy imports are deferred there), so this reads the source
        rather than the module namespace."""
        source = (Path(__file__).parent.parent / "run.py").read_text(encoding="utf-8")
        assert "doc_id_and_page" in source


# ════════════════════════════════════════════════════════════════════════════
# dataframe_results – top_N == 1
# ════════════════════════════════════════════════════════════════════════════
class TestDataframeResultsTop1:
    """When top_N=1, predictions are plain class indices (int).
    SCORE-1 is preserved; a CATEGORY alias column is added."""

    def test_required_columns_present(self):
        df, _ = dataframe_results(["doc-001.png"], [0], ALL_CATEGORIES, top_N=1)
        for col in ("FILE", "PAGE", "CLASS-1", "SCORE-1", "CATEGORY"):
            assert col in df.columns, f"expected column '{col}' not found"

    def test_score_column_present_for_top1(self):
        df, _ = dataframe_results(["doc-001.png"], [0], ALL_CATEGORIES, top_N=1)
        assert "SCORE-1" in df.columns

    def test_category_alias_equals_class1(self):
        df, _ = dataframe_results(["doc-001.png"], [3], ALL_CATEGORIES, top_N=1)
        assert df.iloc[0]["CLASS-1"] == ALL_CATEGORIES[3]
        assert df.iloc[0]["CATEGORY"] == ALL_CATEGORIES[3]

    def test_page_number_parsed_from_hyphen_separator(self):
        df, _ = dataframe_results(["CTX193200994-24.png"], [0], ALL_CATEGORIES, top_N=1)
        assert df.iloc[0]["PAGE"] == 24
        assert df.iloc[0]["FILE"] == "CTX193200994"

    def test_page_number_parsed_from_underscore_separator(self):
        df, _ = dataframe_results(["report_012.png"], [0], ALL_CATEGORIES, top_N=1)
        assert df.iloc[0]["PAGE"] == 12
        assert df.iloc[0]["FILE"] == "report"

    def test_page_number_parsed_from_compound_name(self):
        """Greedy regex: last separator wins – 'report_2021_003' → FILE='report_2021', PAGE=3."""
        df, _ = dataframe_results(["report_2021_003.png"], [0], ALL_CATEGORIES, top_N=1)
        assert df.iloc[0]["PAGE"] == 3
        assert df.iloc[0]["FILE"] == "report_2021"

    def test_page_number_fallback_when_no_suffix(self):
        with pytest.warns(UserWarning, match="Ambiguous filename without page suffix"):
            df, _ = dataframe_results(["coverpage.png"], [0], ALL_CATEGORIES, top_N=1)
        assert df.iloc[0]["PAGE"] == 1
        assert df.iloc[0]["FILE"] == "coverpage"

    def test_row_count_matches_number_of_images(self):
        images = ["a-1.png", "b-2.png", "c-3.png"]
        df, _ = dataframe_results(images, [0, 1, 2], ALL_CATEGORIES, top_N=1)
        assert len(df) == 3

    def test_raw_dataframe_is_none_when_not_requested(self):
        _, rawdf = dataframe_results(["a-1.png"], [0], ALL_CATEGORIES, top_N=1)
        assert rawdf is None


# ════════════════════════════════════════════════════════════════════════════
# dataframe_results – top_N > 1
# ════════════════════════════════════════════════════════════════════════════
class TestDataframeResultsTopN:
    """When top_N > 1, predictions are list[tuple[int, float]]."""

    def test_column_names_for_top3(self):
        preds = [[(0, 0.80), (1, 0.15), (2, 0.05)]]
        df, _ = dataframe_results(["doc-001.png"], preds, ALL_CATEGORIES, top_N=3)
        for n in range(1, 4):
            assert f"CLASS-{n}" in df.columns
            assert f"SCORE-{n}" in df.columns

    def test_scores_stored_rounded_to_3dp(self):
        preds = [[(0, 0.8123456), (1, 0.1876544)]]
        df, _ = dataframe_results(["doc-001.png"], preds, ALL_CATEGORIES, top_N=2)
        assert df.iloc[0]["SCORE-1"] == pytest.approx(0.812, abs=1e-3)
        assert df.iloc[0]["SCORE-2"] == pytest.approx(0.188, abs=1e-3)

    def test_class_labels_mapped_from_indices(self):
        # index 5 → "PHOTO", index 0 → "DRAW"
        preds = [[(5, 0.9), (0, 0.1)]]
        df, _ = dataframe_results(["doc-001.png"], preds, ALL_CATEGORIES, top_N=2)
        assert df.iloc[0]["CLASS-1"] == "PHOTO"
        assert df.iloc[0]["CLASS-2"] == "DRAW"

    def test_top1_always_adds_category_alias(self):
        """Regression: top_N=1 path must always produce the CATEGORY column."""
        df, _ = dataframe_results(["doc-001.png"], [0], ALL_CATEGORIES, top_N=1)
        assert "CATEGORY" in df.columns


# ════════════════════════════════════════════════════════════════════════════
# dataframe_results – raw scores
# ════════════════════════════════════════════════════════════════════════════
class TestDataframeResultsRawScores:
    def test_raw_dataframe_has_one_column_per_category(self):
        cats = ["A", "B"]
        raw = [[0.6, 0.4]]
        _, rawdf = dataframe_results(["doc-001.png"], [0], cats, top_N=1, raw_scores=raw)
        assert "A" in rawdf.columns
        assert "B" in rawdf.columns

    def test_raw_dataframe_row_count_matches_images(self):
        raw = [[0.6, 0.4], [0.3, 0.7]]
        _, rawdf = dataframe_results(
            ["a-1.png", "b-2.png"],
            [0, 1],
            ["A", "B"],
            top_N=1,
            raw_scores=raw,
        )
        assert len(rawdf) == 2

    def test_raw_scores_rounded_to_3dp(self):
        raw = [[0.999999, 0.000001]]
        _, rawdf = dataframe_results(["doc-001.png"], [0], ["A", "B"], top_N=1, raw_scores=raw)
        assert rawdf.iloc[0]["A"] == pytest.approx(1.0, abs=1e-3)
