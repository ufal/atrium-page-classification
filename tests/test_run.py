"""
tests/test_run.py
=================
In-process CLI validation tests for run.py (Phase 1 / hub issue #10).

run.py defers its heavy imports (numpy/pandas/sklearn and the torch chain) into
main(), so importing it and exercising early CLI validation requires no ML
dependencies at all — these tests replace the former subprocess smoke tests,
which crashed in torch-free environments before argparse ever ran.
"""

import configparser
from pathlib import Path

import pytest

from model_registry import CATEGORIES, REVISION_TO_BASE_MODEL
from run import build_parser, main, resolve_revision_base

REPO_ROOT = Path(__file__).parent.parent


def _config():
    config = configparser.ConfigParser()
    config.read(REPO_ROOT / "setup" / "config.txt")
    return config


def test_cli_help_flag(capsys):
    """--help must print usage and exit 0 without touching heavy imports."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "Page sorter" in out
    assert "--revision" in out


def test_cli_invalid_revision():
    """An unsupported revision must fail fast, before any filesystem work."""
    with pytest.raises(ValueError, match="not supported"):
        main(["-rev", "v999.0", "-d", "."])


def test_cli_invalid_topn(capsys):
    """--topn outside 1..len(CATEGORIES) is a usage error: exit 2 and the message on stderr,
    as the --pages errors exit and as the service refuses `topn` with 422."""
    for value in ("999", "0"):
        with pytest.raises(SystemExit) as excinfo:
            main(["--topn", value, "-d", "."])
        assert excinfo.value.code == 2
        assert f"invalid --topn value {value}: must be between 1 and {len(CATEGORIES)}" in capsys.readouterr().err


def test_cli_missing_input(tmp_path, monkeypatch, capsys):
    """An empty input directory exits cleanly (rc 0) via the early-exit guard.

    chdir into tmp_path so the config's relative output folders (./result,
    ./model, ./checkpoint) and the paradata log land in the test sandbox.
    """
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    rc = main(["-d", str(empty), "--no-inner", "--no-train", "--no-eval"])

    assert rc == 0
    assert "No valid image files found" in capsys.readouterr().out


def _paradata_of_an_empty_run(tmp_path, monkeypatch, *flags):
    """The paradata record of a run over an empty folder (the early exit writes it)."""
    import json

    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["-d", str(empty), "--no-inner", "--no-train", "--no-eval", *flags]) == 0
    return json.loads(next((tmp_path / "result" / "paradata").glob("*.json")).read_text(encoding="utf-8"))


def test_the_paradata_name_the_revision_a_run_uses(tmp_path, monkeypatch):
    """A model revision shaped the output: it is in `config` and in `parameters` (atrium-project#84)."""
    record = _paradata_of_an_empty_run(tmp_path, monkeypatch, "-rev", "v4.4")
    assert record["config"]["revision"] == "v4.4"
    assert record["parameters"]["revisions"] == ["v4.4"]


def test_the_paradata_of_best_name_the_five_ensemble_revisions(tmp_path, monkeypatch):
    """`--best` runs the five REVISION_BEST_MODELS; its paradata recorded the configured `main`."""
    from model_registry import REVISION_BEST_MODELS

    record = _paradata_of_an_empty_run(tmp_path, monkeypatch, "--best")
    assert record["parameters"]["revisions"] == list(REVISION_BEST_MODELS)
    assert record["config"]["revision"] == ",".join(REVISION_BEST_MODELS)
    assert record["config"]["base_model"] == ",".join(REVISION_BEST_MODELS.values())


def test_paradata_dir_is_the_flag_else_the_environment_else_the_results_folder(tmp_path, monkeypatch):
    """atrium-project#84: the E2E and a pipeline say where the paradata go, as every other tool's CLI does."""
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PARADATA_DIR", str(tmp_path / "from-env"))
    assert main(["-d", str(tmp_path / "empty"), "--no-inner", "--paradata-dir", str(tmp_path / "from-flag")]) == 0
    assert len(list((tmp_path / "from-flag").glob("*_page-classification.json"))) == 1
    assert main(["-d", str(tmp_path / "empty"), "--no-inner"]) == 0
    assert len(list((tmp_path / "from-env").glob("*_page-classification.json"))) == 1
    assert not (tmp_path / "result" / "paradata").exists() or not list(
        (tmp_path / "result" / "paradata").glob("*.json")
    )
    # With ATRIUM_PARADATA_JOB set, the run also joins that job crate, in page-classification's block.
    job = tmp_path / "C-1.job.json"
    monkeypatch.setenv("ATRIUM_PARADATA_JOB", str(job))
    assert main(["-d", str(tmp_path / "empty"), "--no-inner"]) == 0
    import atrium_rocrate

    assert list(atrium_rocrate.blocks_of(json.loads(job.read_text(encoding="utf-8")))) == ["page-classification"]


def test_build_parser_defaults_follow_config():
    """build_parser derives its defaults from setup/config.txt."""
    config = _config()
    args = build_parser(config).parse_args([])
    assert args.topn == config.getint("SETUP", "top_N")
    assert args.base == config.get("SETUP", "base_model")
    assert args.file_format == config.get("SETUP", "files_format")
    assert args.train == config.getboolean("TRAIN", "Training")
    assert args.file is None and args.directory is None
    assert args.eval_dir == config.get("EVAL", "FOLDER_PAGES")


def test_eval_dir_overrides_the_config_folder():
    args = build_parser(_config()).parse_args(["--eval", "--eval_dir", "/data/fold1_test"])
    assert args.eval_dir == "/data/fold1_test"


REVISIONS = ["v1.3", "v2.3", "v3.3", "v4.3", "v5.3", "v1.4", "v2.4", "v3.4", "v4.4", "v5.4"]


@pytest.mark.parametrize("revision", REVISIONS)
def test_a_revision_builds_on_its_own_base(revision):
    """The config's base (regnety_160) or an unrelated -b never replaces the revision's own base:
    the eval transforms are built from it (atrium-project#15)."""
    expected = REVISION_TO_BASE_MODEL[revision]
    assert resolve_revision_base(revision, _config().get("SETUP", "base_model")) == expected
    assert resolve_revision_base(revision, "google/vit-base-patch16-224") == expected


def test_a_revision_without_a_registry_entry_keeps_the_requested_base():
    assert resolve_revision_base("main", "timm/regnety_160.swag_ft_in1k") == "timm/regnety_160.swag_ft_in1k"


def test_eval_reads_the_eval_dir(tmp_path, monkeypatch, capsys):
    """`--eval --eval_dir D` collects the pages of D, not of [EVAL] FOLDER_PAGES."""
    pytest.importorskip("torch")
    import utils

    class Collected(Exception):
        pass

    def collect_images(directory, ordered=True):
        raise Collected(directory)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, "collect_images", collect_images)
    monkeypatch.setattr(utils, "tolerate_scan_quirks", lambda **_: None)  # process-wide Pillow switches
    pages = tmp_path / "fold1_test"
    with pytest.raises(Collected) as excinfo:
        main(["--eval", "--no-hf", "--eval_dir", str(pages), "-rev", "v2.4"])
    assert excinfo.value.args == (str(pages),)
    assert "Using google/vit-base-patch16-224 instead" in capsys.readouterr().out


def test_topn_upper_bound_matches_category_count(capsys):
    """The --topn ceiling tracks the model registry, not a magic number."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--topn", str(len(CATEGORIES) + 1), "-d", "."])
    assert excinfo.value.code == 2
    assert f"between 1 and {len(CATEGORIES)}" in capsys.readouterr().err


def test_an_evaluation_counts_its_pages_and_declares_the_dataset(tmp_path, monkeypatch):
    """The paradata of --eval counts the pages it scored and the tables it wrote, and carries the
    dataset's CC BY-NC license: the TRUE column is the dataset's annotation (atrium-project#15)."""
    pytest.importorskip("torch")
    import json

    import numpy as np
    from PIL import Image

    import classifier
    import utils

    pages = tmp_path / "pages"
    for index, category in enumerate(CATEGORIES):  # one page each: the report wants every category present
        (pages / category).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(pages / category / f"DOC{index}-1.png")

    class FakeClassifier:
        def __init__(self, checkpoint, num_labels, store_dir):
            pass

        def load_model(self, path):
            pass

        def process_images(self, files, labels, batch, train):
            return list(labels)

        def infer_dataloader(self, labels, top_n, raw):
            return [[(int(np.argmax(label)), 1.0)] for label in labels], None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(classifier, "ImageClassifier", FakeClassifier)
    monkeypatch.setattr(utils, "tolerate_scan_quirks", lambda **_: None)  # process-wide Pillow switches
    assert main(["--eval", "--no-hf", "--no-raw", "-tn", "1", "--eval_dir", str(pages), "-rev", "v4.4"]) == 0

    record = json.loads(next((tmp_path / "result" / "paradata").glob("*.json")).read_text(encoding="utf-8"))
    assert record["statistics"]["input_files_total"] == len(CATEGORIES)
    assert record["statistics"]["successfully_processed"] == len(CATEGORIES)
    assert record["statistics"]["output_counts_by_type"] == {"csv": 1, "png": 1}
    # paradata 3.0 (atrium-project#84): each component with its own terms, as facts; no licence
    assert "lindat_dataset" in {component["name"] for component in record["components"]}
    assert "license" not in record and "license_detail" not in record


def test_a_run_names_its_files_by_name_and_sha512_never_by_path(tmp_path):
    """atrium-project#84 decision 1(c): the images and PDFs read are inputs, the tables and plots
    written under the results folder since the run started are outputs, by file name and SHA-512;
    the paradata folder, the records and anything older are left out."""
    import hashlib
    import os
    import time

    from atrium_paradata import ParadataLogger
    from run import _name_run_files

    image = tmp_path / "in" / "CTX01-1.png"
    image.parent.mkdir()
    image.write_bytes(b"png")
    results = tmp_path / "result"
    (results / "tables").mkdir(parents=True)
    (results / "paradata").mkdir()
    old = results / "tables" / "old.csv"
    old.write_text("old", encoding="utf-8")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    started = time.time()
    table = results / "tables" / "261127_TOP-3.csv"
    table.write_text("FILE,PAGE", encoding="utf-8")
    (results / "paradata" / "x.json").write_text("{}", encoding="utf-8")
    (results / "CTX01.document.json").write_text("{}", encoding="utf-8")
    logger = ParadataLogger(program="page-classification", config={}, paradata_dir=None)
    _name_run_files(logger, [str(image), str(image), str(tmp_path / "gone.png")], results, started)
    logger.finalize()
    assert logger.record["inputs"] == [
        {"name": "CTX01-1.png", "sha512": hashlib.sha512(b"png").hexdigest(), "stored": False}
    ]
    assert [o["name"] for o in logger.record["outputs"]] == ["261127_TOP-3.csv"]


def test_page_selection_must_fit_the_pages(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--page-selection", "forced+figures", "-f", "x.pdf"])
    assert excinfo.value.code == 2 and "--page-selection" in capsys.readouterr().err
