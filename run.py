import argparse
import configparser
import math
import os
import sys
import time
from pathlib import Path

from atrium_document_adapter import write_document_record, write_document_records_dir

# from huggingface_hub import create_branch, delete_branch
from atrium_page_selection import rule_statement
from atrium_paradata import FAILED, ParadataLogger, name_only
from model_registry import CATEGORIES as def_categ

# [NEW] Import from central model registry
from model_registry import REVISION_BEST_FOLDS, REVISION_BEST_MODELS, REVISION_TO_BASE_MODEL, resolve_base_model
from page_inputs import PDF_FORMAT, is_pdf, parse_formats, pdf_page_keys, remap_pages, render_pdf, scrape

# [Phase 1 / G1] Heavy third-party imports (numpy, pandas, sklearn, and the
# torch chain via classifier/parallel_best/utils/yolo_classifier) are deferred
# into main() so that `import run` stays cheap and dependency-free for CLI
# validation and in-process unit tests.


def resolve_fold_column(revision, explicit):
    """Resolve which folds-CSV column to use: an explicit --fold_column wins, otherwise the
    per-revision default from REVISION_BEST_FOLDS (issue #15). Raises if neither is available."""
    fold_column = explicit or REVISION_BEST_FOLDS.get(revision)
    if not fold_column:
        raise ValueError(
            f"No fold column available for revision '{revision}'. "
            f"Pass --fold_column explicitly or add the revision to REVISION_BEST_FOLDS "
            f"(known: {list(REVISION_BEST_FOLDS.keys())})."
        )
    return fold_column


def resolve_revision_base(revision, requested):
    """The base model to build the classifier from for `revision`: the registry's entry (exact
    key first, as the service resolves it) wins over a `-b` or config value that differs, and
    `requested` is kept only when the registry has no entry (e.g. `main`).

    The eval transforms (resize, mean/std) are built from this base and are not rebuilt when the
    fine-tuned weights load, so `-rev v2.4` on the config's regnety_160 base fed the 224 px ViT
    384 px images with ImageNet statistics (atrium-project#15)."""
    return resolve_base_model(revision) or requested


def staged_model_paths(models_dir):
    """The three folders of a staged model folder (`--models-dir`): the fine-tuned models
    (`model/`, as `run.py --hf` saves them), the base-model cache (`checkpoint/`) and the Hugging
    Face cache of the processors (`hf/`)."""
    root = Path(models_dir)
    return root / "model", root / "checkpoint", root / "hf"


def use_staged_models(models_dir, download, environ=None):
    """Point the run at a staged model folder; returns (model_dir, cp_dir).

    With `download` (`--hf`) the revision is fetched into the folder; without it the run reads
    the folder only and the Hugging Face libraries are switched offline, so a missing file is an
    error instead of a download in every job (Galaxy, atrium-project#66). Must run before
    transformers or huggingface_hub is imported: both read these variables at import time."""
    environ = os.environ if environ is None else environ
    model_dir, cp_dir, hf_home = staged_model_paths(models_dir)
    environ["HF_HOME"] = str(hf_home)
    if not download:
        environ["HF_HUB_OFFLINE"] = "1"
        environ["TRANSFORMERS_OFFLINE"] = "1"
    return str(model_dir), cp_dir


def build_parser(config):
    """Construct the CLI argument parser."""
    revision_best_models = REVISION_BEST_MODELS

    top_N = config.getint("SETUP", "top_N")
    config_base_model = config.get("SETUP", "base_model")
    config_format = config.get("SETUP", "files_format")
    raw = config.getboolean("SETUP", "raw")
    inner = config.getboolean("SETUP", "inner")
    Training = config.getboolean("TRAIN", "Training")
    Testing = config.getboolean("TRAIN", "Testing")
    HF = config.getboolean("HF", "use_hf")
    hf_version = config.get("HF", "revision")
    cross_runs = config.getint("TRAIN", "cross_runs")
    config_folds_csv = config.get("TRAIN", "folds_csv", fallback="").strip()

    config_document_json = config.get("DOCUMENT", "document_json", fallback="").strip()
    config_document_json_out = config.get("DOCUMENT", "document_json_out", fallback="").strip()
    config_document_json_dir = config.get("DOCUMENT", "document_json_dir", fallback="").strip()
    config_document_json_out_dir = config.get("DOCUMENT", "document_json_out_dir", fallback="").strip()
    config_strict_document_json = config.getboolean("DOCUMENT", "strict", fallback=False)
    config_chunking = config.getboolean("INPUT", "chunking")
    model_dir = config.get("OUTPUT", "FOLDER_MODELS")
    config_model_path = f"{model_dir}/model_{hf_version.replace('.', '')}"

    parser = argparse.ArgumentParser(description="Page sorter based on ViT / YOLO-cls")
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        default=None,
        help="A single page image, or a PDF (recognised by its content): every page, or --pages, is classified",
    )
    parser.add_argument(
        "-ff",
        "--file_format",
        type=str,
        default=config_format,
        help="File formats to look for in the directory, comma-separated, any case (e.g. png or png,jpg,tif); "
        "add pdf to render and classify the PDFs too",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help='PDF inputs only: the pages to classify, "1,3,5-7" (1-based), as /predict_document\'s `pages`',
    )
    parser.add_argument(
        "--page-selection",
        type=str,
        default=None,
        choices=["forced+figures", "explicit", "all"],
        help="the rule --pages were selected by, recorded with its statement in the paradata (atrium-project#84 "
        "decision 4): forced+figures (the pages forced to the ATR and those with figure blocks), explicit or all; "
        "default explicit with --pages, else all",
    )
    parser.add_argument("-d", "--directory", type=str, default=None, help="Path to folder with unprocessed pages")
    parser.add_argument(
        "-m", "--model", type=str, default=config_model_path, help="Path to the folder with model subfolders"
    )
    parser.add_argument("-b", "--base", type=str, default=config_base_model, help="Repository of the base model")
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="A staged model folder (model/, checkpoint/, hf/). With --hf the revision is downloaded "
        "into it; without --hf the run reads only this folder, offline",
    )
    parser.add_argument(
        "-rev", "--revision", type=str, default=None, help="HuggingFace revision (e.g. `main`, `vN.0` or `vN.M`)"
    )
    parser.add_argument(
        "-tn", "--topn", type=int, default=top_N, help="Number of the best result categories to consider"
    )
    parser.add_argument(
        "--dir", help="Process whole directory (if -d not used) but input set in CONFIG", action="store_true"
    )
    parser.add_argument(
        "--chunk",
        default=config_chunking,
        action=argparse.BooleanOptionalAction,
        help="Process input directory and write predictions in chunks (use --no-chunk to disable)",
    )
    parser.add_argument(
        "--inner",
        default=inner,
        action=argparse.BooleanOptionalAction,
        help="Process nested folders of the given directory (use --no-inner to disable)",
    )
    parser.add_argument(
        "--train",
        default=Training,
        action=argparse.BooleanOptionalAction,
        help="Training model (use --no-train to disable a config default)",
    )
    parser.add_argument(
        "--eval",
        default=Testing,
        action=argparse.BooleanOptionalAction,
        help="Evaluating model (use --no-eval to disable a config default)",
    )
    parser.add_argument(
        "--hf",
        default=HF,
        action=argparse.BooleanOptionalAction,
        help="Use model and processor from the HuggingFace repository (use --no-hf to disable)",
    )
    parser.add_argument(
        "--raw",
        default=raw,
        action=argparse.BooleanOptionalAction,
        help="Output raw scores for all categories (use --no-raw to disable)",
    )
    parser.add_argument(
        "--best",
        help=f"Output all ({len(revision_best_models.keys())}) best models' scores. Result is automatically averaged into a final TOP-N CSV.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--parallel",
        help="Enable memory-aware grouped parallel execution when running with --best (requires CUDA).",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--no-average-best",
        action="store_true",
        help="Skip automatically averaging the results when running with --best.",
    )
    parser.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Save the individual Top-N CSVs for each model during a --best run.",
    )

    parser.add_argument("--average", help="Averaging existing fold models", action="store_true")
    parser.add_argument(
        "-ap",
        "--average_pattern",
        type=str,
        default=None,
        help="Pattern for models weights to average (e.g., 'model_v4')",
    )
    parser.add_argument(
        "--yolo",
        help="Use YOLO-cls model instead of ViT/CNN (overrides --base and --revision; use --no-yolo to disable)",
        action=argparse.BooleanOptionalAction,
        default=config.getboolean("YOLO", "use_yolo", fallback=False),
    )
    parser.add_argument(
        "--yolo_base",
        type=str,
        default=config.get("YOLO", "yolo_base", fallback="yolov8s-cls.pt"),
        help="YOLO base weights identifier (short tag e.g. yv8s, an Ultralytics id e.g. yolov8s-cls.pt, or a local .pt path)",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=cross_runs,
        help="Number of folds for cross-validation with 80/10/10 split. Default is 0 (no cross-validation).",
    )
    parser.add_argument(
        "--folds_csv",
        type=str,
        default=config_folds_csv or None,
        help="Path to an explicit cross-validation folds CSV (columns PNG + foldN with train/dev/test cells). "
        "When set, the train/dev/test split is read from this file (reproducing a model's original split, with "
        "pages absent from the CSV excluded) instead of being regenerated. Takes precedence over --folds.",
    )
    parser.add_argument(
        "--fold_column",
        type=str,
        default=None,
        help="Fold column to read from --folds_csv (e.g. fold1). If omitted, it is auto-resolved per "
        "revision from REVISION_BEST_FOLDS.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default=config.get("EVAL", "FOLDER_PAGES"),
        help="Folder with one sub-folder per category to evaluate on with --eval "
        "(default: [EVAL] FOLDER_PAGES). With --folds_csv, only the fold's test pages in it are scored.",
    )

    # Document JSON Integration Arguments — config-driven defaults, mirroring --folds_csv above.
    parser.add_argument(
        "--document-json",
        type=str,
        default=config_document_json or None,
        help="Baseline record for a single-document/single-file run.",
    )
    parser.add_argument(
        "--document-json-out",
        type=str,
        default=config_document_json_out or None,
        help="Updated output record for a single-document run.",
    )
    parser.add_argument(
        "--document-json-dir",
        type=str,
        default=config_document_json_dir or None,
        help="Baseline directory for batch processing.",
    )
    parser.add_argument(
        "--document-json-out-dir",
        type=str,
        default=config_document_json_out_dir or None,
        help="Output directory for batch records.",
    )
    parser.add_argument(
        "--paradata-dir",
        type=str,
        default=None,
        help=(
            "Where the run's paradata file is written: this flag, else $PARADATA_DIR, else "
            "<FOLDER_RESULTS>/paradata (atrium-project#84). With ATRIUM_PARADATA_JOB set, the run is also "
            "added to that job crate."
        ),
    )
    parser.add_argument(
        "--strict-document-json",
        action=argparse.BooleanOptionalAction,
        default=config_strict_document_json,
        help="Turn ownership/schema warnings into errors (use --no-strict-document-json to disable).",
    )

    return parser


def main(argv=None):
    """CLI entry point. Returns a process exit code (0 on success)."""
    # Initialize the parser
    config = configparser.ConfigParser()
    # Read the configuration file
    config.read(os.path.join(os.path.dirname(__file__), "setup", "config.txt"))

    revision_to_base_model = REVISION_TO_BASE_MODEL
    revision_best_models = REVISION_BEST_MODELS

    seed = config.getint("SETUP", "seed")
    batch = config.getint("SETUP", "batch")  # depends on GPU/CPU capabilities
    top_N = config.getint("SETUP", "top_N")  # top N predictions, 3 is enough, 11 for "raw" scores (most scores are 0)

    config_base_model = config.get("SETUP", "base_model")  # do not change

    hf_version = config.get("HF", "revision")

    config_model_name_local = f"model_{hf_version.replace('.', '')}"
    model_dir = config.get("OUTPUT", "FOLDER_MODELS")
    config_model_path = f"{model_dir}/{config_model_name_local}"

    config_input_dir = config.get("INPUT", "FOLDER_INPUT")
    chunk_size = config.getint("INPUT", "chunk_size")  # number of IMAGES per chunk written at once

    cur = Path(__file__).resolve().parent  # directory with this script
    output_dir = Path(config.get("OUTPUT", "FOLDER_RESULTS"))
    cp_dir = Path(config.get("OUTPUT", "FOLDER_CPOINTS"))

    time_stamp = time.strftime("%Y%m%d-%H%M")  # for results files

    parser = build_parser(config)
    args = parser.parse_args(argv)

    # [Phase 1] Early CLI validation
    if args.topn < 1 or args.topn > len(def_categ):
        # A usage error (exit 2), as the --pages errors below and as the service's 422 for `topn`,
        # not a traceback.
        parser.error(f"invalid --topn value {args.topn}: must be between 1 and {len(def_categ)}")
    if args.document_json_out and not args.file and (args.dir or args.directory is not None):
        # It used to be ignored without a word; a -d run writes one record per document.
        parser.error("--document-json-out names ONE record: with -d use --document-json-out-dir (a directory)")
    if args.pages is not None:
        from service.document_json import parse_page_selection

        try:
            parse_page_selection(args.pages)
        except ValueError as exc:
            parser.error(f"--pages: {exc}")
    if args.page_selection == "all" and args.pages:
        parser.error("--page-selection all classifies every page: give no --pages with it")
    if args.page_selection not in (None, "all") and not args.pages:
        parser.error(f"--page-selection {args.page_selection} names the pages it selected: give them as --pages")

    if args.models_dir:
        # The weights staged once, read by every run (atrium-project#66): fill the folder with
        # `--hf -rev <revision> --models-dir DIR`, then classify with `--models-dir DIR` alone.
        if not args.hf and not Path(args.models_dir).is_dir():
            parser.error(f"--models-dir {args.models_dir}: no such folder; stage the models into it with --hf first")
        default_model_path = config_model_path
        model_dir, cp_dir = use_staged_models(args.models_dir, download=args.hf)
        config_model_path = f"{model_dir}/{config_model_name_local}"
        if args.model == default_model_path:
            args.model = config_model_path

    # The service's default (`version=all`, atrium-project#84): classifying without `-rev`, a local
    # `-m` checkpoint or `--yolo` runs the five-model ensemble, as `--best` does. `-rev main` is the
    # one model this used to default to; training, evaluation and weight averaging keep one revision.
    if (
        not (args.train or args.eval or args.yolo or args.best or args.average)
        and args.revision is None
        and args.model == config_model_path
    ):
        args.best = True

    input_dir = Path(config_input_dir) if args.directory is None else Path(args.directory)
    top_N, raw, chunked_result_record = args.topn, args.raw, args.chunk
    args.folds = 0 if not args.train else args.folds
    args.average = False if args.average_pattern is None else args.average

    if args.yolo:
        yolo_tag = Path(args.yolo_base).stem.replace(".", "").replace("-", "")
        revision_model_name_local = f"model_{yolo_tag}"
        args.model = f"{model_dir}/{revision_model_name_local}"
    elif args.revision is None:
        args.revision = hf_version
        args.base = config_base_model

        if args.model != config_model_path:
            revision_model_name_local = Path(args.model).name
        else:
            args.model = config_model_path
            revision_model_name_local = config_model_name_local

    else:
        if not any(args.revision.startswith(key) for key in revision_to_base_model.keys()):
            raise ValueError(
                f"Revision {args.revision} is not supported. Available revisions: {list(revision_to_base_model.keys())}"
            )

        revision_model_name_local = f"model_{args.revision.replace('.', '')}"
        args.model = f"{model_dir}/{revision_model_name_local}"
        revision_base = resolve_revision_base(args.revision, args.base)

        if args.base != revision_base:
            print(f"Base model {args.base} does not match the revision {args.revision}. Using {revision_base} instead.")
            args.base = revision_base
        else:
            print(f"Using base model\t{args.base},\trevision\t{args.revision}.")

        if args.revision == "main":
            print(
                f"WARNING: revision='main' — base model lookup fell back to config value '{config_base_model}'. "
                f"Consider specifying an explicit version tag."
            )

    # ── paradata init ─────────────────────────────────────────────────────────
    # The revisions that make the predictions, as the run uses them: `--best` runs the five
    # REVISION_BEST_MODELS from the models folder, whatever `-rev` or the config name. Their paradata
    # used to record the configured revision (`main`) and its folder instead (atrium-project#84: a
    # model revision is a parameter that shaped the output).
    _best_run = bool(getattr(args, "best", False)) and not args.yolo
    if _best_run:
        _run_revisions = list(revision_best_models)
        _run_model_path = str(model_dir)
        _run_base_model = ",".join(revision_best_models[rev] for rev in _run_revisions)
    else:
        _run_revisions = [args.revision] if getattr(args, "revision", None) else []
        _run_model_path = args.model if hasattr(args, "model") else config.get("SETUP", "model", fallback="")
        _run_base_model = args.yolo_base if args.yolo else args.base
    # Settings only (atrium-project#84 decision 1): the images and PDFs read and the tables and plots
    # written are inputs/outputs entries by file name and SHA-512 (`_name_run_files`); a local model is
    # named by its folder, a Hugging Face id stays as given.
    _paradata_cfg = {
        "model_path": name_only(_run_model_path, local_only=True),
        "revision": ",".join(_run_revisions) if _run_revisions else config.get("HF", "revision", fallback=""),
        "base_model": _run_base_model,
        "top_n": args.topn if hasattr(args, "topn") else config.get("SETUP", "top_n", fallback=""),
        "batch_size": config.get("SETUP", "batch", fallback=""),
        "file_format": args.file_format if hasattr(args, "file_format") else "png",
        "mode": "file" if (hasattr(args, "file") and args.file) else "directory",
        "raw_output": str(getattr(args, "raw", False)),
        "best_models": str(getattr(args, "best", False)),
        "parallel_best": str(getattr(args, "parallel", False)),
        "yolo": str(args.yolo),
    }
    _paradata_logger = ParadataLogger(
        program="page-classification",
        config=_paradata_cfg,
        paradata_dir=args.paradata_dir or os.environ.get("PARADATA_DIR") or str(output_dir / "paradata"),
        output_types=["csv", "png"],
        config_dir=str(cur / "setup"),
    )
    if _run_revisions and not args.yolo:
        _paradata_logger.set_parameter("revisions", _run_revisions)
    if getattr(args, "pages", None):
        # The pages classified, as the service records them (atrium-project#84 decision 4).
        _paradata_logger.set_parameter("pages", args.pages)
    _page_rule = args.page_selection or ("explicit" if getattr(args, "pages", None) else "all")
    _paradata_logger.set_parameter("page_selection", {"rule": _page_rule, "statement": rule_statement(_page_rule)})
    _run_started = time.time()
    _read_inputs: list = []
    # ── end paradata init ─────────────────────────────────────────────────────

    print("Arguments:")
    for arg in vars(args):
        if getattr(args, arg) is not None and getattr(args, arg) is not False and getattr(args, arg) != 0:
            print(arg, "\t=\t", getattr(args, arg))

    # Each folder on its own: the paradata logger above has already made `<output>/paradata`, so
    # "output folder missing" no longer means "tables and plots missing".
    for folder in ("tables", "plots"):
        os.makedirs(output_dir / folder, exist_ok=True)

    if not cp_dir.is_dir():
        os.makedirs(cp_dir)

    if not Path(model_dir).is_dir():
        os.makedirs(model_dir)

    # ── [FIX] EARLY EXIT FOR EMPTY INFERENCE INPUTS ───────────────────────────
    formats = parse_formats(args.file_format)
    if not args.train and not args.eval and not args.average and not args.hf:
        _test_images = []
        if args.file is not None and Path(args.file).is_file():
            _test_images = [args.file]
        elif args.dir or args.directory is not None:
            if Path(input_dir).is_dir():
                if args.inner:
                    _test_images = scrape(input_dir, formats, inner=True)
                else:
                    _test_images = [f for f in os.listdir(input_dir) if not f.startswith(".")]

        if not _test_images:
            print(
                f"No valid image files found to process in {input_dir if (args.dir or args.directory) else args.file}. Exiting."
            )
            _paradata_logger.finalize(0)
            return 0
    # ──────────────────────────────────────────────────────────────────────────

    # [Phase 1 / G1] Heavy imports deferred
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report

    from classifier import ImageClassifier, average_model_weights, split_data_80_10_10, split_data_from_folds
    from parallel_best import EnsembleMemberError, run_best_models  # memory-aware best-models engine + averaging
    from utils import (
        collect_images,
        confusion_plot,
        dataframe_results,
        doc_id_and_page,
        keep_readable,
        tolerate_scan_quirks,
    )
    from yolo_classifier import YOLOClassifier

    # Training and evaluation decode truncated scans; classification treats one as an unreadable
    # page, as the service refuses it (atrium-project#84).
    tolerate_scan_quirks(truncated=bool(args.train or args.eval))

    # ── data loading (train / eval) ───────────────────────────────────────────
    if args.train or args.eval:
        epochs = config.getint("TRAIN", "epochs")
        max_categ = config.getint("TRAIN", "max_categ")
        log_step = config.getint("TRAIN", "log_step")
        learning_rate = config.getfloat("TRAIN", "lr")

        data_dir = config.get("TRAIN", "FOLDER_PAGES")

        if args.train:
            total_files, total_labels, categories = collect_images(data_dir)
            _paradata_logger.log_component("lindat_dataset")

    if args.eval:
        data_dir = args.eval_dir
        testfiles, testLabels, categories = collect_images(data_dir)

        if args.folds_csv:
            fold_column = resolve_fold_column(args.revision, args.fold_column)
            print(f"--- Selecting eval TEST subset from {data_dir} via {args.folds_csv} (column '{fold_column}') ---")
            _, _, testfiles, _, _, testLabels = split_data_from_folds(
                testfiles, testLabels, args.folds_csv, fold_column, safe_check=False
            )
        # The TRUE column of every evaluation table is the dataset's annotation (CC BY-NC 4.0), as for --train.
        _paradata_logger.log_component("lindat_dataset")
        _eval_inputs = len(testfiles)  # counted before evaluation: unreadable pages are inputs too

    # ── single classifier instantiation (YOLO or standard) ───────────────────
    if args.yolo:
        if not (args.train or args.eval):
            categories = def_categ
        print(f"[YOLO] Using YOLO-cls backend: {args.yolo_base}")
        # Ultralytics (package and base weights) is AGPL-3.0; declared in para_config.txt.
        _paradata_logger.log_component("ultralytics")
        classifier = YOLOClassifier(
            checkpoint=args.yolo_base,
            num_labels=len(categories),
            categories=categories,
            store_dir=str(cp_dir),
            imgsz=config.getint("YOLO", "yolo_imgsz", fallback=224),
        )
    else:
        if not (args.train or args.eval) or args.best:
            categories = def_categ
        print(f"Category input directories found: {categories}")
        classifier = ImageClassifier(
            checkpoint=args.base,
            num_labels=len(categories),
            store_dir=str(cp_dir),
        )

    # ── training ──────────────────────────────────────────────────────────────
    if args.train:
        if args.yolo:
            (trainfiles, valfiles, testfiles, trainLabels, valLabels, testLabels) = split_data_80_10_10(
                total_files, total_labels, seed, max_categ
            )
            print(f"[YOLO] Training on {len(trainfiles)} images, validating on {len(valfiles)} images")

            yolo_epochs = config.getint("YOLO", "yolo_epochs", fallback=epochs)
            yolo_patience = config.getint("YOLO", "yolo_patience", fallback=100)
            yolo_lr0_cfg = config.getfloat("YOLO", "yolo_lr0", fallback=0.0)
            yolo_lr0 = yolo_lr0_cfg if yolo_lr0_cfg > 0 else learning_rate
            yolo_dropout = config.getfloat("YOLO", "yolo_dropout", fallback=0.0)
            yolo_cache = config.getboolean("YOLO", "yolo_cache", fallback=False)

            classifier.train_model(
                trainfiles=list(trainfiles),
                trainLabels=trainLabels,
                valfiles=list(valfiles),
                valLabels=valLabels,
                out_model=revision_model_name_local,
                num_epochs=yolo_epochs,
                batch_size=batch,
                learning_rate=yolo_lr0,
                output_dir="./yolo_output",
                logging_steps=log_step,
                patience=yolo_patience,
                dropout=yolo_dropout,
                cache=yolo_cache,
            )

        else:
            if args.folds_csv:
                fold_column = resolve_fold_column(args.revision, args.fold_column)

                print(f"--- Explicit-folds training from {args.folds_csv} (column '{fold_column}') ---")

                (trainfiles, valfiles, testfiles, trainLabels, valLabels, testLabels) = split_data_from_folds(
                    total_files, total_labels, args.folds_csv, fold_column
                )
                os.makedirs(f"{output_dir}/stats", exist_ok=True)

                with open(
                    f"{output_dir}/stats/{time_stamp}_{revision_model_name_local}_{fold_column}_DATASETS.txt", "w"
                ) as f:
                    f.write(f"Training set ({len(trainfiles)} images):\n")
                    for file in trainfiles:
                        f.write(f"{file}\n")
                    f.write(f"\nValidation set ({len(valfiles)} images):\n")
                    for file in valfiles:
                        f.write(f"{file}\n")
                    f.write(f"\nTest set ({len(testfiles)} images):\n")
                    for file in testfiles:
                        f.write(f"{file}\n")

                train_loader = classifier.process_images(trainfiles, trainLabels, batch, True)
                eval_loader = classifier.process_images(valfiles, valLabels, batch, False)
                test_loader = classifier.process_images(testfiles, testLabels, batch, False)

                print(
                    f"Training on {len(trainfiles)}, validating on {len(valfiles)}, testing on {len(testfiles)} "
                    f"(revision {args.revision}, base {args.base})."
                )

                classifier.train_model(
                    train_loader,
                    eval_loader,
                    output_dir="./model_output",
                    out_model=revision_model_name_local,
                    num_epochs=epochs,
                    learning_rate=learning_rate,
                    logging_steps=log_step,
                )

                print(f"--- Evaluating on test set (column '{fold_column}') ---")
                test_predictions, raw_prediction = classifier.infer_dataloader(test_loader, top_N, raw)
                test_labels_indices = np.argmax(testLabels, axis=-1).tolist()
                # An unreadable image has no prediction; keep files, predictions and labels paired.
                testfiles, test_predictions, raw_prediction, test_labels_indices, skipped = keep_readable(
                    testfiles, test_predictions, raw_prediction, test_labels_indices
                )
                for path in skipped:
                    _paradata_logger.log_skip(path, "unreadable image")

                top1_preds = [p[0][0] if isinstance(p, list) else p for p in test_predictions]

                print("=" * 40)
                print(
                    f"TEST SET's correct percentage:\t{round(100 * sum([1 for true, pred in zip(test_labels_indices, top1_preds) if true == pred]) / len(test_labels_indices), 2)}%"
                )
                print("=" * 40)
                print(
                    classification_report(
                        test_labels_indices,
                        top1_preds,
                        target_names=categories,
                        labels=list(range(len(categories))),
                        zero_division=0,
                    )
                )

                rdf, raw_df = dataframe_results(testfiles, test_predictions, categories, top_N, raw_prediction)
                rdf["TRUE"] = [categories[label] for label in test_labels_indices]
                rdf = rdf.sort_values(["FILE", "PAGE"], ascending=[True, True])
                rdf.to_csv(
                    f"{output_dir}/tables/{time_stamp}_{len(test_labels_indices)}_{revision_model_name_local}_TEST.csv",
                    index=False,
                )

                if raw:
                    raw_df["TRUE"] = [categories[label] for label in test_labels_indices]
                    raw_df = raw_df.sort_values(categories, ascending=[False] * len(categories))
                    raw_df.to_csv(
                        f"{output_dir}/tables/{time_stamp}_{len(test_labels_indices)}_{revision_model_name_local}_TEST_RAW.csv",
                        index=False,
                    )
                print(f"Test results for {revision_model_name_local} (column '{fold_column}') saved.")

            elif args.folds > 0:
                for i in range(args.folds):
                    print(f"--- Cross-Validation Fold {i + 1}/{args.folds} ---")
                    fold_seed = seed + i

                    (trainfiles, valfiles, testfiles, trainLabels, valLabels, testLabels) = split_data_80_10_10(
                        total_files, total_labels, fold_seed, max_categ
                    )

                    with open(
                        f"{output_dir}/stats/{time_stamp}_{revision_model_name_local}_FOLD_{i + 1}_DATASETS.txt", "w"
                    ) as f:
                        f.write(f"Training set ({len(trainfiles)} images):\n")
                        for file in trainfiles:
                            f.write(f"{file}\n")
                        f.write(f"\nValidation set ({len(valfiles)} images):\n")
                        for file in valfiles:
                            f.write(f"{file}\n")
                        f.write(f"\nTest set ({len(testfiles)} images):\n")
                        for file in testfiles:
                            f.write(f"{file}\n")

                    classifier = ImageClassifier(
                        checkpoint=args.base, num_labels=len(categories), store_dir=str(cp_dir)
                    )

                    train_loader = classifier.process_images(trainfiles, trainLabels, batch, True)
                    eval_loader = classifier.process_images(valfiles, valLabels, batch, False)
                    test_loader = classifier.process_images(testfiles, testLabels, batch, False)

                    print(
                        f"Fold {i + 1}: Training on {len(trainfiles)}, validating on {len(valfiles)}, testing on {len(testfiles)}."
                    )

                    classifier.train_model(
                        train_loader,
                        eval_loader,
                        output_dir=f"./model_output_fold_{i + 1}",
                        out_model=f"{revision_model_name_local}{i + 1}",
                        num_epochs=epochs,
                        learning_rate=learning_rate,
                        logging_steps=log_step,
                    )

                    print(f"--- Evaluating on test set for fold {i + 1} ---")
                    test_predictions, raw_prediction = classifier.infer_dataloader(test_loader, top_N, raw)
                    test_labels_indices = np.argmax(testLabels, axis=-1).tolist()
                    # An unreadable image has no prediction; keep files, predictions and labels paired.
                    testfiles, test_predictions, raw_prediction, test_labels_indices, skipped = keep_readable(
                        testfiles, test_predictions, raw_prediction, test_labels_indices
                    )
                    for path in skipped:
                        _paradata_logger.log_skip(path, "unreadable image")

                    top1_preds = [p[0][0] if isinstance(p, list) else p for p in test_predictions]

                    print("=" * 40)
                    print(
                        f"TEST SET's correct percentage:\t{round(100 * sum([1 for true, pred in zip(test_labels_indices, top1_preds) if true == pred]) / len(test_labels_indices), 2)}%"
                    )
                    print("=" * 40)
                    print(
                        classification_report(
                            test_labels_indices,
                            top1_preds,
                            target_names=categories,
                            labels=list(range(len(categories))),
                            zero_division=0,
                        )
                    )

                    rdf, raw_df = dataframe_results(testfiles, test_predictions, categories, top_N, raw_prediction)
                    rdf["TRUE"] = [categories[label] for label in test_labels_indices]
                    rdf = rdf.sort_values(["FILE", "PAGE"], ascending=[True, True])
                    rdf.to_csv(
                        f"{output_dir}/tables/{time_stamp}_{len(test_labels_indices)}_{revision_model_name_local}_TEST_FOLD_{i + 1}.csv",
                        index=False,
                    )

                    if raw:
                        raw_df["TRUE"] = [categories[label] for label in test_labels_indices]
                        raw_df = raw_df.sort_values(categories, ascending=[False] * len(categories))
                        raw_df.to_csv(
                            f"{output_dir}/tables/{time_stamp}_{len(test_labels_indices)}_{revision_model_name_local}_TEST_RAW_FOLD_{i + 1}.csv",
                            index=False,
                        )

                    print(f"Test results for fold {i + 1} saved.")

            else:
                (trainfiles, valfiles, testfiles, trainLabels, valLabels, testLabels) = split_data_80_10_10(
                    total_files, total_labels, seed, max_categ
                )

                train_loader = classifier.process_images(trainfiles, trainLabels, batch, True)
                eval_loader = classifier.process_images(valfiles, valLabels, batch, False)

                print(f"Training on {len(trainfiles)} images, evaluating on {len(valfiles)} images")
                print(f"Base model: {args.base}, local model name: {revision_model_name_local}")
                classifier.train_model(
                    train_loader,
                    eval_loader,
                    output_dir="./model_output",
                    out_model=revision_model_name_local,
                    num_epochs=epochs,
                    learning_rate=learning_rate,
                    logging_steps=log_step,
                )

    # ── HuggingFace hub ───────────────────────────────────────────────────────
    if args.hf:
        if args.yolo:
            print("[YOLO] --hf is not supported for YOLO models. Skipping hub download.")
        elif args.best:
            # The ensemble (the default, or --best): every member not yet in the models folder is
            # fetched from the Hub and saved there, where the ensemble reads it (atrium-project#84).
            for rev, member_base in revision_best_models.items():
                member_path = Path(model_dir) / f"model_{rev.replace('.', '')}"
                if member_path.is_dir() and any(member_path.iterdir()):
                    continue
                print(f"Fetching ensemble member {rev} ({member_base}) into {member_path} …")
                member = ImageClassifier(checkpoint=member_base, num_labels=len(categories), store_dir=str(cp_dir))
                member.load_from_hub(config.get("HF", "repo_name"), rev)
                member.save_model(str(member_path))
        else:
            # ----------------------------------------------
            # ----- UNCOMMENT for pushing to HF repo -------
            # ----------------------------------------------
            # print(f"Deleting {args.revision} branch")
            # try:
            #     delete_branch(config.get("HF", "repo_name"), repo_type="model", branch=args.revision,
            #                   token=config.get("HF", "token"))
            # except Exception as e:
            #     print(f"Branch {args.revision} not found or couldn't be deleted. Skipping deletion.")
            #
            # print(f"Creating fresh {args.revision} branch")
            # create_branch(config.get("HF", "repo_name"), repo_type="model", branch=args.revision, exist_ok=True,
            #               token=config.get("HF", "token"))

            # loading from repo
            classifier.load_from_hub(config.get("HF", "repo_name"), args.revision)
            hf_model_name_local = f"model_{args.revision.replace('.', '')}"
            hf_model_path = f"{model_dir}/{hf_model_name_local}"
            classifier.save_model(hf_model_path)
            classifier.load_model(hf_model_path)

    else:
        if not args.average and not args.best:
            classifier.load_model(args.model)

    # ── evaluation ────────────────────────────────────────────────────────────
    if args.eval:
        print(f"\tModel loaded:\t{revision_model_name_local}\t{args.model}")
        print(f"\t*\t--- Evaluating on the test set ({len(testfiles)} images) ---")

        if args.yolo:
            yolo_loader = classifier.create_dataloader(list(testfiles), batch)
            eval_predictions, raw_prediction = classifier.infer_dataloader(yolo_loader, top_N, raw)
        else:
            test_loader = classifier.process_images(testfiles, testLabels, batch, False)
            eval_predictions, raw_prediction = classifier.infer_dataloader(test_loader, top_N, raw)

        test_labels_indices = np.argmax(testLabels, axis=-1).tolist()
        # An unreadable image has no prediction; keep files, predictions and labels paired.
        testfiles, eval_predictions, raw_prediction, test_labels_indices, skipped = keep_readable(
            testfiles, eval_predictions, raw_prediction, test_labels_indices
        )
        for path in skipped:
            _paradata_logger.log_skip(path, "unreadable image")
        _eval_processed = len(testfiles)

        rdf, raw_df = dataframe_results(testfiles, eval_predictions, categories, top_N, raw_prediction)
        number_of_rows = len(rdf.index)

        rdf["TRUE"] = [categories[i] for i in test_labels_indices]
        rdf = rdf.sort_values(["FILE", "PAGE"], ascending=[True, True])
        rdf.to_csv(
            f"{output_dir}/tables/{time_stamp}_{number_of_rows}_{revision_model_name_local}_TOP-{top_N}_EVAL.csv",
            sep=",",
            index=False,
        )
        _paradata_logger.log_success("csv")
        print(f"Evaluation results for TOP-{top_N} predictions are recorded into {output_dir}/tables/ directory")

        if raw:
            raw_df["TRUE"] = [categories[i] for i in test_labels_indices]
            raw_df = raw_df.sort_values(categories, ascending=[False] * len(categories))
            raw_df.to_csv(
                f"{output_dir}/tables/{time_stamp}_{number_of_rows}_{revision_model_name_local}_EVAL_RAW.csv",
                sep=",",
                index=False,
            )
            print(f"RAW Evaluation results are recorded into {output_dir}/tables/ directory")

        confusion_plot(
            eval_predictions,
            test_labels_indices,
            categories,
            revision_model_name_local,
            top_N,
            output_dir=str(output_dir),
        )
        _paradata_logger.log_success("png")

        print(f"\t*\t--- Evaluation of {revision_model_name_local} completed ---")

    # ── model averaging (ViT/CNN only) ────────────────────────────────────────
    if args.average:
        print("\n" + "=" * 60)
        print("AVERAGING EXISTING FOLD MODELS")
        print("=" * 60)

        base_model_for_pattern = None
        for version_key, model_path in revision_to_base_model.items():
            if version_key.rstrip(".") in args.average_pattern:
                base_model_for_pattern = model_path
                break

        if base_model_for_pattern:
            try:
                averaged_path = average_model_weights(
                    model_dir=str(model_dir),
                    model_name_pattern=str(args.average_pattern),
                    base_model=base_model_for_pattern,
                    num_labels=len(categories),
                )
                print(f"Averaged model saved to: {averaged_path}")
            except Exception as e:
                print(f"Error averaging models: {e}")
        else:
            print(f"Could not determine base model for pattern: {args.average_pattern}")

    # ── inference ─────────────────────────────────────────────────────────────
    _total_inputs = _eval_inputs if args.eval else 0  # an evaluation's pages are its inputs

    # PDFs are rendered page by page with the service's renderer (page_inputs.py,
    # atrium-project#72): `-f x.pdf`, and the PDFs of `-d` when `-ff` names pdf. Their pages then
    # take the batch path, as the pages of a directory do.
    import tempfile

    from service.document_json import PageLabelConflict

    _render_root = tempfile.TemporaryDirectory(prefix="page_classification_pdf_")
    pdf_pages = {}  # doc_id -> physical page numbers rendered
    unkeyed = {}  # doc_id -> why a page of its PDF has no record key of its own: no record, exit 1

    def _render(pdf_path):
        _read_inputs.append(pdf_path)
        try:
            doc_id, rendered = render_pdf(pdf_path, Path(_render_root.name) / str(len(pdf_pages)), pages=args.pages)
        except ValueError as exc:
            # A selection past the last page: the service's 422 `pages: …`, here exit 2 (it was a traceback).
            _paradata_logger.fail(f"--pages: {exc}.")
            parser.error(f"--pages: {exc}.")
        pdf_pages[doc_id] = [number for number, _ in rendered]
        _paradata_logger.log_component("pypdfium2")
        print(f"Rendered {len(rendered)} page(s) of {pdf_path} as {doc_id}-<page>.png")
        return [path for _, path in rendered]

    single_pdf = args.file is not None and is_pdf(args.file)
    if args.file is not None and not args.document_json_out and args.document_json_out_dir:
        # -f with the batch flags: the record goes into the directory under its doc_id, and the
        # baseline is taken from --document-json-dir, as a -d run would take it.
        from service.document_json import doc_id_for_document

        _doc = doc_id_for_document(Path(args.file).name) if single_pdf else doc_id_and_page(args.file)[0]
        args.document_json_out = str(Path(args.document_json_out_dir) / f"{_doc}.document.json")
        if not args.document_json and args.document_json_dir:
            candidate = Path(args.document_json_dir) / f"{_doc}.document.json"
            args.document_json = str(candidate) if candidate.is_file() else None

    def _baseline_of(doc_id):
        if single_pdf:
            return args.document_json
        if args.document_json_dir:
            return str(Path(args.document_json_dir) / f"{doc_id}.document.json")
        return None

    def _unreadable_documents():
        """The documents with a page image that could not be read: their records are not written
        (D13, atrium-project#84), as the service refuses such a page; a missing category would read
        as "not selected"."""
        return {
            doc_id_and_page(entry.get("file") or "")[0]
            for entry in getattr(_paradata_logger, "_skipped", [])
            if entry.get("reason") == "unreadable image"
        }

    def _failed_documents():
        """The documents that fail a classification run (exit 1, `action_status: failed`): a page image
        could not be read, or a page has no record key of its own (`unkeyed`)."""
        if args.train or args.eval:
            return set()
        return _unreadable_documents() | set(unkeyed)

    def _write_records(rdf, csv_ref):
        """The records of a batch: a rendered PDF's pages under the record's own page keys
        (a born-digital record's labels, as /predict_document writes them), then the adapter.
        A document with an unreadable page, or with a page whose number is another page's label
        and that has no label of its own, gets no record."""
        failed = _unreadable_documents()
        if failed and "FILE" in rdf.columns:
            for doc_id in sorted(failed):
                _paradata_logger.log_skip(f"{doc_id}.document.json", "a page image could not be read: no record")
                print(f"[record] {doc_id}: a page image could not be read; its record is not written.")
            rdf = rdf[~rdf["FILE"].astype(str).isin(failed)]
        if not (args.document_json_out if single_pdf else args.document_json_out_dir):
            return  # no record asked for
        rows = rdf
        for doc_id, numbers in pdf_pages.items():
            try:
                rows = remap_pages(rows, doc_id, pdf_page_keys(numbers, _baseline_of(doc_id)))
            except PageLabelConflict as exc:
                # As /predict_document's 422 `page_label_conflict` (D13): the category would land on
                # another page, or the record would lack the page.
                rows = rows[rows["FILE"].astype(str) != str(doc_id)]
                if doc_id not in unkeyed:
                    unkeyed[doc_id] = str(exc)
                    _paradata_logger.log_skip(f"{doc_id}.document.json", f"{exc}: no record")
                    print(f"[record] {doc_id}: {exc}; its record is not written.")
        if single_pdf:
            write_document_record(
                rdf=rows,
                document_json=args.document_json,
                document_json_out=args.document_json_out,
                paradata_logger=_paradata_logger,
                strict=args.strict_document_json,
            )
        else:
            write_document_records_dir(
                rdf=rows,
                document_json_dir=args.document_json_dir,
                document_json_out_dir=args.document_json_out_dir,
                paradata_logger=_paradata_logger,
                strict=args.strict_document_json,
            )

    try:
        if args.file is not None and not single_pdf:
            _total_inputs += 1
            _read_inputs.append(args.file)
            if not args.best:
                pred_scores = classifier.top_n_predictions(args.file, top_N)

                labels = [categories[i[0]] for i in pred_scores]
                scores = [round(i[1], 3) for i in pred_scores]

                print(f"File {args.file} predicted:")
                for lab, sc in zip(labels, scores):
                    print(f"\t{lab}:  {round(sc * 100, 2)}%")

                # The same table a -d run writes, one row (atrium-project#72): -f printed only.
                raw_scores = None
                if raw:
                    # --raw for one image too (it was ignored): every category's probability.
                    _, raw_scores = classifier.infer_dataloader(
                        classifier.create_dataloader([args.file], 1), top_N, raw=True
                    )
                single_csv, single_raw = dataframe_results([args.file], [pred_scores], categories, top_N, raw_scores)
                single_csv_path = f"{output_dir}/tables/{time_stamp}_{revision_model_name_local}_TOP-{top_N}.csv"
                single_csv.to_csv(single_csv_path, sep=",", index=False)
                print(f"Results for TOP-{top_N} predictions are recorded into {single_csv_path}")
                if single_raw is not None:
                    raw_path = f"{output_dir}/tables/{time_stamp}_{revision_model_name_local}_RAW.csv"
                    single_raw.to_csv(raw_path, sep=",", index=False)
                    print(f"RAW Results are recorded into {raw_path}")

                if args.document_json_out:
                    # (atrium-project#10, D3) This used to carry its own copy of the
                    # page-suffix regex, so the -f single-image path and the -d batch path
                    # (utils.dataframe_results) were two independent derivations of the
                    # same identity — and the copy here never routed through
                    # canonical_doc_id(), so a multi-dot image name resolved to a doc_id
                    # no other stage in the pipeline writes to. One helper now, and the
                    # int page normalises `_0007` to "7" so both CLI shapes produce the
                    # SAME pages[] key for the same image (the batch path always did).
                    doc_id, page = doc_id_and_page(args.file)
                    page_num = str(page if page is not None else 1)

                    single_rdf = pd.DataFrame(
                        [{"FILE": doc_id, "PAGE": page_num, "CLASS-1": labels[0], "SCORE-1": scores[0]}]
                    )

                    write_document_record(
                        rdf=single_rdf,
                        document_json=args.document_json,
                        document_json_out=args.document_json_out,
                        paradata_logger=_paradata_logger,
                        strict=args.strict_document_json,
                    )

                _paradata_logger.log_success("csv")
            else:
                if args.yolo:
                    print("[YOLO] --best is not supported for YOLO models. Run without --best.")
                else:
                    avg_csv_path = run_best_models(
                        test_images=[args.file],
                        categories=categories,
                        revision_best_models=revision_best_models,
                        model_dir=str(model_dir),
                        cp_dir=str(cp_dir),
                        batch=batch,
                        top_N=args.topn,
                        output_dir=str(output_dir),
                        time_stamp=time_stamp,
                        paradata_logger=_paradata_logger,
                        parallel=args.parallel,
                        save_intermediates=args.save_intermediates,
                        average_best=not args.no_average_best,
                    )

                    if avg_csv_path:
                        avg_df = pd.read_csv(avg_csv_path)
                        print(
                            f"\nFile {args.file} — averaged predictions from {len(revision_best_models)} best models:"
                        )
                        for _, row in avg_df.iterrows():
                            for n in range(1, args.topn + 1):
                                cls_col, scr_col = f"CLASS-{n}", f"SCORE-{n}"
                                if cls_col in avg_df.columns and pd.notna(row.get(cls_col)) and row.get(cls_col) != "":
                                    print(f"\t{row[cls_col]}:  {round(float(row[scr_col]) * 100, 2)}%")

                        if args.document_json_out:
                            write_document_record(
                                rdf=avg_df,
                                document_json=args.document_json,
                                document_json_out=args.document_json_out,
                                paradata_logger=_paradata_logger,
                                strict=args.strict_document_json,
                            )

        if single_pdf or args.dir or args.directory is not None:
            if single_pdf:
                print(f"Starting inference of the pages of {args.file}...")
                test_images = _render(args.file)
            else:
                print(f"Starting inference of {input_dir}, saving results in chunks...")
                if args.inner:
                    found = scrape(input_dir, formats, inner=True)
                else:
                    found = sorted(os.path.join(input_dir, img) for img in os.listdir(input_dir))
                test_images = []
                for path in found:
                    # A PDF is rendered, not opened as an image: in --no-inner mode whatever its
                    # name, otherwise when -ff names pdf.
                    if is_pdf(path) and (not args.inner or PDF_FORMAT in formats):
                        test_images.extend(_render(path))
                    elif Path(path).suffix.lower() != f".{PDF_FORMAT}":
                        test_images.append(path)
                        _read_inputs.append(path)

            _total_inputs = len(test_images)

            if not args.best:
                if not chunked_result_record:  # all at once (no chunking)
                    test_loader = classifier.create_dataloader(test_images, batch)

                    test_predictions, raw_prediction = classifier.infer_dataloader(test_loader, top_N, raw)
                    # An unreadable image has no prediction: record it, and keep the rest paired.
                    kept_images, test_predictions, raw_prediction, _, skipped = keep_readable(
                        test_images, test_predictions, raw_prediction
                    )
                    for path in skipped:
                        _paradata_logger.log_skip(path, "unreadable image")
                    rdf, raw_df = dataframe_results(kept_images, test_predictions, categories, top_N, raw_prediction)

                    _paradata_logger.log_success("csv", len(rdf.index))

                    rdf = rdf.sort_values(["FILE", "PAGE"], ascending=[True, True])
                    top_out_path = f"{output_dir}/tables/{time_stamp}_{revision_model_name_local}_TOP-{top_N}.csv"
                    rdf.to_csv(
                        top_out_path,
                        sep=",",
                        index=False,
                    )
                    print(f"Results for TOP-{top_N} predictions are recorded into {output_dir}/tables/ directory")

                    _write_records(rdf, top_out_path)

                    if raw:
                        raw_df = raw_df.sort_values(["FILE", "PAGE"], ascending=[True, True])
                        raw_df.to_csv(
                            f"{output_dir}/tables/{time_stamp}_{revision_model_name_local}_RAW.csv",
                            sep=",",
                            index=False,
                        )
                        print(f"RAW Results are recorded into {output_dir}/tables/ directory")

                else:  # chunked processing and saving
                    print(f"Starting inference of {input_dir}, saving results in chunks of {chunk_size} images...")

                    total = len(test_images)
                    chunks = math.ceil(total / chunk_size)

                    date_stamp = time.strftime("%Y%m%d")
                    top_out_path = f"{output_dir}/tables/{date_stamp}_{revision_model_name_local}_TOP-{top_N}.csv"
                    raw_out_path = f"{output_dir}/tables/{date_stamp}_{revision_model_name_local}_RAW.csv"
                    # The records are written once, after the last chunk, from every chunk's rows
                    # (D13, atrium-project#84): a document whose pages straddle chunks used to keep the
                    # record an earlier chunk wrote when a later chunk found an unreadable page.
                    record_rows = []

                    for chunk_idx, start in enumerate(range(0, total, chunk_size), start=1):
                        end = min(start + chunk_size, total)
                        chunk_images = test_images[start:end]
                        print(f"Processing images {start + 1}–{end} (chunk {chunk_idx}/{chunks})")

                        test_loader = classifier.create_dataloader(chunk_images, batch)
                        test_predictions, raw_prediction = classifier.infer_dataloader(test_loader, top_N, raw)
                        # An unreadable image has no prediction: record it, and keep the rest paired.
                        kept_images, test_predictions, raw_prediction, _, skipped = keep_readable(
                            chunk_images, test_predictions, raw_prediction
                        )
                        for path in skipped:
                            _paradata_logger.log_skip(path, "unreadable image")

                        rdf_chunk, raw_df_chunk = dataframe_results(
                            kept_images, test_predictions, categories, top_N, raw_prediction
                        )

                        _paradata_logger.log_success("csv", len(rdf_chunk.index))
                        rdf_chunk = rdf_chunk.sort_values(["FILE", "PAGE"], ascending=[True, True])

                        write_header = not os.path.exists(top_out_path)
                        rdf_chunk.to_csv(top_out_path, sep=",", index=False, mode="a", header=write_header)
                        record_rows.append(rdf_chunk)

                        if write_header:
                            print(f"Created and wrote TOP-{top_N} daily file: {top_out_path} (chunk {chunk_idx})")
                        else:
                            print(f"Appended TOP-{top_N} chunk {chunk_idx} to {top_out_path}")

                        if raw:
                            if raw_df_chunk is not None and not raw_df_chunk.empty:
                                raw_df_chunk = raw_df_chunk.sort_values(["FILE", "PAGE"], ascending=[True, True])

                            write_header_raw = not os.path.exists(raw_out_path)
                            raw_df_chunk.to_csv(raw_out_path, sep=",", index=False, mode="a", header=write_header_raw)
                            if write_header_raw:
                                print(f"Created and wrote RAW daily file: {raw_out_path} (chunk {chunk_idx})")
                            else:
                                print(f"Appended RAW chunk {chunk_idx} to {raw_out_path}")

                    if record_rows:
                        all_rows = pd.concat(record_rows, ignore_index=True)
                        _write_records(all_rows.sort_values(["FILE", "PAGE"], ascending=[True, True]), top_out_path)

                    print(f"Processing complete. Daily files are in {output_dir}/tables/:")
                    print(f" - TOP file: {top_out_path}")
                    if raw:
                        print(f" - RAW file: {raw_out_path}")

                    if os.path.exists(top_out_path):
                        final_top_df = pd.read_csv(top_out_path)
                        final_top_df = final_top_df.sort_values(["FILE", "PAGE"], ascending=[True, True])
                        final_top_df.to_csv(top_out_path, sep=",", index=False)
                        print(f"Final TOP-{top_N} daily file sorted by FILE and PAGE.")

                    if raw and os.path.exists(raw_out_path):
                        final_raw_df = pd.read_csv(raw_out_path)
                        final_raw_df = final_raw_df.sort_values(["FILE", "PAGE"], ascending=[True, True])
                        final_raw_df.to_csv(raw_out_path, sep=",", index=False)
                        print("Final RAW daily file sorted by FILE and PAGE, as the TOP file.")

            else:  # args.best == True
                if args.yolo:
                    print("[YOLO] --best is not supported for YOLO models. Run without --best.")
                else:
                    avg_csv_path = run_best_models(
                        test_images=test_images,
                        categories=categories,
                        revision_best_models=revision_best_models,
                        model_dir=str(model_dir),
                        cp_dir=str(cp_dir),
                        batch=batch,
                        top_N=top_N,
                        output_dir=str(output_dir),
                        time_stamp=time_stamp,
                        paradata_logger=_paradata_logger,
                        parallel=args.parallel,
                        save_intermediates=args.save_intermediates,
                        average_best=not args.no_average_best,
                    )
                    if avg_csv_path:
                        print(f"Averaged results for TOP-{top_N} predictions → {avg_csv_path}")
                        avg_df = pd.read_csv(avg_csv_path)

                        _write_records(avg_df, avg_csv_path)

        # A document that failed (no record) fails the run: exit 1, and its paradata say `failed`
        # before they are written (D13; they said `completed`).
        failed = _failed_documents()
        if failed:
            _paradata_logger.fail(
                f"{len(failed)} document(s) failed: {', '.join(sorted(failed))} (skipped_files_detail)"
            )
    except EnsembleMemberError as exc:
        # As the service's request fails: nothing of an incomplete ensemble is a result (D13).
        print(f"[ERROR] {exc}", file=sys.stderr)
        _paradata_logger.fail(str(exc))
        return 1
    except BaseException as exc:
        # Any other way out is a failed run too (a traceback; exit 2 for --pages past the last page).
        if _paradata_logger.action_status != FAILED:
            _paradata_logger.fail(str(exc) or type(exc).__name__)
        raise
    finally:
        _name_run_files(_paradata_logger, _read_inputs, output_dir, _run_started)
        # An evaluation counts the pages it scored, not the tables and plots it wrote.
        _paradata_logger.finalize(_total_inputs, _eval_processed if args.eval else None)
        _render_root.cleanup()

    return 1 if failed else 0


def _name_run_files(logger, inputs, output_dir, since: float) -> None:
    """Name the files a run read and wrote, by file name and SHA-512, never by path (atrium-project#84
    decision 1): the images and PDFs it read (`inputs`), and the files it wrote under the results folder
    (`output_dir`: tables, statistics, plots) since it started. The paradata folder and the records
    (`*.document.json`, named by their distribution, `atrium/document-json`) are left out."""
    logger.add_input_files(*[p for p in dict.fromkeys(inputs) if p and os.path.isfile(p)])
    root = Path(output_dir)
    written = []
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            parts = path.relative_to(root).parts
            if (
                path.is_file()
                and "paradata" not in parts
                and not any(part.startswith(".") for part in parts)
                and not path.name.endswith(".document.json")
                and path.stat().st_mtime >= since - 1.0
            ):
                written.append(path)
    logger.add_output_files(*written)


if __name__ == "__main__":
    raise SystemExit(main())
