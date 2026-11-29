#!/usr/bin/env python3
"""decide_pages.py — decision models on page images (issue #58, track 1; ufal/atrium-project#83).

Parked during the AMČR pilot: not part of the pipeline or the service. An experiment CLI: it sends page
images to a decision model served at ``POST /v1/systemone`` (``decision_client.py``) and writes the
model's answers. The model runs on the server, so this needs no torch: it runs in the repository's own
environment. The input is the page image only; no file name, label or text goes with it.

The tasks (the #58 plan), each asking one or two question sets of ``decisions/``:

* **b1** — ``page_category``: the 11 labels, standalone, one ``choice`` over
  ``model_registry.CATEGORIES``, each label described by its ``atrium_vocab`` definition. The control.
* **b2** — ``page_category`` behind the classifier: the classifier answers every page (a ``run.py --raw``
  table); a page whose top-1 probability is below ``--tau`` goes to the decision model, which chooses
  among the classifier's top 3 only. The table's ``CLASS-1`` is the cascade's answer for every page.
* **b3** — ``page_processors``: seven yes/no *elements* (printed text, handwriting, table or form,
  filled-in fields, photograph, drawing, stamp) and ``primary_processor``, the further processor that
  would matter most. The four *suggested processors* (``PROCESSORS``: OCR, HTR, table/form extraction,
  graphics extraction) are computed from the elements in code, P = the largest P of their elements
  (``PROCESSOR_ELEMENTS``). They are a research signal and never route a page: in the AMČR pipeline a
  page goes to the ATR on digital-convert's verdict, and page categories route nothing. Scored against
  what the true label implies (``element_gold``, ``PROCESSOR_GOLD``, ``PRIMARY_GOLD``).
* **b4** — ``page_condition``: fifteen yes/no *defects* in three aspects (``DEFECTS``: the paper, the
  content, the capture), the ``orientation`` of the main text, and three ``score`` questions from 0
  (none) to 4 (severe). The per-aspect means of the defect probabilities are computed in the table as a
  check on the model's own scores, never in their place.
* **triage** — b3 and b4 in one request: one prefill of the image for 27 questions.

The page condition has no gold in the dataset. ``data_scripts/degrade_pages.py`` makes controlled
copies of clean pages and a manifest; ``--degradations <manifest>`` reads the pages from it, and the
summary reports, per injected defect, the paired change of its probability against the original page.

**Formats.** The question sets are generated, never hand-edited: ``--write-question-sets`` writes
``decisions/page_category.v1.json``, ``decisions/page_processors.v1.json`` and
``decisions/page_condition.v1.json`` in the layout of ``decisions/question_set.schema.json``. A run
writes into ``--out-dir``:

* ``<set>.v<N>.page.answers.jsonl`` — per set asked, one answers document per image
  (``decisions/answers.schema.json``): the subject (the dataset, the image's file name and SHA-512) and
  the model's probabilities. Nothing else: no model, server, status, latency or path;
* ``DECIDE_RAW.csv`` — the evaluation view, rebuilt from the answers, the classifier's table and the
  labels at the end of every run (``FILE``, ``PAGE``, ``TRUE``, ``CLASS-1`` as every result table here);
* ``DECIDE_RAW.summary.json`` — the task's figures over the table, and this run's requests: where they
  were served, statuses, latency and input tokens;
* ``paradata/`` — the run (paradata 3.0, as atrium-project#84 decisions 1, 2 and 4 set it): only what
  shaped the answers in ``config``, the sets and the selection rule in ``parameters``, the
  ``--per-label`` draw in ``limits`` (``sampled``), every file read and written by name and SHA-512.

A page whose request fails gets no answers; it is listed in the paradata, the run goes on and exits 1
at the end, and ``--resume`` asks only the pages still missing. One image size per run: a size sweep is
one run per ``--max-side``. Typical runs, from the repository root::

    python3 decide_pages.py --write-question-sets
    # Phase A smoke: 3 public sample pages per label
    python3 decide_pages.py --task b1 --dir small_data_samples --per-label 3 --max-side 768
    # B1 on the fold-1 dev partition, staged with data_scripts/stage_fold_pages.py
    python3 decide_pages.py --task b1 --folds_csv licensed_crossval_folds.csv --fold fold1 --part dev \\
        --root stage/fold1_dev
    # B2 behind a classifier run of the same pages
    python3 decide_pages.py --task b2 --dir stage/fold1_dev --cnn-raw result/tables/<stamp>_EVAL_RAW.csv --tau 0.9
    # Triage (B3 + B4) on the public samples, and on degraded copies of them
    python3 decide_pages.py --task triage --dir small_data_samples --per-label 3
    python3 data_scripts/degrade_pages.py --dir small_data_samples --per-label 2 --out stage/degraded
    python3 decide_pages.py --task b4 --degradations stage/degraded/degradations.csv

``--url``, ``--model`` and ``--timeout`` default to ``DECISION_MODEL_URL``, ``DECISION_MODEL_NAME`` and
``DECISION_TIMEOUT_S``. Which archive data may be sent to which server is settled on
ufal/atrium-project#83; the public ``small_data_samples`` may go anywhere.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import decision_client as dc
from model_registry import CATEGORIES

REPO_ROOT = Path(__file__).resolve().parent
QUESTION_DIR = REPO_ROOT / "decisions"
PAGE_SET_FILE = QUESTION_DIR / "page_category.v1.json"
PROCESSOR_SET_FILE = QUESTION_DIR / "page_processors.v1.json"
CONDITION_SET_FILE = QUESTION_DIR / "page_condition.v1.json"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
TASKS = ("b1", "b2", "b3", "b4", "triage")

SET_FORMAT = "atrium-decision-set/1"
ANSWERS_FORMAT = "atrium-decisions/1"
GENERATED_BY = "decide_pages.py --write-question-sets"
VIEW = "page"
#: The question sets, their versions and files, and the sets each task asks (in request order).
SET_VERSIONS: Dict[str, int] = {"page_category": 1, "page_processors": 1, "page_condition": 1}
SET_FILES: Dict[str, Path] = {
    "page_category": PAGE_SET_FILE,
    "page_processors": PROCESSOR_SET_FILE,
    "page_condition": CONDITION_SET_FILE,
}
TASK_SETS: Dict[str, Tuple[str, ...]] = {
    "b1": ("page_category",),
    "b2": ("page_category",),
    "b3": ("page_processors",),
    "b4": ("page_condition",),
    "triage": ("page_processors", "page_condition"),
}
#: The published page dataset (LINDAT/CLARIAH-CZ, CC BY-NC 4.0): the default ``--dataset``.
DATASET_PID = "http://hdl.handle.net/20.500.12800/1-6184"
#: The ``--dataset`` of degraded copies: their manifest, an input of the run, names each original.
SYNTHETIC_DATASET = "data_scripts/degrade_pages.py copies"
TABLE_NAME = "DECIDE_RAW.csv"
SUMMARY_NAME = "DECIDE_RAW.summary.json"

#: What the state says about every page. No file name or label is sent with it.
PAGE_STATE = {
    "task": "Decide about the attached image of one scanned page.",
    "collection": "archaeological reports and related material from Czech archives, 1920–2020",
}

PAGE_INSTRUCTIONS = "Which category best describes the attached page image?"

# ── B3: elements and suggested processors ─────────────────────────────────────────────────────

#: What can be on a page. A page may carry any number of them.
ELEMENTS: Dict[str, str] = {
    "has_printed_text": "Does the page carry printed or machine-typed text (body text, headings, captions or labels)?",
    "has_handwriting": "Does the page carry handwritten text or numbers (notes, labels or filled-in entries)?",
    "has_table_form": "Is any part of the page a table, a form, a ledger grid or a tabular legend?",
    "has_filled_fields": "Does the page have form fields, blanks or stamp boxes filled in by hand or by typewriter?",
    "has_photo": "Does the page show a photograph or a photographic cutout?",
    "has_drawing": "Does the page show a drawing, map, plan, section or schematic?",
    "has_stamp": "Does the page carry a stamp or seal impression?",
}

#: The four further processors a page could suggest, and what each one is for. A research signal:
#: none of them routes a page. In the AMČR pipeline a page goes to the ATR on digital-convert's verdict
#: for that page, and page categories route nothing (ufal/atrium-project#84, H3 and D33).
PROCESSORS: Dict[str, str] = {
    "ocr": "printed or machine-typed text recognition: the page is mainly printed or typed text",
    "htr": "handwritten text recognition: the page is mainly handwritten text",
    "tables": "table or form extraction: the page is mainly a table, a form, a ledger or a filled-in stamp",
    "graphics": "graphics detection and extraction: the page is mainly photographs, drawings, maps or plans",
}
PRIMARY_INSTRUCTIONS = "Which further processor matters most for this page?"
SUGGESTED_NOTE = (
    "A research signal, never a route: a suggested processor is on when any of its elements is present "
    "(P = the largest of their P). In the AMČR pipeline a page digital-convert cannot read goes to the ATR, "
    "and its whole document with it (atrium-project#84 decision 3); neither page categories nor these "
    "suggestions route a page."
)

#: A suggested processor is on when any of its elements is present (P = the largest of their P).
#: A stamp goes with tables and forms: an archive stamp is a small form with filled-in fields.
PROCESSOR_ELEMENTS: Dict[str, Tuple[str, ...]] = {
    "ocr": ("has_printed_text",),
    "htr": ("has_handwriting",),
    "tables": ("has_table_form", "has_filled_fields", "has_stamp"),
    "graphics": ("has_photo", "has_drawing"),
}

#: The processors each true label implies: the hub's "What each category suggests doing next"
#: (docs_site/workflows/page-classification.md). Captions on DRAW/PHOTO pages ("through OCR, if
#: any") are not in it: the label does not say whether there is one.
PROCESSOR_GOLD: Dict[str, Tuple[str, ...]] = {
    "ocr": ("TEXT", "TEXT_P", "TEXT_T", "LINE_P", "LINE_T"),
    "htr": ("TEXT", "TEXT_HW", "LINE_HW"),
    "tables": ("LINE_HW", "LINE_P", "LINE_T", "DRAW_L", "PHOTO_L"),
    "graphics": ("DRAW", "DRAW_L", "PHOTO", "PHOTO_L"),
}

#: The processor that matters most, per true label. Where the next-step table names two equally
#: (TEXT: OCR and HTR; DRAW_L/PHOTO_L: graphics and tables), either answer counts.
PRIMARY_GOLD: Dict[str, Tuple[str, ...]] = {
    "TEXT_P": ("ocr",),
    "TEXT_T": ("ocr",),
    "TEXT_HW": ("htr",),
    "TEXT": ("ocr", "htr"),
    "LINE_P": ("tables",),
    "LINE_T": ("tables",),
    "LINE_HW": ("tables",),
    "DRAW": ("graphics",),
    "PHOTO": ("graphics",),
    "DRAW_L": ("graphics", "tables"),
    "PHOTO_L": ("graphics", "tables"),
}

# ── B4: condition ─────────────────────────────────────────────────────────────────────────────

#: The defects, by aspect: the paper itself, the content written or printed on it, and the capture.
DEFECTS: Dict[str, Dict[str, str]] = {
    "paper": {
        "stained": "Is the paper stained or soiled (spots, smears, rust or ink marks that are not part of the content)?",
        "yellowed": "Is the paper yellowed, browned or discoloured with age?",
        "torn_edges": "Are the paper's edges torn, frayed or ragged?",
        "water_damage": "Does the paper show water damage (tide lines, rippling or washed-out patches)?",
        "folds_creases": "Does the paper show folds, creases or wrinkles?",
        "holes_missing": "Are pieces of the paper missing (holes, lost corners or torn-away parts)?",
        "foxing_mould": "Does the paper show foxing or mould (small brown spots or fuzzy patches)?",
    },
    "content": {
        "faint_ink": "Is the ink or print faint or faded, hard to make out against the paper?",
        "bleed_through": "Does writing or print from the other side of the sheet show through?",
        "smudged_ink": "Is the ink smudged, blotted or smeared over the text?",
    },
    "capture": {
        "skewed": "Is the page or its text lines tilted by a few degrees in the image?",
        "rotated_text": "Does any text on the page run sideways or upside down?",
        "blurred": "Is the image blurred or out of focus?",
        "cropped": "Is part of the page or its content cut off at an edge of the image?",
        "uneven_light": "Is the lighting uneven (shadows, glare, a dark binding edge or a curved page)?",
    },
}
DEFECT_IDS: Tuple[str, ...] = tuple(d for group in DEFECTS.values() for d in group)

ORIENTATIONS: Dict[str, str] = {
    "upright": "text lines run left to right, the right way up",
    "cw90": "the page is turned a quarter clockwise: text lines run from top to bottom",
    "upside_down": "the page is upside down: text lines run right to left with letters inverted",
    "ccw90": "the page is turned a quarter counter-clockwise: text lines run from bottom to top",
    "unclear": "there is no text, or which way up it is cannot be told",
}
ORIENTATION_INSTRUCTIONS = "Which way up is the page's main text in the image?"

#: The three condition scores, 0 (none) to 4 (severe): instructions and level descriptions.
SCORES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "paper_condition": (
        "How damaged is the paper itself?",
        (
            "intact: clean, whole and flat paper",
            "slight: minor discolouration, small spots or creases",
            "moderate: clear staining, yellowing, folds or frayed edges",
            "heavy: large stains, tears, water damage or missing pieces",
            "severe: the sheet is broken, lost or ruined in large part",
        ),
    ),
    "content_condition": (
        "How damaged is the content (the text and the images) on the page?",
        (
            "intact: everything is crisp and legible",
            "slight: a few faint or smudged spots, everything still legible",
            "moderate: parts are faint, smudged or show-through, readable with effort",
            "heavy: much of the content is hard to read or partly lost",
            "severe: most of the content is illegible or lost",
        ),
    ),
    "overall_damage": (
        "Overall, how damaged is this page as an input for text and image extraction "
        "(the paper, the content and the scan together)?",
        (
            "none: a clean page and a clean scan",
            "slight: small flaws that will not hinder extraction",
            "moderate: flaws that will cause some extraction errors",
            "heavy: flaws that will cause many extraction errors",
            "severe: extraction is unlikely to work; restore or re-scan first",
        ),
    ),
}
SCORE_MAX = 4

#: The defects data_scripts/degrade_pages.py can inject, i.e. the ones with synthetic gold.
SYNTHETIC_DEFECTS = ("rotated_text", "skewed", "yellowed", "faint_ink", "blurred", "cropped", "uneven_light")

#: Labels whose orientation can be judged from text (DRAW/PHOTO pages may carry none).
TEXT_LABELS = ("LINE_HW", "LINE_P", "LINE_T", "TEXT", "TEXT_HW", "TEXT_P", "TEXT_T")


# ── question sets ─────────────────────────────────────────────────────────────────────────────


def category_definitions() -> Dict[str, str]:
    """The 11 labels in ``CATEGORIES`` order, each with its ``atrium_vocab`` definition."""
    import atrium_vocab  # noqa: PLC0415 — the shared vocabulary module, vendored from the hub

    concepts = atrium_vocab.CONCEPTS["page-category"]
    missing = [label for label in CATEGORIES if label not in concepts]
    if missing:
        raise SystemExit(f"atrium_vocab has no definition for {missing}; re-vendor the shared files")
    return {label: concepts[label]["definition"]["en"] for label in CATEGORIES}


@functools.lru_cache(maxsize=1)
def element_gold() -> Dict[str, Dict[str, List[str]]]:
    """Per element, the labels that imply it ``present`` and those that rule it out (``absent``).

    Present: the hub vocabulary's page-category collections (printed ∪ typed, handwritten, tabular;
    the PHOTO and DRAW members of graphical). Absent: only the labels whose definition says "only …"
    (TEXT_HW, TEXT_P, TEXT_T: one kind of text, non-tabular). Every other label leaves the element
    unknown, and filled-in fields and stamps are unknown on every label: a label names the page's
    dominant content, not all of it."""
    import atrium_vocab  # noqa: PLC0415

    collections = atrium_vocab.COLLECTIONS["page-category"]
    definitions = category_definitions()
    only = {label for label, text in definitions.items() if text.lower().startswith("only ")}
    graphical = collections["graphical"]["members"]
    present: Dict[str, set] = {
        "has_printed_text": set(collections["printed"]["members"]) | set(collections["typed"]["members"]),
        "has_handwriting": set(collections["handwritten"]["members"]),
        "has_table_form": set(collections["tabular"]["members"]),
        "has_filled_fields": set(),
        "has_photo": {m for m in graphical if m.startswith("PHOTO")},
        "has_drawing": {m for m in graphical if m.startswith("DRAW")},
        "has_stamp": set(),
    }
    out: Dict[str, Dict[str, List[str]]] = {}
    for element in ELEMENTS:
        positives = present[element]
        absent = sorted(only - positives) if positives else []
        out[element] = {"present": sorted(positives), "absent": absent}
    return out


def gold_of(element_table: Mapping[str, Mapping[str, Sequence[str]]], element: str, label: str) -> str:
    """``"1"``, ``"0"`` or ``""`` (unknown) for *element* on a page whose true label is *label*."""
    entry = element_table[element]
    if label in entry["present"]:
        return "1"
    if label in entry["absent"]:
        return "0"
    return ""


def page_questions(labels: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """The ``page_category`` choice, over all 11 labels or over *labels* (B2's top 3)."""
    definitions = category_definitions()
    offered = list(labels) if labels else list(CATEGORIES)
    return dc.questions({"page_category": dc.choice(PAGE_INSTRUCTIONS, {k: definitions[k] for k in offered})})


def processor_questions() -> Dict[str, Dict[str, Any]]:
    """B3: the seven elements and the primary processor."""
    items: Dict[str, Dict[str, Any]] = {element: dc.noul(text) for element, text in ELEMENTS.items()}
    items["primary_processor"] = dc.choice(PRIMARY_INSTRUCTIONS, PROCESSORS)
    return dc.questions(items)


def condition_questions() -> Dict[str, Dict[str, Any]]:
    """B4: the fifteen defects, the orientation and the three condition scores."""
    items: Dict[str, Dict[str, Any]] = {
        defect: dc.noul(text) for group in DEFECTS.values() for defect, text in group.items()
    }
    items["orientation"] = dc.choice(ORIENTATION_INSTRUCTIONS, ORIENTATIONS)
    for qid, (instructions, levels) in SCORES.items():
        items[qid] = dc.score(instructions, levels)
    return dc.questions(items)


#: The questions of each set, as its single view sends them.
SET_QUESTIONS = {
    "page_category": page_questions,
    "page_processors": processor_questions,
    "page_condition": condition_questions,
}


def task_questions(task: str) -> Dict[str, Dict[str, Any]]:
    """The question set one request of *task* carries (b2 narrows the choice per page)."""
    merged: Dict[str, Dict[str, Any]] = {}
    for name in TASK_SETS[task]:
        merged.update(SET_QUESTIONS[name]())
    return dc.questions(merged)


def canonical_sha512(value: Any) -> str:
    """SHA-512 of the canonical JSON of *value*: sorted keys, no spaces, UTF-8."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha512(text.encode("utf-8")).hexdigest()


def page_view(questions: Mapping[str, Any]) -> Dict[str, Any]:
    """The one view of a page set: one page image, the state and the questions as sent, and their digest."""
    return {
        "level": "page",
        "modality": "image",
        "inputs": ["page_image"],
        "state": dict(PAGE_STATE),
        "questions": dict(questions),
        "digest": canonical_sha512({"state": PAGE_STATE, "questions": questions}),
    }


def question_sets() -> Dict[Path, Dict[str, Any]]:
    """The committed question-set files, as they should read (``decisions/question_set.schema.json``)."""
    import atrium_vocab  # noqa: PLC0415

    scheme = {"name": "page-category", "uri": atrium_vocab.scheme_uri("page-category"), "path": "atrium_vocab.py"}

    def header(name: str, aspect: str) -> Dict[str, Any]:
        return {
            "format": SET_FORMAT,
            "name": name,
            "version": SET_VERSIONS[name],
            "status": "draft",
            "generated_by": GENERATED_BY,
            "aspect": aspect,
        }

    return {
        PAGE_SET_FILE: {
            **header("page_category", "form"),
            "sources": [
                {
                    **scheme,
                    "description": "the labels in model_registry.CATEGORIES order, each with its English definition",
                }
            ],
            "options": {
                "page_category": {
                    label: {"uri": atrium_vocab.concept_uri("page-category", label)} for label in CATEGORIES
                }
            },
            "views": {VIEW: page_view(page_questions())},
        },
        PROCESSOR_SET_FILE: {
            **header("page_processors", "form"),
            "sources": [
                {
                    **scheme,
                    "description": (
                        "the elements' gold from the scheme's collections; the processors' gold from the hub's "
                        "'What each category suggests doing next'"
                    ),
                }
            ],
            "views": {VIEW: page_view(processor_questions())},
            "suggested_processors": {
                "note": SUGGESTED_NOTE,
                "elements": {processor: list(elements) for processor, elements in PROCESSOR_ELEMENTS.items()},
            },
            "gold": {
                "elements": element_gold(),
                "processors": {processor: list(labels) for processor, labels in PROCESSOR_GOLD.items()},
                "primary_processor": {label: list(processors) for label, processors in PRIMARY_GOLD.items()},
            },
        },
        CONDITION_SET_FILE: {
            **header("page_condition", "condition"),
            "sources": [
                {
                    "name": "decide_pages.py",
                    "path": "decide_pages.py",
                    "description": "the defects by aspect, the orientation and the three condition scores (#58, B4)",
                }
            ],
            "views": {VIEW: page_view(condition_questions())},
            "aspects": {aspect: list(group) for aspect, group in DEFECTS.items()},
            "score_range": [0, SCORE_MAX],
            "gold": {
                "synthetic": list(SYNTHETIC_DEFECTS) + ["orientation"],
                "synthetic_from": "data_scripts/degrade_pages.py",
                "annotation_only": [d for d in DEFECT_IDS if d not in SYNTHETIC_DEFECTS] + list(SCORES),
            },
        },
    }


def render_question_set(content: Mapping[str, Any]) -> str:
    """One question set as its file's text, in one fixed form, so the drift test can compare the
    committed file with the generator byte for byte."""
    return json.dumps(content, indent=2, ensure_ascii=False) + "\n"


def write_question_sets() -> List[Path]:
    """Regenerate every file of ``question_sets()`` under ``decisions/`` (``--write-question-sets``);
    returns the paths written."""
    QUESTION_DIR.mkdir(exist_ok=True)
    written = []
    for path, content in question_sets().items():
        path.write_text(render_question_set(content), encoding="utf-8")
        written.append(path)
    return written


# ── inputs ────────────────────────────────────────────────────────────────────────────────────

#: One page to decide: the image and its true label.
Page = Tuple[Path, str]


def pages_from_dir(root: Path) -> List[Page]:
    """``(image, true label)`` for every image in a ``<root>/<CATEGORY>/`` folder named after a label."""
    pages = []
    for label in CATEGORIES:
        folder = root / label
        if folder.is_dir():
            pages += [(p, label) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
    return pages


def pages_from_folds(folds_csv: Path, fold: str, part: str, root: Path) -> List[Page]:
    """The pages of one fold partition, in the layout ``data_scripts/stage_fold_pages.py`` writes."""
    sys.path.insert(0, str(REPO_ROOT / "data_scripts"))
    from stage_fold_pages import wanted_pages  # noqa: PLC0415

    pages, absent = [], 0
    for name, label in sorted(wanted_pages(folds_csv, fold, part).items()):
        path = root / label / name
        if path.is_file():
            pages.append((path, label))
        else:
            absent += 1
    if absent:
        print(f"NOTE: {absent} {fold} {part} pages are not under {root}; left out", file=sys.stderr)
    return pages


MANIFEST_COLUMNS = ("image", "source", "label", "defect", "level", "orientation", "params")


def read_degradations(manifest: Path) -> Tuple[List[Page], Dict[Path, Dict[str, str]]]:
    """The pages of a ``degrade_pages.py`` manifest and, per image, its degradation.

    ``image`` and ``source`` are relative to the manifest's folder (or absolute). The page key
    (``FILE``, ``PAGE``) is the source's, so a degraded copy pairs with its original."""
    base = manifest.parent
    pages: List[Page] = []
    variants: Dict[Path, Dict[str, str]] = {}
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        absent = set(MANIFEST_COLUMNS) - set(reader.fieldnames or ())
        if absent:
            raise SystemExit(f"{manifest}: not a degradation manifest (no column {sorted(absent)})")
        for row in reader:
            image = Path(row["image"]) if Path(row["image"]).is_absolute() else base / row["image"]
            source = Path(row["source"]) if Path(row["source"]).is_absolute() else base / row["source"]
            if row["label"] not in CATEGORIES:
                raise SystemExit(f"{manifest}: unknown label {row['label']!r}")
            pages.append((image, row["label"]))
            variants[image] = {
                "VARIANT": row["defect"] or "original",
                "LEVEL": row["level"],
                "SOURCE": _relative(source),
                "GOLD_orientation": row["orientation"] or "upright",
                "_source_path": str(source),
            }
    return pages, variants


def sample_per_label(pages: Sequence[Page], n: int, seed: int) -> List[Page]:
    """At most *n* pages per label, drawn with *seed* from the name-sorted list (reproducible)."""
    rng = random.Random(seed)
    by_label: Dict[str, List[Page]] = {}
    for page in sorted(pages, key=lambda item: (item[1], item[0].name)):
        by_label.setdefault(page[1], []).append(page)
    picked = []
    for label in CATEGORIES:
        group = by_label.get(label, [])
        picked += group if len(group) <= n else sorted(rng.sample(group, n), key=lambda item: item[0].name)
    return picked


def page_key(path: Path) -> Tuple[str, str]:
    """``(FILE, PAGE)`` as every results table of this repository names a page."""
    from utils import doc_id_and_page  # noqa: PLC0415 — utils pulls pandas and matplotlib

    document, page = doc_id_and_page(path)
    return document, str(page if page is not None else 1)


def read_cnn_raw(path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    """``(FILE, PAGE) -> {label: p}`` from a ``run.py --raw`` table (one column per label)."""
    table: Dict[Tuple[str, str], Dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        absent = {"FILE", "PAGE", *CATEGORIES} - set(reader.fieldnames or ())
        if absent:
            raise SystemExit(f"{path}: not a RAW table (no column {sorted(absent)})")
        for row in reader:
            table[(row["FILE"], str(row["PAGE"]))] = {label: float(row[label]) for label in CATEGORIES}
    return table


def top_n(probabilities: Mapping[str, float], n: int = 3) -> List[str]:
    """The *n* most probable labels, best first; a tie goes to the earlier label of ``CATEGORIES``,
    so B2 offers the same options on every run."""
    return sorted(probabilities, key=lambda label: (-probabilities[label], CATEGORIES.index(label)))[:n]


# ── the run ───────────────────────────────────────────────────────────────────────────────────


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha512_file(path: Path) -> str:
    """SHA-512 of a file's bytes, read in blocks."""
    digest = hashlib.sha512()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def answers_path(out_dir: Path, name: str) -> Path:
    """Where a run writes its answers to set *name*: ``<name>.v<N>.page.answers.jsonl``."""
    return Path(out_dir) / f"{name}.v{SET_VERSIONS[name]}.{VIEW}.answers.jsonl"


def answer_json(answer: dc.Answer, offered: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One answer as ``decisions/answers.schema.json`` keeps it: the probabilities and what they give."""
    if answer.type == "choice":
        out: Dict[str, Any] = {"choice": answer.choice, "probabilities": dict(answer.probabilities)}
        if offered is not None:
            out["offered"] = list(offered)
        return out
    if answer.type == "score":
        return {"score": round(float(answer.score), 4), "probabilities": dict(answer.probabilities)}
    return {"p_true": answer.p_true}


def answers_document(subject: Mapping[str, Any], name: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """One subject's answers to set *name* (``decisions/answers.schema.json``)."""
    return {
        "format": ANSWERS_FORMAT,
        "subject": dict(subject),
        "set": {"name": name, "version": SET_VERSIONS[name], "view": VIEW},
        "pages": [dict(row) for row in rows],
    }


@dataclass
class PageOutcome:
    """One page: the request sent (``None`` when none was), the answers per set, why the page was
    asked when not every page is, and why it failed."""

    decision: Optional[dc.Decision] = None
    answers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    selected_by: List[str] = field(default_factory=list)
    failure: Optional[str] = None


def decide_page(
    client: dc.DecisionClient,
    task: str,
    path: Path,
    max_side: int,
    cnn: Optional[Mapping[str, float]] = None,
    tau: Optional[float] = None,
) -> PageOutcome:
    """Ask the model about one page. Never raises for a server problem: the outcome carries it."""
    offered: Optional[List[str]] = None
    selected_by: List[str] = []
    if task == "b2":
        if cnn is None:
            return PageOutcome(failure="no row in the classifier's table")
        if cnn[top_n(cnn, 1)[0]] >= tau:
            return PageOutcome()  # not selected: the classifier's answer stands
        offered, selected_by = top_n(cnn, 3), ["below_tau"]
        questions = page_questions(offered)
    else:
        questions = task_questions(task)
    d = client.decide(PAGE_STATE, questions, images=[path], max_side=max_side)
    if not d.ok:
        return PageOutcome(decision=d, failure=f"{d.status}: {d.error or 'no answer'}")
    answers = {
        name: {qid: answer_json(d.answers[qid], offered) for qid in SET_QUESTIONS[name]()} for name in TASK_SETS[task]
    }
    return PageOutcome(decision=d, answers=answers, selected_by=selected_by)


@dataclass
class RunOutcome:
    """What one run did. The requests' statuses, latencies and input tokens are this run's only."""

    statuses: Counter = field(default_factory=Counter)
    latencies: List[float] = field(default_factory=list)
    tokens: List[float] = field(default_factory=list)
    answered: int = 0
    not_selected: int = 0
    resumed: int = 0
    failed: List[Tuple[Path, str]] = field(default_factory=list)
    written: List[Path] = field(default_factory=list)


def done_items(out_dir: Path, task: str) -> set:
    """The images every set of *task* already has answers for in *out_dir* (``--resume``)."""
    per_set = []
    for name in TASK_SETS[task]:
        items = set()
        path = answers_path(out_dir, name)
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.add(json.loads(line)["subject"]["item"])
        per_set.append(items)
    return set.intersection(*per_set) if per_set else set()


def run(
    client: dc.DecisionClient,
    task: str,
    pages: Sequence[Page],
    max_side: int,
    out_dir: Path,
    *,
    dataset: str = DATASET_PID,
    resume: bool = False,
    cnn_raw: Optional[Mapping[Tuple[str, str], Mapping[str, float]]] = None,
    tau: Optional[float] = None,
    progress: bool = True,
) -> RunOutcome:
    """Ask about every page at one image size; each answer is appended to its set's answers file as
    it comes. A failed page gets no answers and the run goes on."""
    out_dir = Path(out_dir)
    paths = [answers_path(out_dir, name) for name in TASK_SETS[task]]
    if not resume and any(path.exists() for path in paths):
        raise SystemExit(f"{out_dir} already holds answers; pass --resume to continue them or choose another --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = done_items(out_dir, task) if resume else set()
    outcome = RunOutcome(written=paths)
    handles = {name: path.open("a", encoding="utf-8") for name, path in zip(TASK_SETS[task], paths)}
    try:
        for index, (path, _label) in enumerate(pages, start=1):
            if path.name in done:
                outcome.resumed += 1
                continue
            cnn = cnn_raw.get(page_key(path)) if cnn_raw is not None else None
            page = decide_page(client, task, path, max_side, cnn, tau)
            d = page.decision
            if d is not None:
                outcome.statuses[d.status] += 1
                if d.ok and d.latency_ms is not None:
                    outcome.latencies.append(float(d.latency_ms))
                if d.input_tokens is not None:
                    outcome.tokens.append(float(d.input_tokens))
            if page.failure:
                outcome.failed.append((path, page.failure))
                shown = page.failure
            elif not page.answers:
                outcome.not_selected += 1
                shown = "not selected"
            else:
                subject = {"dataset": dataset, "item": path.name, "sha512": sha512_file(path)}
                row: Dict[str, Any] = {"page_index": 1}
                if page.selected_by:
                    row["selected_by"] = list(page.selected_by)
                for name, answers in page.answers.items():
                    document = answers_document(subject, name, [{**row, "answers": answers}])
                    handles[name].write(json.dumps(document, ensure_ascii=False) + "\n")
                    handles[name].flush()
                outcome.answered += 1
                shown = "answered"
            if progress:
                print(f"[{index}/{len(pages)}] {path.name}: {shown}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    return outcome


# ── the evaluation table, rebuilt from the answers ────────────────────────────────────────────


def read_answers(out_dir: Path, task: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """``item -> set name -> its page row`` from the answers files of *task* in *out_dir*."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name in TASK_SETS[task]:
        path = answers_path(out_dir, name)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                document = json.loads(line)
                out.setdefault(document["subject"]["item"], {})[name] = document["pages"][0]
    return out


BASE_COLUMNS = ["FILE", "PAGE", "TRUE"]
VARIANT_COLUMNS = ["VARIANT", "LEVEL", "SOURCE"]
INDEX_COLUMNS = ["paper_index", "content_index", "capture_index", "damage_index"]


def processor_columns() -> List[str]:
    """The B3 columns of a row: each element and each suggested processor with its gold, then the
    primary processor, its probabilities, its gold and its lane."""
    elements = [col for element in ELEMENTS for col in (f"P_{element}", f"GOLD_{element}")]
    processors = [col for p in PROCESSORS for col in (f"P_processor_{p}", f"GOLD_processor_{p}")]
    primary = ["primary_processor"] + [f"P_primary_{p}" for p in PROCESSORS] + ["GOLD_primary", "lane"]
    return elements + processors + primary


def condition_columns() -> List[str]:
    """The B4 columns of a row: the defects, the orientation with its gold, the three scores and
    ``damage_score``, then the check indices."""
    defects = [f"P_{defect}" for defect in DEFECT_IDS]
    orientation = ["orientation"] + [f"P_orient_{o}" for o in ORIENTATIONS] + ["GOLD_orientation"]
    scores = [f"E_{qid}" for qid in SCORES] + ["damage_score"]
    return defects + orientation + scores + INDEX_COLUMNS


def columns_for(task: str) -> List[str]:
    """The header of a *task*'s ``DECIDE_RAW.csv``. ``ITEM`` names the image the answers are about."""
    if task in ("b3", "b4", "triage"):
        middle = (processor_columns() if task in ("b3", "triage") else []) + (
            condition_columns() if task in ("b4", "triage") else []
        )
        return BASE_COLUMNS + VARIANT_COLUMNS + middle + ["ITEM"]
    probs = [f"P_{label}" for label in CATEGORIES]
    extra = ["CNN_CLASS", "CNN_SCORE", "deferred", "options"] if task == "b2" else []
    return BASE_COLUMNS + ["CLASS-1"] + extra + probs + ["confidence", "lane", "ITEM"]


def _lane(p: Optional[float], accept_at: Optional[float], review_below: Optional[float]) -> str:
    if p is None or accept_at is None or review_below is None:
        return ""
    return dc.lane(p, accept_at, review_below)


def _mean(values: Sequence[float]) -> Optional[float]:
    return round(statistics.fmean(values), 4) if values else None


def damage_indices(p_defects: Mapping[str, float]) -> Dict[str, Optional[float]]:
    """The equal-weight mean of the defect probabilities per aspect, and over all of them.

    A check on the model's own condition scores, computed in code; the weights are not tuned."""
    out: Dict[str, Optional[float]] = {}
    for aspect, group in DEFECTS.items():
        out[f"{aspect}_index"] = _mean([p_defects[d] for d in group if d in p_defects])
    out["damage_index"] = _mean([p_defects[d] for d in DEFECT_IDS if d in p_defects])
    return out


def category_fields(
    answers: Mapping[str, Any], accept_at: Optional[float] = None, review_below: Optional[float] = None
) -> Dict[str, Any]:
    """The B1/B2 part of a row: the chosen label, every label's probability, the confidence, the lane."""
    answer = answers["page_category"]
    confidence = max(answer["probabilities"].values())
    row: Dict[str, Any] = {"CLASS-1": answer["choice"]}
    for label in CATEGORIES:
        row[f"P_{label}"] = answer["probabilities"].get(label, "")
    row["confidence"] = confidence
    row["lane"] = _lane(confidence, accept_at, review_below)
    return row


def processor_fields(
    answers: Mapping[str, Any],
    true_label: str,
    accept_at: Optional[float] = None,
    review_below: Optional[float] = None,
) -> Dict[str, Any]:
    """The B3 part of a row: elements, the suggested processors, the primary processor, and their gold."""
    table = element_gold()
    row: Dict[str, Any] = {}
    p_elements: Dict[str, float] = {}
    for element in ELEMENTS:
        answer = answers.get(element)
        if answer is not None and answer.get("p_true") is not None:
            p_elements[element] = float(answer["p_true"])
        row[f"P_{element}"] = p_elements.get(element, "")
        row[f"GOLD_{element}"] = gold_of(table, element, true_label)
    for processor, elements in PROCESSOR_ELEMENTS.items():
        known = [p_elements[e] for e in elements if e in p_elements]
        row[f"P_processor_{processor}"] = round(max(known), 4) if len(known) == len(elements) else ""
        row[f"GOLD_processor_{processor}"] = int(true_label in PROCESSOR_GOLD[processor])
    primary = answers.get("primary_processor")
    row["primary_processor"] = primary["choice"] if primary else ""
    for processor in PROCESSORS:
        row[f"P_primary_{processor}"] = primary["probabilities"].get(processor, "") if primary else ""
    row["GOLD_primary"] = "|".join(PRIMARY_GOLD.get(true_label, ()))
    row["lane"] = _lane(max(primary["probabilities"].values()) if primary else None, accept_at, review_below)
    return row


def condition_fields(answers: Mapping[str, Any]) -> Dict[str, Any]:
    """The B4 part of a row: defects, orientation, the three scores and the check indices."""
    row: Dict[str, Any] = {}
    p_defects: Dict[str, float] = {}
    for defect in DEFECT_IDS:
        answer = answers.get(defect)
        if answer is not None and answer.get("p_true") is not None:
            p_defects[defect] = float(answer["p_true"])
        row[f"P_{defect}"] = p_defects.get(defect, "")
    orientation = answers.get("orientation")
    row["orientation"] = orientation["choice"] if orientation else ""
    for option in ORIENTATIONS:
        row[f"P_orient_{option}"] = orientation["probabilities"].get(option, "") if orientation else ""
    for qid in SCORES:
        answer = answers.get(qid)
        row[f"E_{qid}"] = answer["score"] if answer is not None else ""
    overall = row["E_overall_damage"]
    row["damage_score"] = round(float(overall) / SCORE_MAX, 4) if overall != "" else ""
    if len(p_defects) == len(DEFECT_IDS):
        row.update({k: ("" if v is None else v) for k, v in damage_indices(p_defects).items()})
    else:
        row.update(dict.fromkeys(INDEX_COLUMNS, ""))
    return row


def table_rows(
    task: str,
    pages: Sequence[Page],
    answers: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cnn_raw: Optional[Mapping[Tuple[str, str], Mapping[str, float]]] = None,
    tau: Optional[float] = None,
    variants: Optional[Mapping[Path, Mapping[str, str]]] = None,
    accept_at: Optional[float] = None,
    review_below: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """The evaluation rows of *pages*, in their order, from the answers (``read_answers``), the
    classifier's table (b2) and the true labels. A page with no answers yet has no row; in b2 a page
    the classifier was sure of keeps its answer, ``deferred`` 0."""
    rows: List[Dict[str, Any]] = []
    for path, label in pages:
        got = answers.get(path.name, {})
        variant = (variants or {}).get(path)
        file_id, page = page_key(Path(variant["_source_path"]) if variant else path)
        row: Dict[str, Any] = {"FILE": file_id, "PAGE": page, "TRUE": label}
        if task in ("b1", "b2"):
            if task == "b2":
                cnn = (cnn_raw or {}).get(page_key(path))
                if cnn is None:
                    continue
                cnn_class = top_n(cnn, 1)[0]
                row.update({"CNN_CLASS": cnn_class, "CNN_SCORE": round(cnn[cnn_class], 4)})
                if cnn[cnn_class] >= tau:
                    rows.append({**row, "CLASS-1": cnn_class, "deferred": 0, "options": "", "ITEM": path.name})
                    continue
                if "page_category" not in got:
                    continue
                offered = got["page_category"]["answers"]["page_category"].get("offered") or []
                row.update({"deferred": 1, "options": "|".join(offered)})
            elif "page_category" not in got:
                continue
            row.update(category_fields(got["page_category"]["answers"], accept_at, review_below))
        else:
            if any(name not in got for name in TASK_SETS[task]):
                continue
            row.update({k: v for k, v in (variant or {}).items() if not k.startswith("_")})
            if "page_processors" in got:
                row.update(processor_fields(got["page_processors"]["answers"], label, accept_at, review_below))
            if "page_condition" in got:
                row.update(condition_fields(got["page_condition"]["answers"]))
        row["ITEM"] = path.name
        rows.append(row)
    return rows


def write_table(out_dir: Path, task: str, rows: Sequence[Mapping[str, Any]]) -> Path:
    """``DECIDE_RAW.csv`` in *out_dir*, rewritten whole: a view of the answers, never appended to."""
    path = Path(out_dir) / TABLE_NAME
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns_for(task), extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_rows(path: Path) -> List[Dict[str, str]]:
    """Every row of a ``DECIDE_RAW.csv``, as strings."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ── summary ───────────────────────────────────────────────────────────────────────────────────


def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 1)


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Spearman's rank correlation (average ranks for ties); None below 3 pairs or without spread."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    if not sx or not sy:
        return None
    return round(sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy), 4)


def binary_scores(pairs: Sequence[Tuple[float, str]], threshold: float = 0.5) -> Dict[str, Any]:
    """Precision, recall and F1 of ``P ≥ threshold`` over the pairs whose gold is known (1 or 0)."""
    known = [(p, g == "1") for p, g in pairs if g in ("0", "1")]
    tp = sum(p >= threshold and g for p, g in known)
    fp = sum(p >= threshold and not g for p, g in known)
    fn = sum(p < threshold and g for p, g in known)
    has_negatives = any(not g for _, g in known)  # without known negatives, precision means nothing
    precision = tp / (tp + fp) if has_negatives and (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if has_negatives and (2 * tp + fp + fn) else None
    return {
        "known": len(known),
        "positives": sum(g for _, g in known),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def summarise_processors(ok: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """B3 figures: per element and suggested processor against the label-implied gold, and the
    primary processor."""
    elements = {
        e: binary_scores([(float(r[f"P_{e}"]), str(r[f"GOLD_{e}"])) for r in ok if _num(r.get(f"P_{e}")) is not None])
        for e in ELEMENTS
    }
    for e in ELEMENTS:
        values = [float(r[f"P_{e}"]) for r in ok if _num(r.get(f"P_{e}")) is not None]
        elements[e]["rate"] = round(sum(v >= 0.5 for v in values) / len(values), 4) if values else None
    processors = {
        p: binary_scores(
            [
                (float(r[f"P_processor_{p}"]), str(r[f"GOLD_processor_{p}"]))
                for r in ok
                if _num(r.get(f"P_processor_{p}")) is not None
            ]
        )
        for p in PROCESSORS
    }
    full = [r for r in ok if all(_num(r.get(f"P_processor_{p}")) is not None for p in PROCESSORS)]
    exact = sum(
        all((float(r[f"P_processor_{p}"]) >= 0.5) == (str(r[f"GOLD_processor_{p}"]) == "1") for p in PROCESSORS)
        for r in full
    )
    answered = [r for r in ok if r.get("primary_processor")]
    primary_hits = sum(r["primary_processor"] in str(r.get("GOLD_primary", "")).split("|") for r in answered)
    return {
        "elements": elements,
        "processors": processors,
        "exact_processor_set": round(exact / len(full), 4) if full else None,
        "primary_accuracy": round(primary_hits / len(answered), 4) if answered else None,
        "primary_counts": dict(Counter(r["primary_processor"] for r in answered)),
    }


def summarise_condition(ok: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """B4 figures: prevalence, the mean scores, the indices against the scores, and with a
    degradation manifest the paired change per injected defect and the orientation accuracy."""
    out: Dict[str, Any] = {"defects": {}, "scores": {}, "index_vs_score": {}}
    for defect in DEFECT_IDS:
        values = [float(r[f"P_{defect}"]) for r in ok if _num(r.get(f"P_{defect}")) is not None]
        out["defects"][defect] = {
            "mean_p": _mean(values),
            "rate": round(sum(v >= 0.5 for v in values) / len(values), 4) if values else None,
        }
    for qid in SCORES:
        values = [float(r[f"E_{qid}"]) for r in ok if _num(r.get(f"E_{qid}")) is not None]
        out["scores"][qid] = {"mean": _mean(values), "p95": _pct(values, 0.95)}
    for index, qid in (
        ("paper_index", "paper_condition"),
        ("content_index", "content_condition"),
        ("damage_index", "overall_damage"),
    ):
        pairs = [
            (float(r[index]), float(r[f"E_{qid}"]))
            for r in ok
            if _num(r.get(index)) is not None and _num(r.get(f"E_{qid}")) is not None
        ]
        out["index_vs_score"][f"{index}~{qid}"] = spearman([a for a, _ in pairs], [b for _, b in pairs])

    degraded = [r for r in ok if r.get("VARIANT") and r["VARIANT"] != "original"]
    if not degraded:
        return out
    originals = {r.get("SOURCE"): r for r in ok if r.get("VARIANT") == "original"}
    injected: Dict[str, Any] = {}
    for defect in sorted({r["VARIANT"] for r in degraded}):
        rows = [r for r in degraded if r["VARIANT"] == defect]
        column = f"P_{defect}"
        deltas, after, before = [], [], []
        for r in rows:
            base = originals.get(r.get("SOURCE"))
            p_after = _num(r.get(column))
            if p_after is None:
                continue
            after.append(p_after)
            if base is not None and _num(base.get(column)) is not None:
                before.append(float(base[column]))
                deltas.append(p_after - float(base[column]))
        injected[defect] = {
            "variants": len(rows),
            "paired": len(deltas),
            "mean_p_degraded": _mean(after),
            "mean_p_original": _mean(before),
            "mean_delta": _mean(deltas),
            "detected": round(sum(p >= 0.5 for p in after) / len(after), 4) if after else None,
            "false_alarm_on_originals": round(sum(p >= 0.5 for p in before) / len(before), 4) if before else None,
        }
    out["injected"] = injected
    levelled = [
        (float(r["LEVEL"]), float(r["E_overall_damage"]))
        for r in ok
        if r.get("VARIANT")
        and r["VARIANT"] != "rotated_text"
        and _num(r.get("LEVEL")) is not None
        and _num(r.get("E_overall_damage")) is not None
    ]
    out["level_vs_overall_damage"] = spearman([a for a, _ in levelled], [b for _, b in levelled])
    oriented = [r for r in ok if r.get("GOLD_orientation") and r.get("orientation") and r["TRUE"] in TEXT_LABELS]
    out["orientation_accuracy_text_pages"] = (
        round(sum(r["orientation"] == r["GOLD_orientation"] for r in oriented) / len(oriented), 4) if oriented else None
    )
    out["orientation_pages"] = len(oriented)
    return out


def summarise(task: str, rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """The task's figures over the evaluation table (every page answered so far, resumed runs included)."""
    rows = list(rows)
    out: Dict[str, Any] = {"task": task, "rows": len(rows)}
    if task in ("b1", "b2"):
        answered = [r for r in rows if r.get("CLASS-1")]
        out["top1"] = round(sum(r["CLASS-1"] == r["TRUE"] for r in answered) / len(answered), 4) if answered else None
    if task == "b2":
        deferred = [r for r in rows if str(r.get("deferred")) == "1"]
        fixed = sum(r["CNN_CLASS"] != r["TRUE"] and r["CLASS-1"] == r["TRUE"] for r in deferred)
        broken = sum(r["CNN_CLASS"] == r["TRUE"] and r["CLASS-1"] != r["TRUE"] for r in deferred)
        cnn_rows = [r for r in rows if r.get("CNN_CLASS")]
        out.update(
            {
                "deferred": len(deferred),
                "fixed": fixed,
                "broken": broken,
                "mcnemar_p": round(dc.mcnemar_exact(fixed, broken), 6),
                "cnn_top1": round(sum(r["CNN_CLASS"] == r["TRUE"] for r in cnn_rows) / len(cnn_rows), 4)
                if cnn_rows
                else None,
            }
        )
    if task in ("b3", "triage"):
        out["processors"] = summarise_processors(rows)
    if task in ("b4", "triage"):
        out["condition"] = summarise_condition(rows)
    return out


def run_figures(outcome: RunOutcome) -> Dict[str, Any]:
    """This run's requests: how many, their statuses, latency and input tokens, and the pages answered,
    not selected, resumed and failed. Measured here and kept here only: no answer carries them."""
    return {
        "requests": sum(outcome.statuses.values()),
        "statuses": dict(outcome.statuses),
        "answered": outcome.answered,
        "not_selected": outcome.not_selected,
        "resumed": outcome.resumed,
        "failed": len(outcome.failed),
        "latency_ms_p50": _pct(outcome.latencies, 0.5),
        "latency_ms_p95": _pct(outcome.latencies, 0.95),
        "input_tokens_mean": round(statistics.fmean(outcome.tokens), 1) if outcome.tokens else None,
    }


def selection(
    task: str,
    per_label: Optional[int] = None,
    seed: int = 420,
    tau: Optional[float] = None,
    limit: Optional[int] = None,
    degradations: bool = False,
) -> Dict[str, str]:
    """The selection rule and its statement, for the paradata ``parameters``: a page without answers
    was not selected (or failed, and is then listed among the skipped files)."""
    if degradations:
        rule, statement = "manifest", "every image of the degradation manifest, the originals and their copies"
    elif per_label:
        rule, statement = "per_label", f"at most {per_label} pages per category, drawn with seed {seed}"
    else:
        rule, statement = "all", "every page of the input"
    if task == "b2":
        rule = f"{rule}+below_tau"
        statement += (
            f"; of these, the pages whose top-1 probability in the classifier's table is below τ = {tau}, offered its "
            "top 3, the others keeping the classifier's category"
        )
    if limit:
        statement += f"; only the first {limit}"
    statement += "; a page without an answer was not selected, or failed and is listed among the skipped files"
    return {"rule": rule, "statement": statement}


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


SERVED_ON = ("cluster-job", "ufal-endpoint", "local", "other")


def served_on(url: Optional[str], given: Optional[str] = None) -> str:
    """Where the requests went, for the summary's ``this_run`` (one of ``SERVED_ON``), never the URL
    itself: the internal endpoint's host is not published. Without ``--served-on``, a loopback URL is
    ``local``. A fact of the run, not a setting that shaped the answers: not in the paradata `config`."""
    if given:
        return given
    from urllib.parse import urlsplit  # noqa: PLC0415

    host = urlsplit(url or "").hostname or ""
    return "local" if host in ("127.0.0.1", "localhost", "::1") else "other"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


def build_parser() -> argparse.ArgumentParser:
    """The command line; ``main()`` checks the combinations argparse cannot express."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write-question-sets", action="store_true", help="regenerate decisions/*.json and exit")
    parser.add_argument("--task", choices=TASKS)
    source = parser.add_argument_group("pages")
    source.add_argument("--dir", type=Path, help="a folder with one sub-folder per label")
    source.add_argument("--folds_csv", type=Path, help="a folds CSV (PNG, categ, foldN columns)")
    source.add_argument("--fold", default="fold1")
    source.add_argument("--part", default="dev", choices=("train", "dev", "test"))
    source.add_argument("--root", type=Path, help="where stage_fold_pages.py put the partition's pages")
    source.add_argument(
        "--degradations", type=Path, help="b3/b4/triage: the manifest data_scripts/degrade_pages.py wrote"
    )
    source.add_argument("--per-label", type=int, help="at most N pages per label (the smoke set)")
    source.add_argument("--seed", type=int, default=420)
    source.add_argument("--limit", type=int, help="only the first N pages")
    source.add_argument(
        "--dataset",
        help=f"the dataset the images belong to, as each answer names it (default {DATASET_PID}; "
        f"with --degradations: {SYNTHETIC_DATASET!r})",
    )
    parser.add_argument("--cnn-raw", type=Path, help="b2: the run.py --raw table of the same pages")
    parser.add_argument("--tau", type=float, help="b2: ask about the pages whose top-1 probability is below this")
    parser.add_argument("--accept-at", type=float, help="lane threshold of the table (set on dev)")
    parser.add_argument("--review-below", type=float, help="lane threshold of the table (set on dev)")
    parser.add_argument("--max-side", type=int, default=1024, help="the image's long side in px, as sent")
    server = parser.add_argument_group("server")
    server.add_argument("--url", default=os.environ.get("DECISION_MODEL_URL"), help="($DECISION_MODEL_URL)")
    server.add_argument("--model", default=os.environ.get("DECISION_MODEL_NAME"), help="($DECISION_MODEL_NAME)")
    server.add_argument("--model-revision", default="", help="the served build or HF revision, for the paradata")
    server.add_argument(
        "--served-on",
        choices=SERVED_ON,
        help="where the pages go, for the paradata (default: local for a loopback URL)",
    )
    server.add_argument("--timeout", type=float, default=_env_float("DECISION_TIMEOUT_S", 120.0))
    server.add_argument("--retries", type=int, default=2)
    server.add_argument(
        "--image-style", default="data_uri", choices=dc.IMAGE_STYLES, help="from decision_client --probe"
    )
    server.add_argument("--no-proxy", action="store_true")
    parser.add_argument(
        "--out-dir", type=Path, help="where the run writes (default result/decide/<stamp>_<task>_<model>)"
    )
    parser.add_argument("--resume", action="store_true", help="continue --out-dir, asking only the pages still missing")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check the arguments, ask about the pages, write the answers, the table, its summary and the
    paradata. Returns 0, or 1 when a page failed; usage errors exit 2 before any request is sent."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.write_question_sets:
        for path in write_question_sets():
            print(f"wrote {path.relative_to(REPO_ROOT)}")
        return 0
    if not args.task:
        parser.error("--task is required (or --write-question-sets)")
    if args.task == "b2" and (args.cnn_raw is None or args.tau is None):
        parser.error("b2 needs --cnn-raw and --tau")
    if (args.accept_at is None) != (args.review_below is None):
        parser.error("--accept-at and --review-below go together")
    if args.accept_at is not None:
        # Checked here, before a page is read or a request is sent: the table's lanes come from these,
        # and a threshold outside [0, 1] (or NaN) would leave a lane empty without a word.
        for flag, value in (("--accept-at", args.accept_at), ("--review-below", args.review_below)):
            if not 0.0 <= value <= 1.0:
                parser.error(f"{flag} {value} is outside [0, 1]")
        if args.review_below > args.accept_at:
            parser.error(f"--review-below ({args.review_below}) must not exceed --accept-at ({args.accept_at})")
    if args.max_side < 1:
        parser.error("--max-side must be a positive number of pixels")
    variants = None
    if args.degradations:
        if args.task not in ("b3", "b4", "triage"):
            parser.error("--degradations goes with b3, b4 or triage")
        if args.per_label:
            parser.error("--per-label would split a degraded copy from its original; sample in degrade_pages.py")
        pages, variants = read_degradations(args.degradations)
    elif args.dir:
        pages = pages_from_dir(args.dir)
    elif args.folds_csv and args.root:
        pages = pages_from_folds(args.folds_csv, args.fold, args.part, args.root)
    else:
        parser.error("give --dir, --degradations, or --folds_csv with --root")
    listed = len(pages)
    if args.per_label:
        pages = sample_per_label(pages, args.per_label, args.seed)
    drawn_out = listed - len(pages)  # the paradata's `limits` note (sampled)
    if args.limit:
        pages = pages[: args.limit]
    if not pages:
        parser.error("no pages found")

    client = dc.DecisionClient(
        args.url,
        args.model,
        timeout_s=args.timeout,
        retries=args.retries,
        image_style=args.image_style,
        use_env_proxy=not args.no_proxy,
    )
    if not client.endpoint or not client.model:
        parser.error("set --url/--model (or DECISION_MODEL_URL/DECISION_MODEL_NAME)")
    if args.resume and not args.out_dir:
        parser.error("--resume needs --out-dir")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    out_dir = args.out_dir or REPO_ROOT / "result" / "decide" / f"{stamp}_{args.task}_{_slug(args.model)}"
    dataset = args.dataset or (SYNTHETIC_DATASET if args.degradations else DATASET_PID)
    cnn_raw = read_cnn_raw(args.cnn_raw) if args.task == "b2" else None

    from atrium_paradata import ParadataLogger  # noqa: PLC0415

    # Only what shaped the answers in `config` (atrium-project#84 decision 1); where the model was
    # served is this run's fact, in the summary. The pages, the sets, the classifier's table and the
    # manifest are `inputs` by file name and SHA-512 (decision 2).
    paradata = ParadataLogger(
        program="page-classification",
        config={
            "mode": f"decide_{args.task}",
            "decision_model": args.model,
            "decision_revision": args.model_revision,
            "image_style": args.image_style,
            "max_side": args.max_side,
        },
        paradata_dir=str(Path(out_dir) / "paradata"),
        output_types=["jsonl"],
        config_dir=str(REPO_ROOT / "setup"),
    )
    paradata.log_component("decision_model")
    paradata.set_parameter(
        "sets", [{"name": name, "version": SET_VERSIONS[name], "view": VIEW} for name in TASK_SETS[args.task]]
    )
    paradata.set_parameter("dataset", dataset)
    paradata.set_parameter(
        "selection",
        selection(args.task, args.per_label, args.seed, args.tau, args.limit, bool(args.degradations)),
    )
    if drawn_out:
        # Explicit sampling is recorded in `limits` (atrium-project#84 §4: sampled, never trimmed).
        paradata.note_limit(
            "per_label",
            args.per_label,
            "sampled",
            drawn_out,
            f"at most {args.per_label} pages per category were drawn with seed {args.seed} from the {listed} "
            "pages listed; the rest were not selected",
        )
    if args.task == "b2":
        paradata.set_parameter("tau", args.tau)
    if args.accept_at is not None:
        paradata.set_parameter("lanes", {"accept_at": args.accept_at, "review_below": args.review_below})
    paradata.add_input_files(*(SET_FILES[name] for name in TASK_SETS[args.task]))
    paradata.add_input_files(*(path for path, _ in pages))
    for extra in (args.cnn_raw, args.degradations):
        if extra:
            paradata.add_input_files(extra)

    outcome = run(
        client,
        args.task,
        pages,
        args.max_side,
        Path(out_dir),
        dataset=dataset,
        resume=args.resume,
        cnn_raw=cnn_raw,
        tau=args.tau,
    )
    for path, reason in outcome.failed:
        paradata.log_skip(str(path), reason)
    rows = table_rows(
        args.task,
        pages,
        read_answers(Path(out_dir), args.task),
        cnn_raw,
        args.tau,
        variants,
        args.accept_at,
        args.review_below,
    )
    table = write_table(Path(out_dir), args.task, rows)
    summary = summarise(args.task, rows)
    summary.update(
        {
            "max_side": args.max_side,
            "this_run": {"served_on": served_on(args.url, args.served_on), **run_figures(outcome)},
        }
    )
    summary_path = Path(out_dir) / SUMMARY_NAME
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paradata.add_output_files(*(path for path in outcome.written if path.exists()), table, summary_path)
    paradata.log_success("jsonl", outcome.answered)
    paradata.finalize(input_total=len(pages), processed_total=outcome.answered + outcome.not_selected + outcome.resumed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if outcome.failed:
        print(f"{len(outcome.failed)} page(s) failed; --resume --out-dir {out_dir} asks them again", file=sys.stderr)
    return 1 if outcome.failed else 0


if __name__ == "__main__":
    sys.exit(main())
