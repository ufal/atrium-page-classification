#!/usr/bin/env python3
"""atrium_assemble.py — the pipeline's assemble step for a mixed PDF, as a module the worker imports
(ARUP-CAS/aiscr-docs-pipeline#13, 17 December; docproc 1.1, the draft in ARUP-CAS/aiscr-docs-pipeline#21;
routing in #22).

Canonical copy: the hub's ``docs/templates/shared/``, vendored byte-identically to every tool repo
(MANIFEST, para-drift), so the worker can pin it by the hub commit the tools pin or by any tool release.
Stdlib only, beside ``atrium_paradata.py``, which it imports; ``validate()`` alone needs ``jsonschema``.
Bytes in, bytes out: the worker passes digital-convert's and the ATR's outputs on byte for byte, and the
SHA-512 values in the paradata are those of the bytes it was given. No file is read, no ``sys.path``
changed, no ``git`` called: the caller names the version (``write_paradata(..., version=...)``). The hub's
``tools/e2e/docproc_assemble.py`` is its command line in the E2E lanes.

digital-convert reports what it finds on every page; the pipeline (Temporal) chooses the pages the ATR
reads (`forced`), the ATR reads them, and this step builds the ONE docproc that is stored, one source per
page, in the original's page order:

  * a forced page is the ATR's page: route `atr`, `forced: true`, `forced_reason` the caller's reason,
    `reason` the ATR's own when it gives one. The ATR must return it; a forced page the ATR did not
    return is an error, never a gap;
  * any other page is digital-convert's: route `digital-convert` with its page, or `empty` for a page it
    verified blank. A page digital-convert routes `atr` that was not forced is an error: nobody read it;
  * `text_layer_verdict` is digital-convert's, for every page; `pageCount` the original's, which both
    producers must agree on;
  * the ATR's current output (ARUP-CAS/aiscr-atr at 91214a1) is normalised to 1.1: its routes
    (`forced`, `ocr`, `digital`) are replaced by the stored page's, a line's `bbox_precision` becomes
    `bboxPrecision`, a line without a box becomes `absent`, and the routing's `text_layer` boolean and
    classifier fields are dropped. A line that says nothing of its box's precision is an error, never
    `measured`;
  * **the caption check** (#22, page 4): a digital-convert caption on a forced page whose first line the
    ATR's text of that page does not hold adds `warnings: ["possible_caption_loss"]` to the page's routing
    entry. A warning never stops the job; AMČR finds the page by it in the stored docproc. The line is
    held when it occurs in the page's text, both folded (case, diacritics and white space ignored), or when
    a stretch of that text as long as the line matches it to `CAPTION_MATCH` (`difflib`) and holds all of its
    numbers: OCR's letter errors and line breaks do not warn (the cluster run of 15 December warned on 18 of
    44 pages with every caption read), a sibling caption with another number (`Obr. 48` for a lost `Obr. 46`)
    does not hide a loss.

The worker's calls::

    document, report = atrium_assemble.assemble(digital, atr, forced)        # AssembleError lists every gap
    problems = atrium_assemble.validate(document, schema)                     # [] or the schema's problems
    data = atrium_assemble.document_bytes(document)                           # the bytes stored and hashed
    record = atrium_assemble.write_paradata(None, digital_bytes, atr_bytes, data, forced, report,
                                            version="<the pinned hub commit or tool release>")

`write_paradata` records the step's run (`atrium_paradata`): digital-convert's docproc as
`atr/docproc-json` and the ATR's as `docproc-atr`, both read and not stored, and the assembled docproc as
the stored `atr/docproc-json`, each by its SHA-512 (aiscr-docs-pipeline#13). With a directory it writes the
file there (and joins the job crate `ATRIUM_PARADATA_JOB` or `job_crate` names); with ``None`` it writes
nothing and returns the record.

Command line (``python atrium_assemble.py DIGITAL [ATR] --schema S --out O [--version V]``) and
``--selftest``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERSION = "1.1"
#: The step's program name in its paradata, and the repository its code comes from.
PROGRAM = "docproc-assemble"
REPOSITORY = "https://github.com/ufal/atrium-project"
#: The only page warning docproc 1.1 knows.
CAPTION_LOSS = "possible_caption_loss"
#: How closely a stretch of the ATR's page text must match a caption's first line (`difflib` ratio, folded
#: texts) for the caption to count as read; the stretch must also hold all of the line's numbers.
CAPTION_MATCH = 0.85
#: A stored page's keys (docproc 1.1 `Page`); anything else of the ATR's page is dropped.
PAGE_KEYS = (
    "pageNumber",
    "width",
    "height",
    "coordinateUnit",
    "rotation",
    "renderDpi",
    "pixelRatio",
    "language",
    "blocks",
    "userUnit",
)
PRECISIONS = ("measured", "derived", "absent")
_SPACE = re.compile(r"\s+")


class AssembleError(ValueError):
    """The inputs cannot be assembled; `problems` lists every reason."""

    def __init__(self, problems: List[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def _routing(docproc: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    rows = ((docproc.get("metadata") or {}).get("routing") or {}).get("pages") or []
    return {int(row["page"]): row for row in rows if isinstance(row, dict) and isinstance(row.get("page"), int)}


def _pages(docproc: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {int(p["pageNumber"]): p for p in docproc.get("pages") or [] if isinstance(p, dict)}


def _norm(text: str) -> str:
    return _SPACE.sub(" ", str(text or "")).strip().casefold()


def _block_text(block: Dict[str, Any]) -> str:
    lines = [str(line.get("text") or "") for line in block.get("lines") or [] if isinstance(line, dict)]
    return "\n".join(lines) if lines else str(block.get("content") or "")


def _page_text(page: Dict[str, Any]) -> str:
    return _norm(" ".join(_block_text(b) for b in page.get("blocks") or [] if isinstance(b, dict)))


def captions(page: Optional[Dict[str, Any]]) -> List[str]:
    """The first line of each caption block digital-convert found on the page."""
    out = []
    for block in (page or {}).get("blocks") or []:
        if isinstance(block, dict) and block.get("type") == "caption":
            first = _block_text(block).strip().splitlines()
            if first and first[0].strip():
                out.append(first[0].strip())
    return out


def _fold(text: str) -> str:
    """Case, diacritics and white space ignored: OCR's commonest slips in a Czech caption (ř read as r)."""
    decomposed = unicodedata.normalize("NFD", str(text or ""))
    return _norm("".join(ch for ch in decomposed if not unicodedata.combining(ch)))


def caption_found(first_line: str, page_text: str, threshold: float = CAPTION_MATCH) -> bool:
    """Whether the ATR's text of a page holds a caption's first line (see the module docstring)."""
    line, text = _fold(first_line), _fold(page_text)
    if not line or line in text:
        return True
    wanted = re.findall(r"\d+", line)
    for start in [0] + [m.end() for m in re.finditer(" ", text)]:
        stretch = text[start : start + len(line)]
        held = re.findall(r"\d+", stretch)
        if all(n in held for n in wanted) and SequenceMatcher(None, line, stretch, autojunk=False).ratio() >= threshold:
            return True
    return False


def lost_captions(digital_page: Optional[Dict[str, Any]], atr_page: Dict[str, Any]) -> List[str]:
    """digital-convert's captions whose first line the ATR's text of the page does not hold."""
    text = _page_text(atr_page)
    return [caption for caption in captions(digital_page) if not caption_found(caption, text)]


def _normalise_line(line: Dict[str, Any], where: str, problems: List[str]) -> Dict[str, Any]:
    out = {k: v for k, v in line.items() if k not in ("bbox_precision", "bboxPrecision", "bbox")}
    precision = line.get("bboxPrecision", line.get("bbox_precision"))
    box = line.get("bbox")
    if box is None:
        precision = "absent"
    elif precision not in PRECISIONS or precision == "absent":
        problems.append(f"{where}: a line with a box says {precision!r} of its precision (measured or derived)")
        precision = "derived"
    if box is not None:
        out["bbox"] = box
    out["bboxPrecision"] = precision
    return out


def normalise_atr_page(page: Dict[str, Any], problems: List[str]) -> Dict[str, Any]:
    """The ATR's page in the 1.1 shape (see the module docstring)."""
    out = {k: page[k] for k in PAGE_KEYS if k in page}
    blocks = []
    for block in page.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        entry = dict(block)
        if "lines" in entry:
            where = f"page {page.get('pageNumber')} block {block.get('id')}"
            entry["lines"] = [_normalise_line(ln, where, problems) for ln in entry["lines"] if isinstance(ln, dict)]
            if not entry["lines"]:
                del entry["lines"]
        blocks.append(entry)
    out["blocks"] = blocks
    return out


def default_forced(digital: Dict[str, Any]) -> Dict[int, str]:
    """digital-convert's `atr` pages, each with its reason's code (the part before `:`)."""
    return {
        n: str(row.get("reason") or "needs_atr").split(":")[0].strip() or "needs_atr"
        for n, row in _routing(digital).items()
        if row.get("route") == "atr"
    }


def assemble(
    digital: Dict[str, Any], atr: Optional[Dict[str, Any]], forced: Dict[int, str]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The stored docproc and a report (pages per source, warnings, the ATR's own routes)."""
    problems: List[str] = []
    count = digital.get("pageCount")
    if not isinstance(count, int) or count < 1:
        raise AssembleError([f"digital-convert's docproc has pageCount {count!r}"])
    d_routes, d_pages = _routing(digital), _pages(digital)
    a_routes, a_pages = (_routing(atr), _pages(atr)) if atr else ({}, {})
    if forced and atr is None:
        problems.append(f"pages {sorted(forced)} are forced, but there is no ATR docproc")
    if atr is not None and atr.get("pageCount") not in (None, count):
        problems.append(f"the ATR counts {atr.get('pageCount')} pages, digital-convert {count}")
    outside = sorted(n for n in forced if not 1 <= n <= count)
    if outside:
        problems.append(f"forced pages {outside} are outside 1..{count}")
    routing: List[Dict[str, Any]] = []
    pages: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "pageCount": count,
        "pages": {"digital-convert": [], "atr": [], "empty": []},
        "warnings": {},
        "lost_captions": {},
        "atr_routes": {},
    }
    for number in range(1, count + 1):
        d_row = d_routes.get(number)
        if d_row is None:
            problems.append(f"page {number}: digital-convert's routing has no entry")
            continue
        verdict = d_row.get("text_layer_verdict")
        a_row = a_routes.get(number)
        if a_row is not None:
            report["atr_routes"][str(number)] = f"{a_row.get('route')}: {a_row.get('reason') or ''}".rstrip(": ")
        entry: Dict[str, Any] = {"page": number}
        if number in forced:
            a_page = a_pages.get(number)
            if a_page is None or not a_page.get("blocks"):
                problems.append(
                    f"page {number} was forced, but the ATR returned no page for it "
                    f"(its route: {report['atr_routes'].get(str(number), 'none')})"
                )
                continue
            page = normalise_atr_page(a_page, problems)
            entry.update(route="atr", text_layer_verdict=verdict, forced=True, forced_reason=forced[number])
            if a_row is not None and a_row.get("reason"):
                entry["reason"] = str(a_row["reason"])
            lost = lost_captions(d_pages.get(number), page)
            if lost:
                entry["warnings"] = [CAPTION_LOSS]
                report["warnings"][str(number)] = [CAPTION_LOSS]
                report["lost_captions"][str(number)] = len(lost)
            pages.append(page)
            report["pages"]["atr"].append(number)
        elif d_row.get("route") == "digital-convert":
            page = d_pages.get(number)
            if page is None:
                problems.append(f"page {number} is routed digital-convert, but digital-convert has no page for it")
                continue
            entry.update(route="digital-convert", text_layer_verdict=verdict, forced=False)
            if d_row.get("reason"):
                entry["reason"] = str(d_row["reason"])
            pages.append(page)
            report["pages"]["digital-convert"].append(number)
        elif d_row.get("route") == "empty":
            entry.update(route="empty", text_layer_verdict=verdict, forced=False)
            if d_row.get("reason"):
                entry["reason"] = str(d_row["reason"])
            report["pages"]["empty"].append(number)
        else:
            problems.append(
                f"page {number}: digital-convert routes it {d_row.get('route')!r} ({d_row.get('reason') or 'no reason'}), "
                "but it was not forced: nobody read it"
            )
            continue
        routing.append(entry)
    if problems:
        raise AssembleError(problems)
    document: Dict[str, Any] = {"version": VERSION, "pageCount": count}
    language = digital.get("documentLanguage") or (atr or {}).get("documentLanguage")
    if language:
        document["documentLanguage"] = language
    document["metadata"] = {"routing": {"pages": routing}}
    document["pages"] = sorted(pages, key=lambda p: p["pageNumber"])
    return document, report


def validate(document: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    """Every problem of `document` against `schema`, the docproc 1.1 schema the caller holds (ARÚP's; the
    E2E lanes pass digital-convert's verbatim copy). Needs `jsonschema`; nothing else here does."""
    import jsonschema  # noqa: PLC0415  (only the validation needs it)

    validator = jsonschema.Draft202012Validator(schema)
    return [
        f"schema: {'/'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message[:200]}"
        for e in sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path))
    ]


def document_bytes(document: Dict[str, Any]) -> bytes:
    """The bytes written and hashed."""
    return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_paradata(
    paradata_dir: Optional[Any],
    digital_bytes: bytes,
    atr_bytes: Optional[bytes],
    out_bytes: bytes,
    forced: Dict[int, str],
    report: Dict[str, Any],
    *,
    version: str,
    config: Optional[Dict[str, Any]] = None,
    job_crate: Optional[str] = None,
) -> Dict[str, Any]:
    """The step's run, by distribution name and SHA-512 (see the module docstring); returns its record.

    `version` names the code that ran: the hub commit or tool release the caller pinned. `paradata_dir`
    None writes nothing (a worker that hands the record on); a directory gets the file, as the CLI writes
    it."""
    import os  # noqa: PLC0415

    import atrium_paradata as ap  # noqa: PLC0415  (vendored beside this file)

    if not version:
        raise ValueError("write_paradata needs the version of the code that ran (a hub commit or a release)")
    os.environ.setdefault(ap._ENV_RUNNER_REPO, REPOSITORY)
    logger = ap.ParadataLogger(
        PROGRAM,
        config if config is not None else {"module": "atrium_assemble.py"},
        paradata_dir=str(paradata_dir) if paradata_dir is not None else None,
        version=version,
        job_crate=job_crate,
    )
    logger.add_input("atr/docproc-json", digital_bytes, media_type="application/json", stored=False)
    if atr_bytes is not None:
        logger.add_input(ap.ATR_DOCPROC_DISTRIBUTION, atr_bytes, media_type="application/json", stored=False)
    logger.add_output("atr/docproc-json", out_bytes, media_type="application/json")
    logger.set_parameter("forced_pages", {str(n): forced[n] for n in sorted(forced)})
    logger.set_parameter("caption_match", CAPTION_MATCH)
    if report["warnings"]:
        logger.set_parameter("page_warnings", report["warnings"])
    logger.log_document_success()
    logger.finalize()
    return logger.record


def _forced_arg(value: str) -> Tuple[int, str]:
    page, _, reason = value.partition("=")
    if not page.isdigit() or not reason:
        raise argparse.ArgumentTypeError(f"expected PAGE=REASON, got {value!r}")
    return int(page), reason


def main(
    argv: Optional[List[str]] = None,
    version: Optional[str] = None,
    paradata_config: Optional[Dict[str, Any]] = None,
    prog: str = "atrium_assemble.py",
) -> int:
    """The command line. `version` and `paradata_config` let a wrapper (the hub's
    ``tools/e2e/docproc_assemble.py``) name the code that ran; ``--version`` does the same by hand."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n\n")[0])
    parser.add_argument("digital", type=Path, help="digital-convert's own docproc 1.1 of the document")
    parser.add_argument("atr", type=Path, nargs="?", default=None, help="the ATR's docproc (forced pages)")
    parser.add_argument(
        "--forced",
        type=_forced_arg,
        action="append",
        default=None,
        metavar="PAGE=REASON",
        help="a page the pipeline forced (default: every page digital-convert routes `atr`)",
    )
    parser.add_argument("--forced-json", type=Path, default=None, help='the forced pages as {"page": "reason"}')
    parser.add_argument("--schema", type=Path, required=True, help="the docproc 1.1 JSON Schema")
    parser.add_argument("--out", type=Path, required=True, help="the assembled docproc to write")
    parser.add_argument("--report", type=Path, default=None, help="where the report goes (JSON)")
    parser.add_argument("--paradata-dir", type=Path, default=None, help="write the step's run here")
    parser.add_argument("--version", default=None, help="the code's version for the paradata (a commit or release)")
    args = parser.parse_args(argv)
    try:
        digital_bytes = args.digital.read_bytes()
        atr_bytes = args.atr.read_bytes() if args.atr else None
        digital = json.loads(digital_bytes)
        atr = json.loads(atr_bytes) if atr_bytes is not None else None
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        if args.forced_json is not None:
            forced = {int(k): str(v) for k, v in json.loads(args.forced_json.read_text(encoding="utf-8")).items()}
        elif args.forced is not None:
            forced = dict(args.forced)
        else:
            forced = default_forced(digital)
    except (OSError, ValueError) as exc:
        print(f"docproc_assemble: {exc}", file=sys.stderr)
        return 2
    try:
        document, report = assemble(digital, atr, forced)
    except AssembleError as exc:
        for problem in exc.problems:
            print(f"❌ {problem}")
        return 1
    problems = validate(document, schema)
    for problem in problems:
        print(f"❌ assembled docproc: {problem}")
    if problems:
        return 1
    data = document_bytes(document)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.paradata_dir is not None:
        write_paradata(
            args.paradata_dir,
            digital_bytes,
            atr_bytes,
            data,
            forced,
            report,
            version=args.version or version or "unversioned",
            config=paradata_config,
        )
    sources = ", ".join(f"{k} {len(v)}" for k, v in report["pages"].items())
    print(
        f"✅ docproc_assemble.py: {args.out.name}: {report['pageCount']} pages ({sources}); "
        f"warnings on pages {sorted(map(int, report['warnings']))}"
    )
    return 0


# ── Self-test (python atrium_assemble.py --selftest) ─────────────────────────────────────────


def _selftest_docprocs() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """digital-convert's and the ATR's docproc of a three-page mixed PDF: page 2 has no text layer."""

    def line(text: str, y: float) -> Dict[str, Any]:
        return {"text": text, "bbox": [72.0, y, 300.0, y + 12.0]}

    digital = {
        "version": "1.1",
        "pageCount": 3,
        "metadata": {
            "routing": {
                "pages": [
                    {"page": 1, "route": "digital-convert", "text_layer_verdict": "digital", "forced": False},
                    {
                        "page": 2,
                        "route": "atr",
                        "text_layer_verdict": "none",
                        "forced": False,
                        "reason": "no_text_layer: a scanned page",
                    },
                    {"page": 3, "route": "empty", "text_layer_verdict": "blank", "forced": False},
                ]
            }
        },
        "pages": [
            {
                "pageNumber": 1,
                "width": 595.0,
                "height": 842.0,
                "coordinateUnit": "pt",
                "blocks": [
                    {
                        "id": "p1-b0",
                        "type": "paragraph",
                        "bbox": [72.0, 72.0, 300.0, 84.0],
                        "readingOrder": 0,
                        "content": "Výzkum v roce 2020.",
                        "lines": [{**line("Výzkum v roce 2020.", 72.0), "bboxPrecision": "measured"}],
                    }
                ],
            }
        ],
    }
    atr = {
        "version": "1.1",
        "pageCount": 3,
        "metadata": {
            "routing": {
                "pages": [
                    {"page": 1, "route": "digital", "reason": "text layer", "text_layer": True},
                    {"page": 2, "route": "forced", "reason": "no_text_layer", "forced_reason": "no_text_layer"},
                    {"page": 3, "route": "empty", "reason": "blank"},
                ]
            }
        },
        "pages": [
            {
                "pageNumber": 2,
                "width": 595.0,
                "height": 842.0,
                "coordinateUnit": "pt",
                "rotation": 0,
                "blocks": [
                    {
                        "id": "p2-b0",
                        "type": "text",
                        "bbox": [72.0, 100.0, 300.0, 124.0],
                        "readingOrder": 0,
                        "content": "Obr. 1: Pohled na sondu",
                        "lines": [{**line("Obr. 1: Pohled na sondu", 100.0), "bbox_precision": "derived"}],
                    }
                ],
            }
        ],
    }
    return digital, atr


def _selftest() -> None:
    import copy

    digital, atr = _selftest_docprocs()
    forced = default_forced(digital)
    assert forced == {2: "no_text_layer"}, forced
    document, report = assemble(digital, atr, forced)
    routes = [(r["page"], r["route"], r["forced"]) for r in document["metadata"]["routing"]["pages"]]
    assert routes == [(1, "digital-convert", False), (2, "atr", True), (3, "empty", False)], routes
    assert [p["pageNumber"] for p in document["pages"]] == [1, 2]
    line = document["pages"][1]["blocks"][0]["lines"][0]
    assert line["bboxPrecision"] == "derived" and "bbox_precision" not in line
    assert report["pages"] == {"digital-convert": [1], "atr": [2], "empty": [3]}
    assert document_bytes(document) == document_bytes(copy.deepcopy(document))
    # the caption check: a caption digital-convert read on a forced page, absent from the ATR's text, warns
    with_caption = copy.deepcopy(digital)
    with_caption["pages"].append(
        {
            "pageNumber": 2,
            "width": 595.0,
            "height": 842.0,
            "coordinateUnit": "pt",
            "blocks": [
                {
                    "id": "p2-b0",
                    "type": "caption",
                    "bbox": [72.0, 700.0, 300.0, 712.0],
                    "readingOrder": 0,
                    "content": "Obr. 46: Řez sondou",
                }
            ],
        }
    )
    _, warned = assemble(with_caption, atr, forced)
    assert warned["warnings"] == {"2": [CAPTION_LOSS]}, warned
    assert caption_found("Obr. 1: Pohled na sondu", "obr. 1: pohled na sondu") is True
    assert caption_found("Obr. 46: Řez sondou", "Obr. 48: Rez sondou") is False
    # a forced page the ATR did not return is an error, never a gap
    try:
        assemble(digital, atr, {2: "no_text_layer", 1: "lost_letters"})
    except AssembleError as exc:
        assert any("page 1 was forced" in p for p in exc.problems), exc.problems
    else:
        raise AssertionError("a forced page without the ATR's page must fail")
    print("atrium_assemble selftest: OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        _selftest()
        sys.exit(0)
    sys.exit(main())
