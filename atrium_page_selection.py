"""
atrium_page_selection.py  –  Which pages page-classification classifies (atrium-project#84 decision 4).

ARÚP's rule (#84, comment 7): page-classification classifies the pages forced to the ATR and every
page that shows a picture, a chart or a drawing, of a PDF or of an office document. What a page shows
is layout, and docproc describes it with blocks (decision 6): a picture, chart or drawing is a
`figure` block (the ATR may also type one `image` or `chart`). So the selection reads the docproc, not
a separate list.

docproc 1.1 (the draft in ARUP-CAS/aiscr-docs-pipeline#21, pending #22) gives every page of the
original one entry in `metadata.routing.pages[]`: `route` (`digital-convert`, `atr`, `empty`),
`text_layer_verdict` and `forced`. Two docprocs are read here:

* **digital-convert's own**, before the pipeline forces anything: every entry has `forced: false`, and
  the pages it cannot read are routed `atr`. Those are the pages the route step forces, so
  `select_pages(docproc, assembled=False)` takes the `atr` pages (`atr_pages()`);
* **the assembled docproc** the pipeline stores: a page the caller forced has `forced: true` and is
  routed `atr`. An `atr` page need not be forced (the ATR may also read a page it was not asked to), so
  `select_pages(docproc, assembled=True)` takes the forced pages only (`forced_pages()`).

Both add the **pages with a figure block** (`FIGURE_TYPES`). A figure's labels are `text` blocks with
`readingOrderRole: figure-text`, not figure blocks, so they select nothing on their own.

The caller selects (the pipeline's route step, the hub's E2E lanes) and passes the pages and the rule's
key to page-classification, which records both in its paradata `parameters` with the rule's statement
(`RULES`), so a page without a category reads as "not selected", not as a gap. In the pipeline
page-classification runs beside the ATR, so the route step applies `select_pages(..., assembled=False)`
to digital-convert's docproc.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

#: Block types that show a picture, a chart or a drawing: digital-convert writes `figure`; the ATR's
#: schema also has `image` and `chart`.
FIGURE_TYPES = frozenset({"figure", "image", "chart"})

#: The route of a page the ATR reads (docproc 1.1).
ROUTE_ATR = "atr"

#: The selection rules a caller may name, with the statement page-classification records.
FORCED_AND_FIGURES = "forced+figures"
EXPLICIT = "explicit"
ALL = "all"
RULES: Dict[str, str] = {
    FORCED_AND_FIGURES: (
        "the pages forced to the ATR and the pages with figure blocks (pictures, charts, drawings) in the "
        "docproc; a page without a category was not selected (atrium-project#84 decision 4)"
    ),
    EXPLICIT: "the pages the caller listed; a page without a category was not selected",
    ALL: "every page of the document",
}


def _routing(docproc: Dict[str, Any]) -> List[Dict[str, Any]]:
    metadata = docproc.get("metadata") if isinstance(docproc, dict) else None
    routing = (metadata or {}).get("routing") or {}
    return [row for row in routing.get("pages") or [] if isinstance(row, dict)]


def _pages(docproc: Dict[str, Any]) -> List[Dict[str, Any]]:
    pages = docproc.get("pages") if isinstance(docproc, dict) else None
    return [page for page in pages or [] if isinstance(page, dict)]


def _number(value: Any) -> int:
    return int(value)


def forced_pages(docproc: Dict[str, Any]) -> List[int]:
    """The pages the caller forced to the ATR: routing entries with `forced: true`."""
    return sorted({_number(row["page"]) for row in _routing(docproc) if row.get("forced") is True})


def atr_pages(docproc: Dict[str, Any]) -> List[int]:
    """The pages routed `atr`: on digital-convert's docproc, the pages it cannot read."""
    return sorted({_number(row["page"]) for row in _routing(docproc) if row.get("route") == ROUTE_ATR})


def figure_pages(docproc: Dict[str, Any]) -> List[int]:
    """The pages holding a picture, chart or drawing block (`FIGURE_TYPES`)."""
    return sorted(
        {
            _number(page["pageNumber"])
            for page in _pages(docproc)
            if any(isinstance(b, dict) and b.get("type") in FIGURE_TYPES for b in page.get("blocks") or [])
        }
    )


def select_pages(docproc: Dict[str, Any], *, assembled: bool) -> List[int]:
    """The pages rule `forced+figures` selects, sorted: the forced pages (`forced_pages()` on an
    assembled docproc, `atr_pages()` on digital-convert's own) and the pages with figure blocks."""
    forced = forced_pages(docproc) if assembled else atr_pages(docproc)
    return sorted(set(forced) | set(figure_pages(docproc)))


def rule_statement(rule: str) -> str:
    """The statement recorded for a rule; ValueError for a rule not in `RULES`."""
    if rule not in RULES:
        raise ValueError(f"page selection {rule!r} is not one of {sorted(RULES)}")
    return RULES[rule]


def as_page_list(pages: Iterable[int]) -> str:
    """The pages as page-classification's `pages` field takes them (`1,3,5`)."""
    return ",".join(str(int(p)) for p in sorted(set(pages)))


__all__ = [
    "ALL",
    "EXPLICIT",
    "FIGURE_TYPES",
    "FORCED_AND_FIGURES",
    "ROUTE_ATR",
    "RULES",
    "as_page_list",
    "atr_pages",
    "figure_pages",
    "forced_pages",
    "rule_statement",
    "select_pages",
]
