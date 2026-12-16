"""
tests/test_cli_service_parity.py
================================
The command line and the service read the same inputs and give the same results
(atrium-project#72, the service–CLI alignment of 2026-10-26).

Since v1.10.0-beta `run.py` reads PDFs as `/predict_document` does: pages rendered by the
service's own renderer (`service/pdf_render.py`, through `page_inputs.py`) at `PDF_RENDER_DPI`,
the `pages` selection, the same doc_id, and a born-digital baseline's page labels as the record
keys. `-f` writes its table like `-d`. The model is a stand-in on both sides (no torch here): it
answers by the colour of the page, so the two sides can only agree if they read the same pixels.

What differs on purpose, pinned below and explained in docs/how-it-works.md ("One model or five"):
the CLI's table rounds scores to 3 decimals, the service's answer does not.

v1.12.0-beta: the record's `category_confidence` has 3 decimals from both sides; `--best` averages the
members' unrounded scores with `ensemble.average_rdfs` (its copy in `parallel_best` is gone) and leaves
out a member that fails; `--pages` past the last page is exit 2, as the service's 422; `--raw` works
with `-f` on one image.
"""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pypdfium2")
pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")

from fastapi.testclient import TestClient  # noqa: E402

from model_registry import CATEGORIES  # noqa: E402
from tests.openapi_contract_data import prepare  # noqa: E402

prepare()

from service import api  # noqa: E402

#: (R, G, B) per page: a reddish page reads as DRAW, a bluish one as TEXT.
COLOURS = [(200, 120, 40), (40, 160, 220), (210, 90, 60)]
SCORE = 0.876543


def _pdf() -> bytes:
    from PIL import Image

    pages = [Image.new("RGB", (60, 80), color=colour) for colour in COLOURS]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=72, save_all=True, append_images=pages[1:])
    return buf.getvalue()


def _label(image) -> str:
    r, _, b = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
    return "DRAW" if r > b else "TEXT"


def _ranked(image, top_n):
    first = CATEGORIES.index(_label(image))
    second = CATEGORIES.index("PHOTO")
    return [(first, SCORE), (second, 1 - SCORE)][:top_n]


class _FakeClassifier:
    def __init__(self, checkpoint=None, num_labels=None, store_dir=None, **_):
        pass

    def load_model(self, path):
        pass

    def load_from_hub(self, repo, revision):
        pass

    def save_model(self, path):
        pass

    def top_n_predictions(self, image_input, top_n=1):
        from PIL import Image

        return _ranked(Image.open(image_input), top_n)

    def create_dataloader(self, image_paths, batch_size, ignored_paths=None):
        return list(image_paths)

    def infer_dataloader(self, dataloader, top_n, raw=False):
        from PIL import Image

        def ranked_or_none(path):
            # As the real loader: an image that cannot be read has no prediction (None).
            try:
                return _ranked(Image.open(path), len(CATEGORIES))
            except Exception:  # noqa: BLE001 (ultralytics patches Image.open and raises its own errors)
                return None

        ranked = [ranked_or_none(path) for path in dataloader]
        raws = (
            [None if pairs is None else [dict(pairs).get(i, 0.0) for i in range(len(CATEGORIES))] for pairs in ranked]
            if raw
            else None
        )
        return [None if pairs is None else pairs[:top_n] for pairs in ranked], raws


class _Manager:
    """The service's model manager, answering by colour as the fake classifier does."""

    device = "cpu"
    available_versions = ["v4.4"]

    def get_model_details(self, version):
        return "stub"

    def predict(self, image, version, topn):
        return [{"label": CATEGORIES[i], "score": s} for i, s in _ranked(image, topn)]

    def predict_detailed(self, image, version, topn):
        predictions = self.predict(image, version, topn)
        return {"predictions": predictions, "models_used": ["v4.4"], "per_model": {"v4.4": predictions}}


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """`run.main` with the torch-bound modules replaced: the classifier, the --best engine, YOLO."""
    fake_classifier = types.ModuleType("classifier")
    fake_classifier.ImageClassifier = _FakeClassifier
    fake_classifier.average_model_weights = lambda **_: None
    fake_classifier.split_data_80_10_10 = lambda *a, **k: None
    fake_classifier.split_data_from_folds = lambda *a, **k: None
    fake_best = types.ModuleType("parallel_best")
    fake_best.run_best_models = lambda **_: None
    fake_best.EnsembleMemberError = type("EnsembleMemberError", (RuntimeError,), {})
    fake_yolo = types.ModuleType("yolo_classifier")
    fake_yolo.YOLOClassifier = _FakeClassifier
    monkeypatch.setitem(sys.modules, "classifier", fake_classifier)
    monkeypatch.setitem(sys.modules, "parallel_best", fake_best)
    monkeypatch.setitem(sys.modules, "yolo_classifier", fake_yolo)
    import utils

    monkeypatch.setattr(utils, "tolerate_scan_quirks", lambda **_: None)  # process-wide Pillow switches
    monkeypatch.setenv("PDF_RENDER_DPI", "72")
    monkeypatch.chdir(tmp_path)
    from run import main

    return main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "manager", _Manager())
    monkeypatch.setenv("PDF_RENDER_DPI", "72")
    return TestClient(api.app)


def _table(tmp_path: Path):
    import pandas as pd

    (path,) = list((tmp_path / "result" / "tables").glob("*_TOP-*.csv"))
    return pd.read_csv(path)


def _born_digital(doc_id: str, labels, *, validate: bool = True) -> dict:
    """A record as the record builder writes it: rows keyed by `page_index`, each `page` its physical
    number (ARÚP, atrium-project#84, 13 December). `validate=False` builds a record that breaks that
    rule on purpose, to show both sides refuse a page key that names another page."""
    from atrium_document import DocumentRecord, validate_document

    canvas = {"width": 60.0, "height": 80.0, "unit": "pt"}
    record = DocumentRecord(doc_id, "ocr-postprocess")
    record.set_source(sha512="0" * 128, filename=f"{doc_id}.pdf", media_type="application/pdf", origin="digital")
    record.merge_block(
        "pages",
        [
            {"page": label, "page_index": i, "canvas": canvas, "content_status": "empty"}
            for i, label in enumerate(labels, start=1)
        ],
        key_fields=["page_index"],
    )
    data = record.to_dict()
    if validate:
        validate_document(data)
    return data


def test_a_pdf_is_classified_page_by_page_on_both_sides(cli, client, tmp_path):
    pdf = tmp_path / "CTX01.pdf"
    pdf.write_bytes(_pdf())
    out = tmp_path / "CTX01.document.json"
    assert cli(["-rev", "v4.4", "-f", str(pdf), "--no-hf", "-tn", "1", "--document-json-out", str(out)]) == 0

    table = _table(tmp_path)
    cli_pages = {int(row.PAGE): row["CLASS-1"] for _, row in table.iterrows()}
    body = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1, "document_json_out": "true"},
        files={"file": ("CTX01.pdf", pdf.read_bytes(), "application/pdf")},
    ).json()
    service_pages = {page["page_index"]: page["predictions"][0]["label"] for page in body["pages"]}
    assert cli_pages == service_pages == {1: "DRAW", 2: "TEXT", 3: "DRAW"}
    assert set(table["FILE"]) == {body["document_json"]["doc_id"]} == {"CTX01"}
    cli_record = json.loads(out.read_text(encoding="utf-8"))
    assert cli_record["page_categories"] == body["document_json"]["page_categories"]


def test_the_page_selection_means_the_same_on_both_sides(cli, client, tmp_path):
    pdf = tmp_path / "CTX02.pdf"
    pdf.write_bytes(_pdf())
    assert cli(["-rev", "v4.4", "-f", str(pdf), "--no-hf", "-tn", "1", "--pages", "2-3"]) == 0
    body = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1, "pages": "2-3"},
        files={"file": ("CTX02.pdf", pdf.read_bytes(), "application/pdf")},
    ).json()
    assert sorted(int(p) for p in _table(tmp_path)["PAGE"]) == [page["page_index"] for page in body["pages"]] == [2, 3]


def test_a_born_digital_baseline_gets_its_own_page_labels_on_both_sides(cli, client, tmp_path):
    """Both sides key the rows by `page_index` and `page_categories` by the record's own pages, the
    physical numbers (record schema 2.0, H2; atrium-project#84, 13 December)."""
    pdf = tmp_path / "CTX03.pdf"
    pdf.write_bytes(_pdf())
    baseline = _born_digital("CTX03", ["1", "2", "3"])
    seed = tmp_path / "seed.document.json"
    seed.write_text(json.dumps(baseline), encoding="utf-8")
    out = tmp_path / "out.document.json"
    assert (
        cli(
            [
                "-rev",
                "v4.4",
                "-f",
                str(pdf),
                "--no-hf",
                "-tn",
                "1",
                "--document-json",
                str(seed),
                "--document-json-out",
                str(out),
            ]
        )
        == 0
    )
    body = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1},
        files={
            "file": ("CTX03.pdf", pdf.read_bytes(), "application/pdf"),
            "document_json": ("seed.document.json", json.dumps(baseline).encode("utf-8"), "application/json"),
        },
    ).json()
    cli_record = json.loads(out.read_text(encoding="utf-8"))
    assert (
        cli_record["page_categories"]
        == body["document_json"]["page_categories"]
        == {
            "1": "DRAW",
            "2": "TEXT",
            "3": "DRAW",
        }
    )


def test_a_directory_of_pdfs_and_images_in_any_case(cli, tmp_path):
    from PIL import Image

    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "DOCA.pdf").write_bytes(_pdf())
    Image.new("RGB", (60, 80), color=COLOURS[1]).save(pages / "DOCB-1.PNG")
    Image.new("RGB", (60, 80), color=COLOURS[0]).save(pages / "DOCB-2.jpg")
    out_dir = tmp_path / "records"
    assert (
        cli(
            [
                "-rev",
                "v4.4",
                "-d",
                str(pages),
                "-ff",
                "png,JPG,pdf",
                "--no-hf",
                "-tn",
                "1",
                "--document-json-out-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    table = _table(tmp_path)
    got = {(row.FILE, int(row.PAGE)): row["CLASS-1"] for _, row in table.iterrows()}
    assert got == {
        ("DOCA", 1): "DRAW",
        ("DOCA", 2): "TEXT",
        ("DOCA", 3): "DRAW",
        ("DOCB", 1): "TEXT",
        ("DOCB", 2): "DRAW",
    }
    assert sorted(p.name for p in out_dir.iterdir()) == ["DOCA.document.json", "DOCB.document.json"]


def test_pdfs_are_left_out_unless_the_formats_name_them(cli, tmp_path):
    """The default `-ff png` keeps a directory run as it was: a PDF next to its page images is
    not classified twice."""
    from PIL import Image

    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "DOCA.pdf").write_bytes(_pdf())
    Image.new("RGB", (60, 80), color=COLOURS[1]).save(pages / "DOCA-1.png")
    assert cli(["-rev", "v4.4", "-d", str(pages), "--no-hf", "-tn", "1"]) == 0
    assert list(_table(tmp_path)["FILE"]) == ["DOCA"]
    assert len(_table(tmp_path)) == 1


def test_a_single_image_now_writes_the_table_and_the_record(cli, client, tmp_path):
    from PIL import Image

    image = tmp_path / "CTX04-7.png"
    Image.new("RGB", (60, 80), color=COLOURS[0]).save(image)
    out_dir = tmp_path / "records"
    assert cli(["-rev", "v4.4", "-f", str(image), "--no-hf", "-tn", "2", "--document-json-out-dir", str(out_dir)]) == 0
    table = _table(tmp_path)
    assert list(table.columns[:2]) == ["FILE", "PAGE"]
    row = table.iloc[0]
    assert (row.FILE, int(row.PAGE), row["CLASS-1"]) == ("CTX04", 7, "DRAW")
    body = client.post(
        "/predict_image",
        data={"version": "v4.4", "topn": 2, "document_json_out": "true"},
        files={"file": ("CTX04-7.png", image.read_bytes(), "image/png")},
    ).json()
    cli_record = json.loads((out_dir / "CTX04.document.json").read_text(encoding="utf-8"))
    assert cli_record["page_categories"] == body["document_json"]["page_categories"] == {"7": "DRAW"}
    # Kept apart on purpose: the table rounds to 3 decimals, the answer does not.
    assert row["SCORE-1"] == round(SCORE, 3)
    assert body["predictions"][0]["score"] == SCORE
    # The record says the same from both: 3 decimals (it said 0.877 and 0.876543).
    cli_pages = {p["page_index"]: p["category_confidence"] for p in cli_record["pages"]}
    service_pages = {p["page_index"]: p["category_confidence"] for p in body["document_json"]["pages"]}
    assert cli_pages == service_pages == {7: round(SCORE, 3)}


def test_raw_with_one_image_writes_the_raw_table(cli, tmp_path):
    from PIL import Image

    image = tmp_path / "CTX05-1.png"
    Image.new("RGB", (60, 80), color=COLOURS[1]).save(image)
    assert cli(["-rev", "v4.4", "-f", str(image), "--no-hf", "-tn", "1", "--raw"]) == 0
    assert len(list((tmp_path / "result" / "tables").glob("*_RAW.csv"))) == 1


def test_pages_past_the_end_are_refused_alike(cli, client, tmp_path):
    pdf = tmp_path / "CTX06.pdf"
    pdf.write_bytes(_pdf())
    with pytest.raises(SystemExit) as caught:
        cli(["-f", str(pdf), "--no-hf", "-tn", "1", "--pages", "4"])
    assert caught.value.code == 2
    # Exit 2, and the paradata say so (they said `completed`).
    run = _cli_paradata(tmp_path)
    assert run["action_status"] == "failed" and run["error"].startswith("--pages: page 4 was asked for")
    response = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1, "pages": "4"},
        files={"file": ("CTX06.pdf", pdf.read_bytes(), "application/pdf")},
    )
    assert response.status_code == 422 and response.json()["detail"].startswith("pages:")


def test_document_json_out_with_a_directory_run_is_refused(cli, tmp_path):
    with pytest.raises(SystemExit) as caught:
        cli(["-d", str(tmp_path), "--document-json-out", "x.document.json"])
    assert caught.value.code == 2


def test_a_malformed_page_selection_is_refused_by_both(cli, client, tmp_path):
    with pytest.raises(SystemExit) as caught:
        cli(["-f", "x.pdf", "--pages", "3-1"])
    assert caught.value.code == 2
    response = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1, "pages": "3-1"},
        files={"file": ("x.pdf", _pdf(), "application/pdf")},
    )
    assert response.status_code == 422


def test_the_service_recognises_an_image_or_a_pdf_sent_without_its_media_type(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (60, 80), color=COLOURS[1]).save(buf, format="PNG")
    image = client.post(
        "/predict_image",
        data={"version": "v4.4", "topn": 1},
        files={"file": ("page-1", buf.getvalue(), "application/octet-stream")},
    )
    assert image.status_code == 200, image.text
    assert image.json()["predictions"][0]["label"] == "TEXT"
    pdf = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1},
        files={"file": ("scan", _pdf(), "application/octet-stream")},
    )
    assert pdf.status_code == 200, pdf.text
    assert [p["page_index"] for p in pdf.json()["pages"]] == [1, 2, 3]
    not_an_image = client.post(
        "/predict_image",
        data={"version": "v4.4", "topn": 1},
        files={"file": ("x", b"plain text", "application/octet-stream")},
    )
    assert not_an_image.status_code == 415
    not_a_pdf = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1},
        files={"file": ("x", b"plain text", "application/octet-stream")},
    )
    assert not_a_pdf.status_code == 415


def test_per_model_is_opt_in(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (60, 80), color=COLOURS[0]).save(buf, format="PNG")
    files = {"file": ("p-1.png", buf.getvalue(), "image/png")}
    plain = client.post("/predict_image", data={"version": "v4.4", "topn": 1}, files=files).json()
    assert plain["per_model"] is None
    detailed = client.post(
        "/predict_image", data={"version": "v4.4", "topn": 1, "per_model": "true"}, files=files
    ).json()
    assert detailed["per_model"] == {"v4.4": [{"label": "DRAW", "score": SCORE}]}
    pages = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1, "per_model": "true"},
        files={"file": ("d.pdf", _pdf(), "application/pdf")},
    ).json()["pages"]
    assert all(page["per_model"]["v4.4"] == page["predictions"] for page in pages)


def test_a_transparent_page_is_put_on_white_on_both_sides():
    """Since v1.11.0-beta (atrium-project#72): the service composites a transparent page onto white,
    as the CLI's loaders (classifier.py) always did, through the same function. Before, it converted
    straight to RGB, and a fully transparent pixel kept the colour stored under it (here black)."""
    from PIL import Image

    from page_inputs import flatten_on_white

    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert flatten_on_white(rgba).getpixel((0, 0)) == (255, 255, 255)
    assert api._decode_image(rgba).getpixel((0, 0)) == (255, 255, 255)
    half = Image.new("RGBA", (4, 4), (0, 0, 0, 128))
    assert api._decode_image(half).getpixel((0, 0)) == flatten_on_white(half).getpixel((0, 0)) != (0, 0, 0)
    rgb = Image.new("RGB", (4, 4), (10, 20, 30))
    assert api._decode_image(rgb).getpixel((0, 0)) == (10, 20, 30)


#: Three members' own top-3 (renormalised over their three best), as `topn_pairs` gives them.
MEMBERS = {
    "v1.4": [("TEXT", 0.6), ("TEXT_T", 0.3), ("LINE_T", 0.1)],
    "v2.4": [("TEXT_T", 0.5), ("TEXT", 0.4), ("TEXT_P", 0.1)],
    "v3.4": [("TEXT", 0.7), ("TEXT_P", 0.2), ("TEXT_T", 0.1)],
}


def test_the_ensemble_is_averaged_alike():
    """Since v1.11.0-beta both sides average the members' own top-N, summed per category and divided
    by the members that answered (the CLI's `--best`): the service used to average all eleven
    probabilities, so a page near a tie could get another second or third category."""
    import pandas as pd

    from ensemble import average_prediction_dicts, average_rdfs

    frames = {
        rev: pd.DataFrame(
            [
                {"FILE": "doc", "PAGE": 1}
                | {f"CLASS-{r}": label for r, (label, _) in enumerate(ranked, start=1)}
                | {f"SCORE-{r}": score for r, (_, score) in enumerate(ranked, start=1)}
            ]
        )
        for rev, ranked in MEMBERS.items()
    }
    cli = average_rdfs(frames, top_N=3, revision_best_models=dict.fromkeys(MEMBERS))
    service = average_prediction_dicts(
        [[{"label": label, "score": score} for label, score in ranked] for ranked in MEMBERS.values()],
        CATEGORIES,
        3,
    )
    row = cli.iloc[0]
    assert (
        [row["CLASS-1"], row["CLASS-2"], row["CLASS-3"]]
        == [p["label"] for p in service]
        == ["TEXT", "TEXT_T", "TEXT_P"]
    )
    assert [row["SCORE-1"], row["SCORE-2"], row["SCORE-3"]] == pytest.approx([p["score"] for p in service])
    assert service[0]["score"] == pytest.approx((0.6 + 0.4 + 0.7) / 3)


def test_the_service_asks_each_member_for_its_top_n():
    """The service's ensemble runs each member with the request's `topn`, not with all eleven."""
    pytest.importorskip("torch")
    from PIL import Image

    from ensemble import average_prediction_dicts
    from service.inference import ModelManager

    asked = []
    manager = ModelManager()
    manager.available_versions = list(MEMBERS)

    def member(version, image, topn):
        asked.append(topn)
        return [{"label": label, "score": score} for label, score in MEMBERS[version][:topn]]

    manager._run_single_inference = member
    answer = manager._predict_averaged(Image.new("RGB", (4, 4)), 3)
    assert asked == [3, 3, 3]
    assert answer["models_used"] == list(MEMBERS)
    assert answer["predictions"] == average_prediction_dicts(
        [[{"label": label, "score": score} for label, score in ranked] for ranked in MEMBERS.values()], CATEGORIES, 3
    )


def test_the_formats_are_read_in_any_case_and_a_pdf_by_its_content(tmp_path):
    from page_inputs import is_pdf, parse_formats, scrape

    assert parse_formats("png, JPG ,.tif") == {"png", "jpg", "tif"}
    assert parse_formats("") == {"png"}
    renamed = tmp_path / "scan.bin"
    renamed.write_bytes(_pdf())
    assert is_pdf(renamed) and not is_pdf(tmp_path / "missing.pdf")
    (tmp_path / "sub").mkdir()
    for name in ("a.PNG", "sub/b.png", "c.jpeg", "d.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert [Path(p).name for p in scrape(tmp_path, {"png"})] == ["a.PNG", "b.png"]
    assert [Path(p).name for p in scrape(tmp_path, {"png"}, inner=False)] == ["a.PNG"]


def test_best_averages_unrounded_scores_and_a_failing_member_fails_the_run(monkeypatch, tmp_path):
    """The `--best` engine on stand-in members: the average is the service's over the members,
    rounded only in the table. A member that cannot load fails the run, as it fails the service's
    request (atrium-project#84; it used to be left out of the average)."""
    pytest.importorskip("torch")
    import pandas as pd

    import parallel_best
    from ensemble import average_prediction_dicts

    scores = {"v1.4": [(0, 0.61234), (1, 0.38766)], "v2.4": [(1, 0.55555), (0, 0.44445)]}

    class Member:
        def __init__(self, checkpoint=None, num_labels=None, store_dir=None):
            pass

        def load_model(self, path):
            self.rev = {"model_v14": "v1.4", "model_v24": "v2.4"}.get(Path(path).name)
            if self.rev is None:
                raise OSError("no weights")

        def create_dataloader(self, images, batch):
            return images

        def infer_dataloader(self, loader, top_n, raw=False):
            return [scores[self.rev][:top_n] for _ in loader], None

    fake = types.ModuleType("classifier")
    fake.ImageClassifier = Member
    monkeypatch.setitem(sys.modules, "classifier", fake)
    image = tmp_path / "DOC-1.png"
    image.write_bytes(b"x")
    with pytest.raises(parallel_best.EnsembleMemberError, match="v3.4"):
        parallel_best.run_best_models(
            [str(image)],
            CATEGORIES,
            {"v1.4": "a", "v2.4": "b", "v3.4": "c"},
            str(tmp_path),
            str(tmp_path),
            1,
            2,
            str(tmp_path),
            "t",
        )
    avg_path = parallel_best.run_best_models(
        [str(image)],
        CATEGORIES,
        {"v1.4": "a", "v2.4": "b"},
        str(tmp_path),
        str(tmp_path),
        1,
        2,
        str(tmp_path),
        "t",
    )
    row = pd.read_csv(avg_path).iloc[0]
    expected = average_prediction_dicts(
        [[{"label": CATEGORIES[i], "score": s} for i, s in ranked] for ranked in scores.values()], CATEGORIES, 2
    )
    assert [row["CLASS-1"], row["CLASS-2"]] == [p["label"] for p in expected]
    assert [row["SCORE-1"], row["SCORE-2"]] == [round(p["score"], 3) for p in expected]


# ── the defaults and the paradata (atrium-project#84) ───────────────────────────────────────────


def _image(label: str):
    from PIL import Image

    return Image.new("RGB", (60, 80), color=COLOURS[0] if label == "DRAW" else COLOURS[1])


def _cli_paradata(tmp_path: Path) -> dict:
    (path,) = list((tmp_path / "result" / "paradata").glob("*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def test_both_sides_default_to_the_ensemble_and_record_its_revisions(cli, client, tmp_path, monkeypatch):
    """No `-rev`/`version`: the five-model ensemble on both sides, named in `parameters.revisions`."""
    from model_registry import REVISION_BEST_MODELS

    calls = []
    monkeypatch.setattr(sys.modules["parallel_best"], "run_best_models", lambda **kw: calls.append(kw) or None)
    image = tmp_path / "CTX05-1.png"
    _image("DRAW").save(image)
    assert cli(["-f", str(image), "--no-hf", "-tn", "1"]) == 0
    assert len(calls) == 1 and calls[0]["revision_best_models"] == REVISION_BEST_MODELS
    cli_run = _cli_paradata(tmp_path)

    monkeypatch.setattr(api.manager, "available_versions", list(REVISION_BEST_MODELS), raising=False)
    body = client.post(
        "/predict_image", data={"topn": 1}, files={"file": ("CTX05-1.png", image.read_bytes(), "image/png")}
    ).json()
    service_run = body["paradata"]["paradataRecord"]
    assert cli_run["parameters"]["revisions"] == service_run["parameters"]["revisions"] == list(REVISION_BEST_MODELS)
    assert cli_run["config"]["revision"] == service_run["config"]["revision"]
    assert cli_run["config"]["top_n"] == service_run["config"]["top_n"] == 1
    assert cli_run["parameters"]["page_selection"] == service_run["parameters"]["page_selection"]


def test_an_unreadable_page_fails_its_document_on_both_sides(cli, client, tmp_path):
    """D13 (atrium-project#84): the service refuses an image it cannot read; the batch writes no record
    for a document with such a page, lists it as skipped and exits 1."""
    folder = tmp_path / "in"
    folder.mkdir()
    _image("DRAW").save(folder / "CTX06-1.png")
    (folder / "CTX06-2.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    _image("TEXT").save(folder / "CTX07-1.png")
    records = tmp_path / "records"
    argv = ["-rev", "v4.4", "-d", str(folder), "--no-hf", "-tn", "1", "--document-json-out-dir", str(records)]
    assert cli(argv) == 1
    assert sorted(p.name for p in records.glob("*.document.json")) == ["CTX07.document.json"]
    run = _cli_paradata(tmp_path)
    # Exit 1, and the paradata say so before they are written (they said `completed`).
    assert run["action_status"] == "failed" and "CTX06" in run["error"]
    skipped = {Path(e["file"]).name: e["reason"] for e in run["skipped_files_detail"]}
    assert skipped["CTX06-2.png"] == "unreadable image"
    assert skipped["CTX06.document.json"] == "a page image could not be read: no record"
    response = client.post(
        "/predict_image",
        data={"version": "v4.4", "topn": 1},
        files={"file": ("CTX06-2.png", (folder / "CTX06-2.png").read_bytes(), "image/png")},
    )
    assert response.status_code == 422


def test_a_document_straddling_chunks_is_written_whole_or_not_at_all(cli, tmp_path, monkeypatch):
    """D13 (atrium-project#84), `--chunk`: the records are written after the last chunk. A document whose
    pages straddle chunks used to keep the record an earlier chunk wrote when a later chunk found an
    unreadable page; the run exited 1 over a partial record."""
    import configparser

    real_getint = configparser.ConfigParser.getint

    def two_per_chunk(self, section, option, *args, **kwargs):
        if (section, option) == ("INPUT", "chunk_size"):
            return 2
        return real_getint(self, section, option, *args, **kwargs)

    monkeypatch.setattr(configparser.ConfigParser, "getint", two_per_chunk)
    folder = tmp_path / "in"
    folder.mkdir()
    # Sorted, in chunks of two: [CTX08-1, CTX08-2], [CTX08-3, CTX09-1], [CTX09-2, CTX09-3].
    _image("DRAW").save(folder / "CTX08-1.png")
    _image("TEXT").save(folder / "CTX08-2.png")
    (folder / "CTX08-3.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    for n, label in ((1, "TEXT"), (2, "DRAW"), (3, "TEXT")):
        _image(label).save(folder / f"CTX09-{n}.png")
    records = tmp_path / "records"
    argv = [
        "-rev",
        "v4.4",
        "-d",
        str(folder),
        "--chunk",
        "--no-hf",
        "-tn",
        "1",
        "--document-json-out-dir",
        str(records),
    ]
    assert cli(argv) == 1
    assert sorted(p.name for p in records.glob("*.document.json")) == ["CTX09.document.json"]
    record = json.loads((records / "CTX09.document.json").read_text(encoding="utf-8"))
    assert sorted(record["page_categories"]) == ["1", "2", "3"]
    run = _cli_paradata(tmp_path)
    assert run["action_status"] == "failed" and "CTX08" in run["error"]
    skipped = [Path(e["file"]).name for e in run["skipped_files_detail"]]
    assert skipped.count("CTX08.document.json") == 1, "the record's skip is logged once, not per chunk"
    assert not any("CTX08.document.json" in str(o) for o in run.get("outputs", []))


def test_a_position_that_is_another_pages_label_is_refused_on_both_sides(cli, client, tmp_path):
    """D13: the PDF's third page has no label in the record, and "3" is the second page's label, so
    its category would land on that page, or the record would lack it. The service answers 422
    `page_label_conflict`; the command line writes no record, says why and exits 1. Both used to
    leave the page out of the record without a word."""
    pdf = tmp_path / "CTX08.pdf"
    pdf.write_bytes(_pdf())
    baseline = _born_digital("CTX08", ["1", "3"], validate=False)
    seed = tmp_path / "seed.document.json"
    seed.write_text(json.dumps(baseline), encoding="utf-8")
    out = tmp_path / "out.document.json"
    argv = ["-rev", "v4.4", "-f", str(pdf), "--no-hf", "-tn", "1", "--document-json", str(seed)]
    assert cli([*argv, "--document-json-out", str(out)]) == 1
    assert not out.exists()
    run = _cli_paradata(tmp_path)
    assert run["action_status"] == "failed" and "CTX08" in run["error"]
    skipped = {e["file"]: e["reason"] for e in run["skipped_files_detail"]}
    conflict = 'page 3 has no label in the record, and "3" is the label of page_index 2'
    assert skipped["CTX08.document.json"] == f"{conflict}: no record"
    assert len(_table(tmp_path)) == 3, "the table keeps every page"
    response = client.post(
        "/predict_document",
        data={"version": "v4.4", "topn": 1},
        files={
            "file": ("CTX08.pdf", pdf.read_bytes(), "application/pdf"),
            "document_json": ("seed.document.json", json.dumps(baseline).encode("utf-8"), "application/json"),
        },
    )
    assert response.status_code == 422
    assert response.json()["cause"] == "page_label_conflict" and conflict in response.json()["detail"]


def test_the_conflict_does_not_matter_without_a_record(cli, tmp_path):
    """No record asked for: the pages are classified into the table as ever, exit 0."""
    pdf = tmp_path / "CTX09.pdf"
    pdf.write_bytes(_pdf())
    seed = tmp_path / "seed.document.json"
    seed.write_text(json.dumps(_born_digital("CTX09", ["1", "3"], validate=False)), encoding="utf-8")
    assert cli(["-rev", "v4.4", "-f", str(pdf), "--no-hf", "-tn", "1", "--document-json", str(seed)]) == 0
    assert _cli_paradata(tmp_path)["action_status"] == "completed"


def test_a_run_that_stops_on_an_error_says_failed(cli, tmp_path, monkeypatch):
    """`fail()` before `finalize()` whenever the run exits non-zero (D13): a traceback too."""

    def broken(self, dataloader, top_n, raw=False):
        raise RuntimeError("the model ran out of memory")

    monkeypatch.setattr(_FakeClassifier, "infer_dataloader", broken)
    folder = tmp_path / "in"
    folder.mkdir()
    _image("DRAW").save(folder / "CTX10-1.png")
    with pytest.raises(RuntimeError, match="out of memory"):
        cli(["-rev", "v4.4", "-d", str(folder), "--no-hf", "-tn", "1"])
    run = _cli_paradata(tmp_path)
    assert run["action_status"] == "failed" and run["error"] == "the model ran out of memory"
