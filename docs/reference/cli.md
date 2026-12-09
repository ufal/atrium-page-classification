# Command line: `run.py`

For anyone who runs the command line and wants the exact flag: every flag of `run.py`, its default and what it does,
as `build_parser()` in [run.py](../../run.py) defines them.
Examples of their use: [../usage.md](../usage.md). `python3 run.py -h` prints the same list. Training, evaluation, the
YOLO backend and the decision-model experiment are on the `research` branch, not in this command line.

Defaults come from [setup/config.txt](../../setup/config.txt), read before the parser is built
([../configuration.md](../configuration.md)). Flags written `--x / --no-x` are `argparse.BooleanOptionalAction`:
`--no-x` overrides a `True` in the config file, which a bare `store_true` could not do.

On this page:
[Input and output](#input-and-output) ·
[Model selection](#model-selection) ·
[Ensemble](#ensemble) ·
[The document record](#the-document-record)

## Input and output

| Flag                   | Default                        | What it does                                                                                                                       |
|------------------------|--------------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| `-f`, `--file`         | none                           | a single page image (its one-row table is written too), or a PDF, recognised by its content: its pages are rendered and classified |
| `-d`, `--directory`    | none                           | a folder of unprocessed pages                                                                                                      |
| `--dir`                | off                            | process the folder named in `[INPUT] FOLDER_INPUT` instead of passing `-d`                                                         |
| `-ff`, `--file_format` | `png` (`[SETUP] files_format`) | the extensions to collect from a directory, comma-separated, any case (`png,jpg,tif`); `pdf` adds the PDFs, rendered               |
| `--pages`              | none (every page)              | PDF inputs only: the pages to classify, `1,3,5-7`, as `/predict_document`'s `pages`; a malformed value exits 2                     |
| `--inner / --no-inner` | `True` (`[SETUP] inner`)       | recurse into nested folders                                                                                                        |
| `--chunk / --no-chunk` | `False` (`[INPUT] chunking`)   | write predictions in chunks of `[INPUT] chunk_size` (100), appending to the output file; records are written after the last chunk  |
| `-tn`, `--topn`        | `3` (`[SETUP] top_N`)          | how many categories to report, 1–11; another value exits 2                                                                         |
| `--raw / --no-raw`     | `False` (`[SETUP] raw`)        | also write the scores of all eleven categories                                                                                     |

Input is chosen only by `-f`, `-d` or `--dir`; without one of them nothing is processed. A PDF is rendered at
`PDF_RENDER_DPI` (300) by the service's renderer, its pages named `<doc_id>-<page>`.

## Model selection

| Flag                 | Default                                                     | What it does                                                                                                                             |
|----------------------|-------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `-m`, `--model`      | `./model/model_<[HF] revision without dots>` (`model_main`) | the folder of the model to load; with `-rev` it becomes `./model/model_<revision without dots>`                                          |
| `-b`, `--base`       | `timm/regnety_160.swag_ft_in1k` (`[SETUP] base_model`)      | the base model of a revision that `model_registry.py` does not list                                                                      |
| `-rev`, `--revision` | unset: the ensemble                                         | the Hugging Face revision, `vN.M`: one model instead of the ensemble; a revision no key of `REVISION_TO_BASE_MODEL` matches is refused   |
| `--hf / --no-hf`     | `False` (`[HF] use_hf`)                                     | take the model and processor from the Hugging Face Hub, and save them under `./model/`; with the ensemble, every member the folder lacks |
| `--models-dir`       | unset                                                       | a staged folder (`model/`, `checkpoint/`, `hf/`): `--hf` fills it, runs without it read it offline                                       |

A listed revision builds on its own base model, whatever `-b` or the config says
([models](models.md#how-a-revision-is-named)). The registry's keys are the exact revisions `v1.3`–`v5.3` and
`v1.4`–`v5.4`, and the prefixes `v3.`, `v4.`, `v5.` and `v6.`–`v12.`; a revision that matches none of them is refused
before anything loads (`Revision … is not supported`). That includes `main`, although `-h` names it (leave `-rev` out
to use `[HF] revision`), and the early `v1.2` and `v2.0`–`v2.2`.

## Ensemble

| Flag                   | Default                                    | What it does                                                                                                                                   |
|------------------------|--------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| `--best`               | on when classifying without `-rev` or `-m` | run the five models of the ensemble, the service's `version=all`; the result is averaged into one Top-N CSV. A member that fails fails the run |
| `--parallel`           | off                                        | the memory-aware grouped engine for `--best`; CUDA only, and it falls back to the sequential path otherwise                                    |
| `--no-average-best`    | off                                        | skip the averaging; write only the wide `BEST_5_models_TOP-1.csv` for manual processing                                                        |
| `--save-intermediates` | off                                        | also write each model's own `{date-time}_{revision without its dot}_TOP-{N}.csv` (`_v44_`) before averaging                                    |

How the engine schedules the models: [../how-it-works.md](../how-it-works.md#the-memory-aware---best-engine).

## The document record

| Flag                                                 | Default                            | What it does                                                    |
|------------------------------------------------------|------------------------------------|-----------------------------------------------------------------|
| `--document-json`                                    | `[DOCUMENT] document_json`         | the baseline record, for a single-file run                      |
| `--document-json-out`                                | `[DOCUMENT] document_json_out`     | where to write the updated record                               |
| `--document-json-dir`                                | `[DOCUMENT] document_json_dir`     | a baseline directory, for a batch run                           |
| `--document-json-out-dir`                            | `[DOCUMENT] document_json_out_dir` | the output directory, one `<doc_id>.document.json` per document |
| `--strict-document-json / --no-strict-document-json` | `False` (`[DOCUMENT] strict`)      | turn ownership and schema warnings into errors                  |
| `--paradata-dir`                                     | `<FOLDER_RESULTS>/paradata`        | where the paradata file is written; unset, `$PARADATA_DIR`      |

The record is opt-in and a no-op unless an output path or directory is set, on the command line or in the config.
`-f` with `--document-json-out-dir` writes `<doc_id>.document.json` there (its baseline from `--document-json-dir`);
`-d` with `--document-json-out` exits 2, as one path cannot hold a folder's records. The pages of a PDF are written
under the baseline's own page rows (`pages[].page_index`), as `/predict_document` writes them.
What the record holds: [outputs.md](outputs.md#the-document-record).
