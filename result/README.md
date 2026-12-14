# Results

What the files in this folder are: two demonstration runs over [small_data_samples](../small_data_samples), which
show the output format of the command line, and the evaluation tables of the models. The demonstration runs are not
evaluation data and measure no accuracy. The evaluation itself (what each table measures, the `vX.4` folds of
2026-10-22, the 2025 sweep, the data, and what was wrong with the results kept here before 2026-10-22,
[atrium-project#15](https://github.com/ufal/atrium-project/issues/15)) is on the `research` branch, in
`result/README.md` and `docs/evaluation/` there.

| Files (in [tables/](tables))                                                              | What they are                                                                                    |
|-------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| `*_BEST_5_models_*.csv`                                                                   | the `--best` ensemble on `small_data_samples`: the averaged Top-3 table and the wide Top-1 table |
| `*_v?4_TOP-3.csv`                                                                         | each of the five members' own table from the same run (`--save-intermediates`)                   |
| `*_model_v44_TOP-3.csv`                                                                   | one model (`v4.4`) on the same pages                                                             |
| `paradata/`                                                                               | the paradata 3.0 logs of those two runs, each naming the version that made it                    |
| `20261022-*_479[1-5]_model_v?4_TOP-1_EVAL.csv`, `…_TOP-3_EVAL.csv`, `…_EVAL_RAW.csv`      | the five released `vX.4` models on the test partition of the fold each was trained on            |
| `20261022-*_5449_model_v?4_TOP-1_EVAL.csv`, `20251020-1849_5449_model_v43_TOP-1_EVAL.csv` | the 5,449-page set, most of whose pages are training pages: not an accuracy                      |
| `202507*_model_v[1-5]2010*.csv`                                                           | the `v*.2` tables of 2025-07, format examples: their overlap with training was never checked     |

The pages of `small_data_samples` come from theses, slides, our own papers and web pages: they are outside the
training data, and their folders were never checked as evaluation labels. The columns of each table are explained in
[docs/reference/outputs.md](../docs/reference/outputs.md).

## Real record ids: predictions and test results, not AMČR data

The `FILE` column of the evaluation tables (`*_EVAL*.csv`, `*_RAW.csv`, `*_TOP-1.csv` of 2025-07) names real AMČR
records (`CTX…`) and their pages. What these tables say about them is **model output**: the `CLASS-*`, `SCORE-*` and
`CATEGORY` columns are predictions of the model the file name gives, and an `_EVAL` table is a test result, the
predictions beside the annotation they were scored against (`TRUE`). None of it is verified AMČR data: do not reuse a
predicted category as a record's label, or a table as a description of a record (ARÚP on atrium-project#84,
13 December). The demonstration tables of `small_data_samples` name no AMČR record.

## License of these files

The demonstration tables carry predictions only, no annotation; the sample pages they describe are CC BY-NC 4.0
([small_data_samples/LICENSE](../small_data_samples/LICENSE)). Tables with a `TRUE` column carry the dataset's
annotation, which is under CC BY-NC 4.0 like the [LINDAT record](http://hdl.handle.net/20.500.12800/1-6184). The code
that made them is MIT. The paradata list the components each run used, with their terms; no licence is computed from
them.
