# Results

What the files in this folder are: two demonstration runs over [small_data_samples](../small_data_samples), which
show the output format of the command line. They are not evaluation data and measure no accuracy. The evaluation
of the models (the `vX.4` folds of 2026-10-22, the 2025 sweep, the data, and what was wrong with the results kept
here before 2026-10-22, [atrium-project#15](https://github.com/ufal/atrium-project/issues/15)) is on the `research`
branch, in `result/README.md` and `docs/evaluation/` there.

| Files (in [tables/](tables)) | What they are                                                                                    |
|------------------------------|--------------------------------------------------------------------------------------------------|
| `*_BEST_5_models_*.csv`      | the `--best` ensemble on `small_data_samples`: the averaged Top-3 table and the wide Top-1 table |
| `*_v?4_TOP-3.csv`            | each of the five members' own table from the same run (`--save-intermediates`)                   |
| `*_model_v44_TOP-3.csv`      | one model (`v4.4`) on the same pages                                                             |
| `paradata/`                  | the paradata 3.0 logs of those two runs, made with v2.0.0-beta                                   |

The pages of `small_data_samples` come from theses, slides, our own papers and web pages: they are outside the
training data, and their folders were never checked as evaluation labels. The columns of each table are explained in
[docs/reference/outputs.md](../docs/reference/outputs.md).

## License of these files

The tables carry predictions only, no annotation; the sample pages they describe are CC BY-NC 4.0
([small_data_samples/LICENSE](../small_data_samples/LICENSE)), and the code that made them is MIT. The paradata list
the components each run used, with their terms; no licence is computed from them.
