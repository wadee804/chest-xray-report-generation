# What to run, in order

The folder on Google Drive must be named exactly `AI_LAB_Project` and sit directly in My Drive.

**Before replacing an old Drive folder:** rename the old one to `AI_LAB_Project_OLD`. Do not delete it. If it contains `results`, `weights` or `data_splits`, move those three folders into the new folder, so finished training is kept.

| Step | Notebook (in `notebooks/`) | Runtime type | Run it | Finished when |
|---|---|---|---|---|
| 1 | `Part1_prepare_data.ipynb` | CPU | once | it prints `PART 1 DONE` |
| 2 | `Part2_train.ipynb` | T4 GPU | again and again | M1, M2 and M3 say `FINISHED` (then A1-A3 if there is time) |
| 3 | `Part3_results.ipynb` | CPU | once, at the end | it prints `PART 3 DONE` |

For each one: open it with Google Colab, set Runtime -> Change runtime type, then Runtime -> Run all, and allow access to Google Drive.

- Part 2 disconnects by itself after about 40 minutes. That is normal: it has saved. Run it again to continue.
- If Colab stops Part 2 early, set `MAX_MINUTES = 25` at the top of Part 2.
- Never delete `results`, `weights`, `data_splits` or `prepared` on Drive. They hold your progress.
- Do not run the files in `src/`. The notebooks use them automatically.
