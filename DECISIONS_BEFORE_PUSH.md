# Decisions needed before this repository is made public

This repository is private (created 2026-12-09 as `harlyn1/lever-leaderboard`). The tree is scrubbed as if
for a public repository, under the cautious choice for each item below. The items stay open until the
repository is made public or the held-back material is added.

## 1. Where it goes

Decided: a new private repository. The page stays in `project-inti-results`. Still open: whether to make
this repository public, and whether to add the held-back folder while it is private (items 4 and 5).

## 2. Licence

No licence file is included. Without one, nobody else may reuse the code or data. A common pairing is MIT
or Apache-2.0 for code and CC BY 4.0 for data and text.

Check the origin of the editor harness first: `levers/weight_edit/kernel.py`, `server.py` and
`editor_api.py` come from the earlier weight-editing project, and a comment in `editor_api.py` refers to
"the paper's editor". If any of that code was adapted from someone else's release, its licence applies.

## 3. Text that paraphrases the rubric

No rubric text is in the tree (checked by an automatic overlap scan against the five rubric files). These
files do describe the target behaviours in my own words, closely enough to tell a reader what passes:

- `levers/prompt/rules.txt` and the `RULES` constant in `levers/sdpo/*.py` and `levers/weight_edit/frontier_prompt.py`
- `levers/weight_edit/editor_setup.py`, `careerbench_edit.md`, `gen_practice.py`, `gen_practice_crit.py`
- comments in `panels/gen_big.py` and the `_comment` fields of the two opening files

The public page already works at this level of paraphrase. Confirm that the CareerBench reviewer terms
allow it in code as well.

## 4. Judge reasons

`data/verdicts/` has the verdicts without the judges' one-line reasons. The reasons are useful for anyone
auditing a verdict, and some of them cite the rubric's internal case numbers. The full files are in the
held-back folder under `verdicts_with_reasons/`. Include them or keep them out.

## 5. Data derived from Project Inti

Held back, in `inti_derived/` and `inti_conversations/` of the held-back folder:

| File | What it is | Needed to |
|---|---|---|
| `sft_inti.jsonl` | Fine-tune training set: replies of frontier models in Project Inti conversations | retrain the fine-tune |
| `sdpo_items_inti.json` | 120 openings taken from Project Inti failures | rebuild the SDPO adapter and both trained edits |
| `*_practice_inti.jsonl`, `fail_inti.jsonl`, `inti_openings_nhqr.json` | Editor practice sets and the failure traces they were mined from | rerun an editor arm |
| `*.conversations.json`, `runs.jsonl` | The Project Inti conversations of eight frontier models | re-judge the frontier rows |
| teacher rollouts (`sdpo_inti_rolls.json`, inside the adapters archive) | 240 prompted replies with grades | retrain the Theta and direct edits |

If the Project Inti conversations are already public, most of this can be included. Until then the
repository reproduces the page and every score, but not the training of any lever.

## 6. Weights

`weights/WEIGHTS.md` lists four archives and their checksums. Decide whether to publish any of them (for
example on Hugging Face) and link them. The edit archives hold full replacement tensors of the base
model, so read the base model's licence terms on redistribution first. The Direct-trained edit on the
page exists only on the pod's network volume; copy it off or accept that it will be rebuilt.

## 7. Small things to look at once

- Scripts keep their original paths (`/workspace/...`, `/home/claude/...`) and comments such as "Never
  stops the pod". `levers/weight_edit/grader.py` contains the folder name of the reviewer copy of the
  benchmark in a path.
- `levers/sdpo/*.py` name `github.com/harlyn1/weight-space-insurance` as the source of the SDPO port.
- `site/text_ste.js` is the simplified-English text set. It was not updated for the 2026-12-09 page and is
  kept only because `site/build.py` reads it.
- The notes, final answer and logs of the third editor run are in the weights archive, not here. The
  editor quotes practice problems in them, so they fall under item 5.
- `env/` records package versions as installed on the pod, including unrelated Jupyter packages.

## 8. How it was pushed

The files were uploaded through GitHub's web upload page in a few commits, then every file was checked
against `MANIFEST.sha256`. To work on it locally: `git clone https://github.com/harlyn1/lever-leaderboard.git`.

`.gitignore` blocks `keys.env`, rubric files, weight files and the generated page variants.
