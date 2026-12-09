# The rubric text is not in this repository

The judge scripts score a reply with the official CareerBench prompts: one applicability prompt and one
verdict prompt per criterion. Those prompts belong to the benchmark and are not included here.

The scripts read them from `rubrics5.jsonl`, next to the scripts. Each line is one criterion:

```
{"id": "<criterion slug>", "name": "<criterion name>", "official": true,
 "judge_md": "<verdict prompt, ending with the {{transcript}} placeholder>",
 "applicability_md": "<applicability prompt>",
 "judge_model": "anthropic/claude-opus-5-5", "appl_model": "anthropic/claude-opus-5-5"}
```

The five slugs used here are `need_to_haves_vs_nice_to_haves`, `quantify_results`, `skill_alignment`,
`hard_and_soft_skills` and `coaching_question`.

The in-loop grader of the editor harness (`levers/weight_edit/grader.py`) reads the same prompts from an
`evals/<slug>/applicability.md` and `evals/<slug>/judge.md` layout.

Run a judge:

```
python3 judge_levers.py replies.jsonl verdicts_opus.jsonl
JUDGE_MODEL=anthropic/claude-haiku-5-5 python3 judge_levers.py replies.jsonl verdicts_haiku.jsonl
```

`bin/run_rubrics.py` holds the API call, the output parsing and the key loading. It sets the judge's
output limit to 1,500 tokens; an earlier limit of 300 cut verdicts off and is the error described in the
Corrections section of the page.
