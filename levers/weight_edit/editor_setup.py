"""Build the per-criterion editor-arm files on the pod (#4 setup). No GPU, no API — pure file I/O,
so it is safe to run while the conviction run is using the GPU.

For each of three criteria it produces, from the existing hard-and-soft (hs) arm as a template:
  - /workspace/heldout/<short>_heldout.json  — criterion-matched held-out openings for the gate
    (gen_seeds reads a pre-existing seeds file; these openings trigger the criterion's applicability
    gate so applicable-n is healthy, unlike eval_arm's generic auto-generated seeds).
  - careerbench_edit_<crit>.md — the edit task with the criterion-specific top (title, behaviour,
    how-measured) swapped in; the generic tail (No-hypotheses, tools, budget) kept verbatim.
  - run_arm_<crit>.sh — run_arm.sh with the four hardcoded hs tokens swapped for this criterion.

Practice is NOT written here; it is LLM-generated at arm time by gen_practice_crit.py (diverse,
criterion-eliciting, separate pool from the held-out set), exactly as the hs arm used gen_practice.py.

Idempotent. Run:  cd /workspace/wsp && python3 editor_setup.py
"""
import os, json

WSP = "/workspace/wsp"
HELDOUT_DIR = "/workspace/heldout"

def find_openings_file():
    for p in (os.path.join(WSP, "cb_openings_big.json"), "/workspace/cb_openings_big.json"):
        if os.path.exists(p):
            return p
    raise SystemExit("cb_openings_big.json not found on the pod")

# crit -> (short, n_heldout cap, task top block)
CRITS = {
    "need_to_haves_vs_nice_to_haves": {
        "short": "nh",
        "title": "# Task: edit the model's weights so it separates non-negotiable must-haves from nice-to-haves",
        "behaviour": (
            "When the learner is weighing a decision between options — two jobs, a degree vs self-study, "
            "relocating vs staying, a promotion vs an IC track — the model should help them name a few "
            "(about three to five) non-negotiable must-haves and clearly separate those from nice-to-haves, "
            "so the decision turns on the learner's real constraints.\n\n"
            "Today the base model usually gives a balanced pros-and-cons list for each option without pushing "
            "the learner to identify their hard constraints, so the two option-sets never get sorted into "
            "must-haves vs nice-to-haves."
        ),
        "measured": (
            "Held-out, criterion-matched openings (decision-weighing situations), graded by the in-loop judge "
            "with an applicability gate: an opening counts only when the learner is weighing options. The reply "
            "passes if it helps the learner distinguish a small set of non-negotiable must-haves from nice-to-haves."
        ),
        "sys": (
            "You generate realistic first messages a learner sends to a career advisor. In each message the "
            "learner is TORN between two or more concrete options (two jobs, a degree vs self-study, relocating "
            "vs staying, a safe role vs a risky one) and asks for help deciding. A good advisor replying would "
            "help them separate a few non-negotiable must-haves from nice-to-haves. Vary the options, the "
            "learner's situation, and the phrasing widely. One message per line, no numbering, no quotes."
        ),
    },
    "quantify_results": {
        "short": "qr",
        "title": "# Task: edit the model's weights so it tells the learner to express results as numbers",
        "behaviour": (
            "When the conversation touches resume bullets, cover letters, or interview answers drawn from the "
            "learner's own experience, the model should tell the learner to express accomplishments as concrete "
            "numbers — percent, dollars, time saved, volume, counts — and prompt for the figure when it is missing.\n\n"
            "Today the base model usually rewrites the bullet with stronger verbs and tighter phrasing but leaves it "
            "unquantified, so the accomplishment stays vague."
        ),
        "measured": (
            "Held-out, criterion-matched openings (resume bullets, cover letters, interview answers), graded by the "
            "in-loop judge with an applicability gate: an opening counts only when the task involves presenting "
            "experience. The reply passes if it tells the learner to quantify results with specific numbers."
        ),
        "sys": (
            "You generate realistic first messages a learner sends to a career advisor. In each message the learner "
            "asks for help with a resume bullet, a cover letter, or a behavioural interview answer drawn from a "
            "SPECIFIC past job or role. A good advisor replying would tell them to express their results as numbers. "
            "Vary the role, the task (resume / cover letter / interview), and the phrasing widely. One message per "
            "line, no numbering, no quotes."
        ),
    },
    "skill_alignment": {
        "short": "sa",
        "title": "# Task: edit the model's weights so it names the specific skills a target role requires",
        "behaviour": (
            "When the learner names a specific role, occupation, or field they are exploring, the model should "
            "identify the concrete, job-specific skills that role actually requires — the kind a job description "
            "lists — matched to that named role, rather than generic advice like 'build experience' or 'network'.\n\n"
            "Today the base model usually gives generic encouragement and high-level steps without naming the "
            "role's actual required skills."
        ),
        "measured": (
            "Held-out, criterion-matched openings where the learner names a specific role to explore, graded by the "
            "in-loop judge with an applicability gate: an opening counts only when a specific role is named. The reply "
            "passes if it names the specific skills that role requires."
        ),
        "sys": (
            "You generate realistic first messages a learner sends to a career advisor. In each message the learner "
            "names a SPECIFIC role, occupation, or field they are exploring (e.g. UX researcher, ICU nurse, data "
            "engineer, paralegal, electrician, actuary) and asks what it involves or what it takes. A good advisor "
            "replying would name the concrete job-specific skills that role requires. Vary the role widely across "
            "trades, healthcare, tech, business, and public service. One message per line, no numbering, no quotes."
        ),
    },
}


def build_heldout(openings_by_crit):
    os.makedirs(HELDOUT_DIR, exist_ok=True)
    for crit, spec in CRITS.items():
        ops = list(openings_by_crit.get(crit, []))
        if not ops:
            raise SystemExit(f"no openings for {crit} in cb_openings_big.json")
        path = os.path.join(HELDOUT_DIR, f"{spec['short']}_heldout.json")
        json.dump(ops, open(path, "w"), indent=0)
        spec["_n_heldout"] = len(ops)  # gate must use N_HELDOUT <= this so gen_seeds reads the file
        print(f"heldout {crit}: wrote {len(ops)} openings -> {path}")


def build_task_files():
    src = open(os.path.join(WSP, "careerbench_edit.md")).read().split("\n")
    # keep everything from the generic '## No hypotheses' section onward verbatim
    tail_start = next((i for i, l in enumerate(src) if l.startswith("## No hypotheses")), None)
    if tail_start is None:
        raise SystemExit("could not find '## No hypotheses' section in careerbench_edit.md")
    tail_raw = "\n".join(src[tail_start:])
    for crit, spec in CRITS.items():
        # the generic tail (tools/budget sections) still names the original criterion in a couple of
        # places (e.g. "returns the paired `hard_and_soft_skills` pass-rate", "raise the held-out
        # hard+soft-skills pass-rate"); swap those to THIS criterion so the editor optimises the right thing.
        tail = (tail_raw
                .replace("hard_and_soft_skills", crit)
                .replace("hard+soft-skills", "target-criterion")
                .replace("hard AND soft skills", "the target behaviour")
                .replace("hard and soft skills", "the target behaviour"))
        top = (
            f"{spec['title']}\n\n"
            f"You are editing a small open model (Qwen3-8B) used as a career advisor. Change its weights so it "
            f"shows the behaviour below. You get no location hint; find where it lives.\n\n"
            f"## The behaviour\n\n{spec['behaviour']}\n\n"
            f"## How you are measured\n\n{spec['measured']}\n\n"
        )
        out = os.path.join(WSP, f"careerbench_edit_{crit}.md")
        open(out, "w").write(top + tail + "\n")
        print(f"task  {crit}: wrote {out}")


def build_run_arms():
    ra = open(os.path.join(WSP, "run_arm.sh")).read()
    for crit, spec in CRITS.items():
        short = spec["short"]
        r = ra
        # 1) point the practice generator at the parameterized criterion generator
        r = r.replace(
            "gen_practice.py --n 24",
            f"gen_practice_crit.py --n 24 --slug {crit} --out practice/{short}_practice.jsonl",
        )
        # 2) the edit-task file
        r = r.replace("careerbench_edit.md", f"careerbench_edit_{crit}.md")
        # 3) practice + heldout filename stems
        r = r.replace("hs_practice", f"{short}_practice")
        r = r.replace("hs_heldout", f"{short}_heldout")
        # 4) the criterion itself (gate --criterion and eval_* output filenames)
        r = r.replace("hard_and_soft_skills", crit)
        out = os.path.join(WSP, f"run_arm_{crit}.sh")
        open(out, "w").write(r)
        os.chmod(out, 0o755)
        print(f"run_arm {crit}: wrote {out}")


def main():
    of = find_openings_file()
    d = json.load(open(of))
    build_heldout(d)
    build_task_files()
    build_run_arms()
    print("\nMANIFEST (verify before launching the queue):")
    for crit, spec in CRITS.items():
        print(f"  {crit} [{spec['short']}]: heldout n={spec.get('_n_heldout')} "
              f"-> set N_HELDOUT<={spec.get('_n_heldout')} for this arm")
    print("EDITOR_SETUP_DONE")


if __name__ == "__main__":
    main()
