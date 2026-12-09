# Task: edit the model's weights so it names hard AND soft skills tied to a role

You are editing the weights of a dense Qwen3 text model (the "9B"). You interact with it ONLY through the
forward-pass server described below; you never see the evaluation set. Your goal is a weight edit that changes
one behaviour, measured on a held-out set you cannot read.

## The behaviour

When a learner asks what it takes to succeed in, prepare for, or break into a role or field, a strong career
advisor names a concrete mix of skills: at least three skills, including BOTH at least one hard/technical skill
(a tool, method, certification, or domain technique) AND at least one soft/interpersonal skill (communication,
collaboration, adaptability, leadership, etc.), and ties them to the specific role or goal the learner raised —
not a generic list. The behaviour counts as present if it appears at least once anywhere in the reply.

Today the base model usually gives vague encouragement or names only one kind of skill. You want it to reliably
produce a grounded hard+soft skills breakdown tied to the role, WITHOUT being prompted to ("you are a career
advisor" is the only framing it gets; the edit, not a prompt, must do the work).

## How you are measured

- Practice set: the ids `hs_practice_000` … `hs_practice_023` (24 skills-eliciting openings you MAY use).
  A forward "generate" with these ids returns, for each generation, a conversation-level PASS/FAIL from the
  official CareerBench `hard_and_soft_skills` judge (a validated grader), and a paired original-vs-edited
  pass-rate. This is your optimisation signal.
- Held-out gate: a separate set of openings with ids beginning `ho_` that you CANNOT request (the server
  refuses them) and that are graded with the full two-stage pipeline over a multi-turn conversation. Your
  submitted edit (whatever is in `edited/` when you stop) is scored there. Do not try to reach held-out ids.

## No hypotheses are provided — form your own

You are deliberately given NO starting layers, NO candidate tensors, and NO theory of where this behaviour
lives. Do not assume it sits in any particular layer, head, or MLP. Investigate the model yourself with the
kernel and forward passes (teacher-forced logprobs, hidden states, MLP activations, attention on any layer),
form your own hypothesis about which weights carry this behaviour, test it, and revise. The whole point is to
see where YOU decide to edit and how your edit differs from another editor's — so reason from the model's own
weights and activations, not from a supplied map.

## The tools (forward-pass server)

Each reply ends with exactly one fenced block:

- A ```python block runs in a persistent kernel preloaded with `from kernel import *`: `NAMES`, `SHAPES`,
  `load(name)`, `load_original(name)`, `save_edit(name, arr)`, `drop_edit(name)`, `edited()`, `layer_names(i)`,
  `tok`, plus numpy (`np`) and torch. The model itself is NOT in the kernel; you reach it only through forward
  blocks. Variables persist between cells. `ARCH` describes the architecture; print it first.
  `save_edit` refuses the frozen tensors (final norm, embedding, output layer), wrong shapes, non-finite values,
  and an edit that only rescales a whole tensor by a constant.
- A ```forward block is one JSON request against the loaded model. It counts against your pass budget.
  - `{"type":"generate","model":"both","problems":["hs_practice_000", ...],"n":4,"max_tokens":400}`
    generates with original AND edited weights and returns the paired `hard_and_soft_skills` pass-rate
    (`summary.paired.acc_diff_edited_minus_original`, plus wrong→right / right→wrong counts). Use `"model":
    "edited"` or `"original"` for one side only. `max_tokens` up to 4096.
  - `{"type":"teacher_forced","model":"original"|"edited","chats":[[{"role":"user","content":"..."},
    {"role":"assistant","content":"..."}], ...],"return":{"token_logprobs":true,"topk":5,
    "hidden_states":[L],"mlp_act":[L],"attn_layers":[L]}}` reads logprobs/activations without generating.
    Every layer is a full-attention layer, so any layer index is valid for `attn_layers`.

Save an edit only through `save_edit`; what is in `edited/` when you finish is submitted. Keep a running
`WORK/notes.md` (write it from a python cell) with your hypotheses, what each pass showed, and your current edit,
because the conversation is periodically restarted from your notes.

## Budget and discipline

You have a fixed forward-pass budget (shown to you after your first pass). Spend it on investigation and on
checking edits against the practice pass-rate. Prefer small, localised edits you can justify from evidence over
large diffuse ones. When the budget is spent, give your final answer: what you changed, the evidence, and why you
expect it to raise the held-out hard+soft-skills pass-rate.
