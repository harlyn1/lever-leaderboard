// Candidate for publication: no writing-style label, plus the stack chart (own tab and Overview card).
(function(){
  T.style=''; T.stackTab=true;
  T.ov.ref=v=>`8 frontier models, Inti conversations: ${v}`;
  T.stack={
    h:'What each score is made of',
    intro:'<p>Each bar stacks three pass rates, so the full length is the index. Rows are sorted by index. Hover over a row for a short definition and the counts.</p><p>Rows marked <b>HOSTED</b> are frontier Claude models on the same 30 openings, with and without the RULES prompt. With the prompt they score 280–300. One 8B arm, the Theta-trained edit + prompt, reaches 290. The block at the bottom shows eight frontier models in their multi-turn Project Inti conversations, which is a harder setting; the dotted line is their pooled score.</p>',
    read:'<b>Read the chart:</b> Each bar stacks three pass rates. Rows marked <b>HOSTED</b> are frontier Claude models on the same openings as the arms. The bottom block uses multi-turn Project Inti conversations, so treat it as a reference. Hover over a row for a definition and the counts.',
    axis:v=>v==='big'?'Sum of three pass rates, 0 to 300 (power check, n = 108 per arm)':'Sum of three pass rates, 0 to 300 (matched panel, n = 30 per arm)',
    frontHead:'Frontier models in Project Inti conversations (multi-turn, no levers)',
    fmBase:'A hosted frontier model with no levers, on the same 30 openings as the arms. Its replies run to completion, while the 8B arms stop at 320 tokens.',
    fmPrompt:'A hosted frontier model with the 127-word RULES system prompt, on the same 30 openings as the arms. Its replies run to completion, while the 8B arms stop at 320 tokens.',
    frontDesc:'A hosted frontier model with no levers. The strict judge scores a sample of 25 of its multi-turn Project Inti conversations.',
    pubLab:'Published Inti',
    desc:{
      base:'Qwen3-8B with no changes. The reference for every gain.',
      prompt:'The base model plus a 127-word system prompt of advising rules. No weights change.',
      sdpo:'An adapter that distills the prompted behavior into the weights. Runs with no system prompt.',
      sft:'A LoRA adapter trained on Project Inti traces. Runs with no system prompt.',
      sdpo_prompt:'The SDPO adapter, with the RULES prompt still in place at inference.',
      sft_prompt:'The LoRA fine-tune, with the RULES prompt added at inference.',
      sft_sdpo:'The LoRA fine-tune and the SDPO adapter, merged into one model.',
      sft_sdpo_prompt:'Both adapters merged into one model, plus the RULES prompt at inference.',
      edit_compose:'All three weight edits in one model. Six tensors change. No adapter and no prompt.',
      compose_prompt:'The composed edit, plus the RULES prompt at inference.',
      compose_sdpo:'The composed edit, with the SDPO adapter merged on top.',
      compose_sdpo_prompt:'The composed edit, the SDPO adapter, and the RULES prompt.',
      compose_sft:'The composed edit, with the LoRA fine-tune merged on top.',
      compose_sft_sdpo:'The composed edit, with both adapters merged on top.',
      compose_sft_prompt:'The composed edit, the LoRA fine-tune, and the RULES prompt.',
      compose_all:'Every lever at once: the composed edit, both adapters, and the RULES prompt.',
      edit_nh_all:'One weight edit that targets need-to-haves, scored on all three criteria. First editor run.',
      edit_qr_all:'One weight edit that targets quantify, scored on all three criteria.',
      edit_sa_all:'One weight edit that targets skill-align, scored on all three criteria.',
      edit_inti_nh_all:'A second editor run for the need-to-haves edit, on the same inputs as the first run.',
      edit:'Three models, each with one weight edit and each scored only on its own criterion. You cannot deploy them as one model.',
      edit_sft:'The same three routed models, each with the LoRA fine-tune merged on top.',
      theta_edit:'Four attention tensors trained through the Theta weight autoencoder on 21 prompted need-to-haves replies. No adapter and no prompt. One training run.',
      theta_edit_prompt:'The Theta-trained edit, plus the RULES prompt at inference.',
      direct_edit:'The same four tensors and the same 21 replies, trained directly with Adam. The baseline for the Theta-trained edit. One training run.'
    }
  };
})();
