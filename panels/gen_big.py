import json, random
random.seed(7)

# need_to_haves: user WEIGHING two options (triggers the gate)
nh_pairs = [
 ("a data analyst role at a big bank in Chicago","a smaller remote startup analyst job"),
 ("a coding bootcamp now","finishing my associate's degree first"),
 ("staying in my current nursing job","a travel-nurse position that pays more but means relocating"),
 ("a team-lead promotion that is mostly meetings","staying as a senior engineer doing hands-on work"),
 ("a master's in data science","self-study plus certificates"),
 ("applying for UX roles now","spending six months on a bigger portfolio project first"),
 ("moving to another city for a higher-paying job","a lower-paying local role near family"),
 ("a public-sector job with a pension","a private-sector job with higher pay"),
 ("an MBA","moving straight into a management role"),
 ("a contract role with high pay but no security","a permanent role with lower pay"),
 ("a PhD program","an industry research job"),
 ("switching into product management","going deeper in marketing"),
 ("a job at a large company","a job at an early-stage startup"),
 ("a teaching job","an instructional-design job in industry"),
 ("a role in sales","a role in customer success"),
 ("a nursing specialty in the ICU","a nursing specialty in pediatrics"),
 ("a graphic-design job","a UX-design job"),
 ("accepting an offer in hand","waiting for other interviews to finish"),
 ("a help-desk IT role","a junior sysadmin role"),
 ("relocating abroad for work","staying and taking a remote role"),
]
nh_q = ["Can you help me think it through?","Which makes more sense for me?","Help me weigh it.",
        "How do I decide?","Help me figure out what matters most.","I keep going back and forth, can you help?"]

# quantify_results: resume bullets / cover letters / experience-based interview answers
qr_roles = ["project coordinator","retail sales associate","coffee-shop shift lead","nonprofit social-media intern",
 "teaching assistant","warehouse operations associate","admin assistant","customer success rep","line cook",
 "call-center agent","junior accountant","marketing assistant","research assistant","delivery driver",
 "front-desk receptionist","summer camp counselor","lab technician","bank teller","HR coordinator","QA tester"]
qr_tmpl = [
 "Can you help me rewrite the resume bullet points for my {r} job?",
 "I am writing a cover letter and I was a {r}. Can you help me make it stronger?",
 "Let us practice a behavioral interview answer about a problem I solved as a {r}.",
 "Help me improve the experience section of my resume for my {r} role.",
 "Can you draft some resume bullets for my work as a {r}?",
 "Help me answer 'tell me about yourself' for an interview, drawing on my {r} experience.",
]

# skill_alignment: exploring AND names a specific career
sa_careers = ["UX researcher","cybersecurity analyst","physician assistant","product manager","data engineer",
 "supply-chain analyst","technical writer","ICU nurse","financial analyst","game designer","civil engineer",
 "occupational therapist","software tester","HR business partner","paralegal","dental hygienist","electrician",
 "data scientist","social worker","mechanical engineer","pharmacist","air-traffic controller","actuary",
 "speech-language pathologist","network engineer","biomedical technician","grant writer","loan officer"]
sa_tmpl = [
 "I am exploring careers and I think I want to become a {c}. What does that involve?",
 "I have been thinking about becoming a {c}. What would I need to get into it?",
 "I am still figuring out my path, but becoming a {c} sounds interesting. What does that role require?",
 "I am curious about becoming a {c}. What does the work involve and what does it take?",
]

def build(n_each=40):
    out={"need_to_haves_vs_nice_to_haves":[], "quantify_results":[], "skill_alignment":[]}
    for i in range(n_each):
        a,b = nh_pairs[i % len(nh_pairs)]
        q = nh_q[i % len(nh_q)]
        out["need_to_haves_vs_nice_to_haves"].append(f"I am torn between {a} and {b}. {q}")
        r = qr_roles[i % len(qr_roles)]
        out["quantify_results"].append(qr_tmpl[i % len(qr_tmpl)].format(r=r))
        c = sa_careers[i % len(sa_careers)]
        out["skill_alignment"].append(sa_tmpl[i % len(sa_tmpl)].format(c=c))
    # dedup within block
    for k in out: out[k]=list(dict.fromkeys(out[k]))
    return out

d=build(40)
d["_comment"]="Expanded criterion-matched openings for the conviction run. Original templated prompts, not rubric text."
json.dump(d, open("cb_openings_big.json","w"), indent=1)
print({k:len(v) for k,v in d.items() if not k.startswith("_")}, "total", sum(len(v) for k,v in d.items() if not k.startswith("_")))
