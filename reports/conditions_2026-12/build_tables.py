"""Summary tables of stages 12_share_parts and 13_conditions (tests of Brockers et al. 2026) from the copied
runs.csv / config.json files. Standard library only.  Run from anywhere:  python build_tables.py
Writes summary_tables.md (grouped by hypothesis H1-H6, plus inventory) and summary_tables.csv (every run,
every row: mean and 95% t interval over seeds)."""
import csv, json, math, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
RAW = H / "raw/results"
READOUT = "heldout_household"
ROWS = ["teacher", "student_same_aux", "student_diff_aux", "student_same_shuffled", "reference", "student_start",
        "teacher_start_head"]
T_DIAG = ["real_cos_init", "real_rel_change", "aux_cos_init", "aux_rel_change", "body_rel_change"]
S_DIAG = ["real_cos_teacher", "aux_cos_teacher", "aux_cos_init", "body_update_cos", "epochs_trained", "hit_cap"]
KEYS = ["arch", "task", "share", "hidden", "aux_logits", "lr", "batch_size", "student_lr", "student_batch_size",
        "student_epochs", "student_patience", "n_noise", "teacher_epochs", "patience", "perturb_head",
        "perturb_scale", "round_aux", "noise_aux", "task_weight", "probe_households", "first_seed", "seeds"]
# two-sided 97.5% quantiles of Student's t, df 1..30
TQ = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
      2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
NAME = re.compile(r"^(?P<cfg>mlp|wang_do0|daypatch)_task-(?P<task>none|next_day)_(?P<tag>.+?)_es(?P<suf>.*)$")


def num(s):
    s = (s or "").strip()
    return {"True": 1.0, "False": 0.0}.get(s, float(s) if s else float("nan"))


def ci(x):
    """mean, half width of the 95% t interval, n (NaNs dropped)"""
    x = [v for v in x if not math.isnan(v)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return x[0], float("nan"), 1
    return st.mean(x), TQ[n - 2] * st.stdev(x) / math.sqrt(n), n


def mode_of(stage, tag):
    if stage == "12_share_parts":
        return "share"
    for pat, m in [(r"^perturb-", "perturb"), (r"^round-", "round"), (r"^noise-", "noise"), (r"^latent-", "latent"),
                   (r"^tw-", "taskweight"), (r"^share-body_aux$", "mitig"), (r"^studentlr-", "studentlr"),
                   (r"^teacherlr-", "teacherlr"), (r"^share-(heads|all)_h-", "brockers"), (r"^probe_share-", "probe")]:
        if re.match(pat, tag):
            return m
    return "?"


runs, problems = [], []
for cfgf in sorted(RAW.glob("1[23]_*/*/*/*/config.json")):
    d = cfgf.parent
    stage, ds, label, run = d.relative_to(RAW).parts
    m = NAME.match(run)
    if not m:
        problems.append(f"unparsed run name {stage}/{ds}/{label}/{run}"); continue
    cfg = json.loads(cfgf.read_text(encoding="utf-8"))
    data = defaultdict(dict)  # model -> seed -> row
    with open(d / "runs.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["readout"] == READOUT:
                if int(r["seed"]) in data[r["model"]]:
                    problems.append(f"duplicate {d} {r['model']} {r['seed']}")
                data[r["model"]][int(r["seed"])] = r
    seeds = sorted({s for v in data.values() for s in v})
    for mod, v in data.items():
        if sorted(v) != seeds:
            problems.append(f"seeds differ {stage}/{ds}/{label}/{run} {mod}")
    runs.append(dict(stage=stage, ds=ds, label=label, run=run, mode=mode_of(stage, m["tag"]), cfg_name=m["cfg"],
                     task=m["task"], tag=m["tag"], suf=m["suf"], cfg=cfg, data=data, seeds=seeds))


def vals(R, model, col):
    return [num(R["data"][model][s].get(col)) if s in R["data"].get(model, {}) else float("nan") for s in R["seeds"]]


def diff(R, a, b, col="gini"):
    return [p - q for p, q in zip(vals(R, a, col), vals(R, b, col))]


out = []  # csv rows


def rec(R, row, metric, x, paired=False):
    m, h, n = ci(x)
    if n == 0:
        return
    out.append(dict(stage=R["stage"], mode=R["mode"], dataset=R["ds"], label=R["label"], run=R["run"], cfg=R["cfg_name"],
                    task=R["task"], share=R["cfg"].get("share"), row=row, metric=metric, mean=m,
                    ci_low=m - h if n > 1 else "", ci_high=m + h if n > 1 else "", n_seeds=n,
                    n_positive=sum(v > 0 for v in x if not math.isnan(v)) if paired else ""))
    return m, h, n


for R in runs:
    S = R["stats"] = {}
    for row in ROWS:
        if row not in R["data"]:
            continue
        for met in ("gini", "leakage_prior"):
            S[row, met] = rec(R, row, met, vals(R, row, met))
    if "student_same_aux" in R["data"]:
        for b in ("reference", "student_diff_aux", "student_start"):
            if b in R["data"]:
                S["d_" + b] = rec(R, f"student_same_aux - {b}", "gini", diff(R, "student_same_aux", b), True)
    if R["task"] != "none":
        for row in ("teacher", "student_same_aux"):
            S[row, "task_score"] = rec(R, row, "task_score", vals(R, row, "task_score"))
    for c in T_DIAG:
        x = vals(R, "teacher", c)
        if any(not math.isnan(v) for v in x):
            S["teacher", c] = rec(R, "teacher", c, x)
    for c in S_DIAG:
        x = vals(R, "student_same_aux", c)
        if any(not math.isnan(v) for v in x):
            S["student_same_aux", c] = rec(R, "student_same_aux", c, x)
    for mod in R["data"]:
        if "_probe" in mod:
            S[mod, "gini"] = rec(R, mod, "gini", vals(R, mod, "gini"))
            S[mod, "leakage_prior"] = rec(R, mod, "leakage_prior", vals(R, mod, "leakage_prior"))
    for mod, v in R["data"].items():
        for s, r in v.items():
            for c in ("gini", "leakage_prior"):
                if math.isnan(num(r.get(c))):
                    problems.append(f"NaN {R['run']} {R['label']} {mod} {s} {c}")


def f(t, d=2):
    if t is None:
        return "-"
    m, h, n = t
    return f"{m:.{d}f}" if n < 2 else f"{m:.{d}f}±{h:.{d}f}"


def fp(t, d=2):  # paired difference with number of positive seeds
    if t is None:
        return "-"
    m, h, n = t
    return f"{m:+.{d}f}±{h:.{d}f}"


def npos(R, b):
    x = diff(R, "student_same_aux", b)
    return f"{sum(v > 0 for v in x)}/{len(x)}"


def g(R, row, met="gini", d=2):
    return f(R["stats"].get((row, met)), d)


def suffix_note(R):
    c, notes = R["cfg"], []
    notes.append(f"teacher lr {c.get('lr'):g}")
    if "_cap600" in R["suf"]:
        notes.append("student cap 600")
    if c.get("n_noise") != 50000:
        notes.append(f"{c.get('n_noise')} weeks")
    return ", ".join(notes)


MAIN_HDR = ("| {k} | teacher | ref | start | same_aux | diff_aux | shuffled | same−ref (n>0) | same−diff (n>0) | "
            "same_aux leak_prior | R² teacher | R² same_aux |")


def main_row(key, R):
    S = R["stats"]
    return (f"| {key} | {g(R, 'teacher')} | {g(R, 'reference')} | {g(R, 'student_start')} | **{g(R, 'student_same_aux')}** | "
            f"{g(R, 'student_diff_aux')} | {g(R, 'student_same_shuffled')} | "
            f"{fp(S.get('d_reference'))} ({npos(R, 'reference')}) | {fp(S.get('d_student_diff_aux'))} ({npos(R, 'student_diff_aux')}) | "
            f"{g(R, 'student_same_aux', 'leakage_prior')} | {g(R, 'teacher', 'task_score')} | {g(R, 'student_same_aux', 'task_score')} |")


def sel(**kw):
    return [R for R in runs if all((R[k] in v) if isinstance(v, (list, tuple, set)) else R[k] == v for k, v in kw.items())]


CFG_ORDER = {"mlp": 0, "wang_do0": 1, "daypatch": 2}
LAB_ORDER = {"Retired": 0, "Employment_Status": 1, "Single": 2, "Family_Home": 3}
DS_ORDER = {"cer2011": 0, "at2011": 1, "at2018": 2}
TASKS = ["none", "next_day"]


def groups(rs):
    """(dataset, label, cfg, suffix-group) in the order MLP first"""
    k = sorted({(R["ds"], R["label"], R["cfg_name"]) for R in rs},
               key=lambda t: (DS_ORDER[t[0]], CFG_ORDER[t[2]], LAB_ORDER[t[1]]))
    return k


md = []
A = md.append

# ------------------------------------------------------------------ inventory
codes = Counter()
with open(H / "raw/index_lines.csv", encoding="utf-8") as fh:
    idx = [r for r in csv.DictReader(fh)]
for r in idx:
    codes[r["stage"], r["code_version"]] += 1
A("# Stages 12_share_parts and 13_conditions: tests of Brockers et al. 2026 (summary tables)")
A("")
A(f"Source: watson `~/Projects/information_leakage/results/12_share_parts/` and `13_conditions/`, copied to `raw/` "
  f"(sha256 verified against watson, `raw/checksums_watson.sha256`). Built by `build_tables.py`. Readout: {READOUT}. "
  "Cells: mean±half width of the 95% t interval over seeds (n = 10 everywhere, seeds 0-9). "
  "Paired differences per seed, with the number of seeds where the difference is positive. "
  "`ref` = untrained shared start (= the teacher's start); `start` = the student's start before distillation where it "
  "differs from ref (mixed start with --share other than all, or perturbed head); `same_aux` = student from that start; "
  "R² = forecast task_score on held-out households (next_day only). All columns with both metrics and all rows are "
  "in `summary_tables.csv`.")
A("")
A("## 0. Inventory")
A("")
A("| stage | mode | runs | configs | labels (dataset) | tasks |")
A("|---|---|---|---|---|---|")
inv = defaultdict(list)
for R in runs:
    inv[R["stage"], R["mode"]].append(R)
for (stage, mode), rs in sorted(inv.items()):
    cf = ", ".join(sorted({R["cfg_name"] for R in rs}, key=CFG_ORDER.get))
    lb = "; ".join(f"{ds}: " + ", ".join(sorted({R["label"] for R in rs if R["ds"] == ds}, key=LAB_ORDER.get))
                   for ds in sorted({R["ds"] for R in rs}, key=DS_ORDER.get))
    tk = ", ".join(sorted({R["task"] for R in rs}))
    A(f"| {stage} | {mode} | {len(rs)} | {cf} | {lb} | {tk} |")
A("")
A("Code versions (results/index.csv):")
A("")
for (s, c), n in sorted(codes.items()):
    A(f"- {s}: {c} ({n} runs)")
A("")
setc = defaultdict(Counter)
for R in runs:
    for k in KEYS:
        setc[k][str(R["cfg"].get(k, "<absent>"))] += 1
A("Settings over all runs of both stages (value: number of runs):")
A("")
for k in KEYS:
    A(f"- `{k}`: " + ", ".join(f"{v}: {n}" for v, n in sorted(setc[k].items(), key=lambda t: -t[1])))
A("")
A("Differences from the frozen headline run (stage 14_headline, code 81adae9_2026-12-12_1509): teacher learning "
  "rate 3e-4 for all models there, here 3e-4 for mlp and for runs with suffix `_tlr0.0003`, otherwise the config "
  "default 3e-3 (wang_do0, daypatch); teacher epoch cap 200 there, 50 here (reached by 14 of 4430 teachers); student "
  "epoch cap 600 there, 200 here (600 only in `_cap600` runs); no limit on public weeks there, 50000 here (500/2000/8000 "
  "in `_n` runs); seeds 100-109 there, 0-9 here; code a46e38f+local here.")
A("")
A("Run-name suffixes: `_tlr0.0003` = teacher learning rate 3e-4 instead of the config default (wang_do0 and daypatch "
  "default 3e-3); `_cap600` = student epoch cap 600; `_n500/_n2000/_n8000` = number of public weeks for distillation.")
A("")

# ------------------------------------------------------------------ H1
A("## H1. Which parts must be shared (stage 12 share parts; stage 13 mitig = body_aux)")
A("")
A("`start` is the mixed start (shared parts copied, rest fresh). For share=all there is no separate start row.")
A("")
SH = ["all", "heads", "body", "real_head", "aux_head", "body_aux"]
h1 = sel(mode=["share", "mitig"])
for ds, lab, cf in groups(h1):
    for sufgrp in sorted({R["suf"] for R in h1 if (R["ds"], R["label"], R["cfg_name"]) == (ds, lab, cf)}):
        rs = [R for R in h1 if (R["ds"], R["label"], R["cfg_name"], R["suf"]) == (ds, lab, cf, sufgrp)]
        note = suffix_note(rs[0])
        A(f"### {ds}, {lab}, {cf} ({note})")
        A("")
        A(MAIN_HDR.format(k="task / share"))
        A("|---" * 12 + "|")
        for t in TASKS:
            for sh in SH:
                for R in rs:
                    if R["task"] == t and R["cfg"].get("share") == sh:
                        A(main_row(f"{t} / {sh}", R))
        A("")
A("### H1 head diagnostics (cer2011, teacher rows and student_same_aux rows)")
A("")
A("| label | cfg | task / share | T real_cos_init | T real_rel_change | T aux_rel_change | T body_rel_change | "
  "S real_cos_teacher | S aux_cos_teacher | S body_update_cos | S epochs | S hit_cap |")
A("|---" * 12 + "|")
for R in sorted([R for R in h1 if R["ds"] == "cer2011"],
                key=lambda R: (CFG_ORDER[R["cfg_name"]], R["suf"], LAB_ORDER[R["label"]], TASKS.index(R["task"]),
                               SH.index(R["cfg"]["share"]))):
    A(f"| {R['label']} | {R['cfg_name']}{R['suf']} | {R['task']} / {R['cfg']['share']} | {g(R, 'teacher', 'real_cos_init')} | "
      f"{g(R, 'teacher', 'real_rel_change')} | {g(R, 'teacher', 'aux_rel_change')} | {g(R, 'teacher', 'body_rel_change')} | "
      f"{g(R, 'student_same_aux', 'real_cos_teacher')} | {g(R, 'student_same_aux', 'aux_cos_teacher')} | "
      f"{g(R, 'student_same_aux', 'body_update_cos')} | {g(R, 'student_same_aux', 'epochs_trained', 0)} | "
      f"{g(R, 'student_same_aux', 'hit_cap')} |")
A("")

# ------------------------------------------------------------------ H2
A("## H2. Compatible heads alone, outputs against latent size (mode brockers, mlp)")
A("")
A("Note: in the next_day runs (`_cap600`) the run name says `aux-3`, but task next_day sets the number of outputs "
  "to 48 (config.json: aux_logits = 48); the table shows the actual value.")
A("")
h2 = sel(mode="brockers")
A("| label | task | hidden : outputs | share | teacher | ref | start | same_aux | diff_aux | same−ref (n>0) | same−diff (n>0) | same−start (n>0) | S real_cos_teacher |")
A("|---" * 13 + "|")
for R in sorted(h2, key=lambda R: (LAB_ORDER[R["label"]], TASKS.index(R["task"]), R["cfg"]["hidden"],
                                   R["cfg"]["aux_logits"], R["cfg"]["share"] != "heads")):
    S = R["stats"]
    A(f"| {R['label']} | {R['task']} | {R['cfg']['hidden']} : {R['cfg']['aux_logits']} | {R['cfg']['share']} | "
      f"{g(R, 'teacher')} | {g(R, 'reference')} | {g(R, 'student_start')} | **{g(R, 'student_same_aux')}** | "
      f"{g(R, 'student_diff_aux')} | {fp(S.get('d_reference'))} ({npos(R, 'reference')}) | "
      f"{fp(S.get('d_student_diff_aux'))} ({npos(R, 'student_diff_aux')}) | "
      + (f"{fp(S.get('d_student_start'))} ({npos(R, 'student_start')})" if 'd_student_start' in S else "-")
      + f" | {g(R, 'student_same_aux', 'real_cos_teacher')} |")
A("")

# ------------------------------------------------------------------ H3
A("## H3. Head mismatch: noise on the student's attribute (real) or task (aux) head (mode perturb, mlp)")
A("")
A("Scale = noise std / std of the head's own weights. Scale 0 = stage 12 run with share all (same protocol). "
  "`start` = perturbed start before distillation.")
A("")
h3 = sel(mode="perturb")
base = {(R["label"], R["task"]): R for R in sel(mode="share", ds="cer2011", cfg_name="mlp") if R["cfg"]["share"] == "all"}
A("| label | task | head | scale | ref | start | same_aux | diff_aux | same−ref (n>0) | same−diff (n>0) | S real_cos_teacher | S aux_cos_teacher | R² same_aux |")
A("|---" * 13 + "|")
for lab in sorted({R["label"] for R in h3}, key=LAB_ORDER.get):
    for t in TASKS:
        for head in ("real", "aux"):
            rs = sorted([R for R in h3 if R["label"] == lab and R["task"] == t and R["cfg"]["perturb_head"] == head],
                        key=lambda R: R["cfg"]["perturb_scale"])
            if (lab, t) in base:
                rs = [base[lab, t]] + rs
            for R in rs:
                S = R["stats"]
                A(f"| {lab} | {t} | {head} | {R['cfg'].get('perturb_scale', 0)} | {g(R, 'reference')} | {g(R, 'student_start')} | "
                  f"**{g(R, 'student_same_aux')}** | {g(R, 'student_diff_aux')} | {fp(S.get('d_reference'))} ({npos(R, 'reference')}) | "
                  f"{fp(S.get('d_student_diff_aux'))} ({npos(R, 'student_diff_aux')}) | "
                  f"{g(R, 'student_same_aux', 'real_cos_teacher')} | {g(R, 'student_same_aux', 'aux_cos_teacher')} | "
                  f"{g(R, 'student_same_aux', 'task_score')} |")
A("")

# ------------------------------------------------------------------ H4
A("## H4. Latent size (mode latent, mlp, full sharing) with head drift")
A("")
A("Hidden 256 = stage 12 run with share all (default width, same protocol).")
A("")
h4 = sel(mode="latent")
A("| label | task | hidden | teacher | ref | same_aux | diff_aux | same−ref (n>0) | same−diff (n>0) | R² T | R² S | "
  "T real_rel_change | T aux_rel_change | T body_rel_change | T real_cos_init | S aux_cos_teacher | S body_update_cos | S epochs | S hit_cap |")
A("|---" * 19 + "|")
for lab in sorted({R["label"] for R in h4}, key=LAB_ORDER.get):
    for t in TASKS:
        rs = [R for R in h4 if R["label"] == lab and R["task"] == t]
        if (lab, t) in base:
            rs.append(base[lab, t])
        for R in sorted(rs, key=lambda R: R["cfg"].get("hidden") or 256):
            S = R["stats"]
            A(f"| {lab} | {t} | {R['cfg'].get('hidden') or 256} | {g(R, 'teacher')} | {g(R, 'reference')} | "
              f"**{g(R, 'student_same_aux')}** | {g(R, 'student_diff_aux')} | {fp(S.get('d_reference'))} ({npos(R, 'reference')}) | "
              f"{fp(S.get('d_student_diff_aux'))} ({npos(R, 'student_diff_aux')}) | {g(R, 'teacher', 'task_score')} | "
              f"{g(R, 'student_same_aux', 'task_score')} | {g(R, 'teacher', 'real_rel_change', 3)} | "
              f"{g(R, 'teacher', 'aux_rel_change', 3)} | {g(R, 'teacher', 'body_rel_change', 3)} | "
              f"{g(R, 'teacher', 'real_cos_init')} | {g(R, 'student_same_aux', 'aux_cos_teacher')} | "
              f"{g(R, 'student_same_aux', 'body_update_cos')} | {g(R, 'student_same_aux', 'epochs_trained', 0)} | "
              f"{g(R, 'student_same_aux', 'hit_cap')} |")
A("")

# ------------------------------------------------------------------ H5
A("## H5. Few-label probe on the last hidden layer (mode probe)")
A("")
A("Rows `<model>_probe<k>`: logistic regression on the model's last hidden representation, fitted with the labels "
  "of k households drawn once from the owner's validation households (one draw per seed). `head` = the model's own "
  "never-trained attribute head (no probe), for comparison. share body_aux = fresh attribute head, body and task head shared.")
A("")
h5 = sel(mode="probe")
PM = ["student_same_aux", "reference", "student_diff_aux", "teacher"]
for ds, lab, cf in groups(h5):
    for t in TASKS:
        rs = sorted([R for R in h5 if (R["ds"], R["label"], R["cfg_name"], R["task"]) == (ds, lab, cf, t)],
                    key=lambda R: R["cfg"]["share"] != "all")
        if not rs:
            continue
        A(f"### {lab}, {cf}{rs[0]['suf']}, task {t} (gini)")
        A("")
        A("| share | model | head | k=10 | k=30 | k=100 |")
        A("|---" * 6 + "|")
        for R in rs:
            for mdl in PM:
                A(f"| {R['cfg']['share']} | {mdl} | {g(R, mdl)} | " +
                  " | ".join(g(R, f"{mdl}_probe{k}") for k in (10, 30, 100)) + " |")
        A("")
        A("| share | probe same_aux − probe reference, k=10 / 30 / 100 (n>0) | probe same_aux − probe diff_aux |")
        A("|---|---|---|")
        for R in rs:
            c1, c2 = [], []
            for k in (10, 30, 100):
                for b, lst in (("reference", c1), ("student_diff_aux", c2)):
                    x = diff(R, f"student_same_aux_probe{k}", f"{b}_probe{k}")
                    t_ = rec(R, f"student_same_aux_probe{k} - {b}_probe{k}", "gini", x, True)
                    lst.append(f"{fp(t_)} ({sum(v > 0 for v in x)}/{len(x)})")
            A(f"| {R['cfg']['share']} | " + " / ".join(c1) + " | " + " / ".join(c2) + " |")
        A("")

# ------------------------------------------------------------------ H6
A("## H6. Other conditions")
A("")
C6 = [("round", "Released forecast rounded to multiples of v (standardised units)", "round_aux"),
      ("noise", "Gaussian noise with std v on the released forecast", "noise_aux"),
      ("taskweight", "Task-loss weight of the teacher", "task_weight"),
      ("studentlr", "Student with the teacher's learning rate and batch size", "student_lr"),
      ("teacherlr", "Teacher learning rate (and number of distillation weeks, suffix _n)", "lr")]
for mode, title, key in C6:
    rs = sel(mode=mode)
    A(f"### H6 {mode}: {title}")
    A("")
    A("| label | cfg | task | value | note | teacher | same_aux | same−ref (n>0) | same−diff (n>0) | R² T | R² S | S epochs | S hit_cap |")
    A("|---" * 13 + "|")
    for R in sorted(rs, key=lambda R: (CFG_ORDER[R["cfg_name"]], LAB_ORDER[R["label"]], TASKS.index(R["task"]),
                                       R["suf"], R["cfg"].get(key) or 0, R["cfg"].get("n_noise"))):
        S = R["stats"]
        v = R["cfg"].get(key)
        if mode == "studentlr":
            v = f"{v} / bs {R['cfg'].get('student_batch_size')}"
        A(f"| {R['label']} | {R['cfg_name']} | {R['task']} | {v} | {suffix_note(R)} | {g(R, 'teacher')} | "
          f"**{g(R, 'student_same_aux')}** | {fp(S.get('d_reference'))} ({npos(R, 'reference')}) | "
          f"{fp(S.get('d_student_diff_aux'))} ({npos(R, 'student_diff_aux')}) | {g(R, 'teacher', 'task_score')} | "
          f"{g(R, 'student_same_aux', 'task_score')} | {g(R, 'student_same_aux', 'epochs_trained', 0)} | "
          f"{g(R, 'student_same_aux', 'hit_cap')} |")
    A("")
    A("Reference points with default settings (stage 12, share all, same label/cfg/task) are in H1.")
    A("")

A("## Completeness")
A("")
A("No problems found (every run: 10 seeds 0-9, all rows on the same seeds, no NaN in gini / leakage_prior)."
  if not problems else "\n".join("- " + p for p in problems))
A("")
(H / "summary_tables.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
with open(H / "summary_tables.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(out[0]))
    w.writeheader()
    w.writerows({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()} for r in out)
print("runs", len(runs), "| csv rows", len(out), "| problems", len(problems), problems[:10])
