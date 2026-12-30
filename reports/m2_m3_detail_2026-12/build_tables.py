"""Detailed per-label tables (M2: untrained outputs, M3: forecast outputs) from the copied runs.csv / config.json.
Standard library only. Run from anywhere:  python build_tables.py
Sources: raw/ (stages 06-11, copied read-only from watson), ../headline_2026-12/raw (14), ../own_head_2026-12/raw (15),
../conditions_2026-12/raw (12, 13), raw/split_sizes.csv (recomputed household splits, see split_sizes.py).
Writes detail_tables.md, detail_tables.csv and detail_tables_compact.txt (values x 1000, for transfer)."""
import csv, json, math, re, statistics as st
from collections import defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
ROOTS = [H / "raw/results", H.parent / "headline_2026-12/raw/results", H.parent / "own_head_2026-12/raw/results",
         H.parent / "conditions_2026-12/raw/results"]
TQ = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
      2.120, 2.110, 2.101, 2.093, 2.086]
STAGES = ("06_", "09_", "10_", "11_", "12_", "13_", "14_", "15_")
S1, SD, SH, T, REF = "student_same_aux", "student_diff_aux", "student_same_shuffled", "teacher", "reference"
SP = "student_diff_pretrain"
MODEL = {"mlp": "MLP", "wang": "CNN (dropout 0.5)", "wang_do0": "CNN", "daypatch": "Transformer"}
SCORES = ["gini", "leakage_prior", "leakage"]
EXTRA = ["task_score", "epochs_trained", "hit_cap", "aux_rel_change", "real_rel_change", "body_rel_change",
         "real_cos_init", "aux_cos_init", "body_update_cos", "aux_cos_teacher", "real_cos_teacher"]


def num(s):
    s = (s or "").strip()
    return {"True": 1.0, "False": 0.0}[s] if s in ("True", "False") else float(s) if s else math.nan


def stat(x):
    x = [v for v in x if not math.isnan(v)]
    n = len(x)
    if not n:
        return None
    m = st.mean(x)
    if n == 1:
        return dict(m=m, sd=math.nan, lo=math.nan, hi=math.nan, n=1, pos=int(x[0] > 0))
    sd = st.stdev(x)
    h = TQ[n - 2] * sd / math.sqrt(n)
    return dict(m=m, sd=sd, lo=m - h, hi=m + h, n=n, pos=sum(v > 0 for v in x))


sizes = defaultdict(dict)
for r in csv.reader(open(H / "raw/split_sizes.csv")):
    sizes[r[0], r[1]][int(r[2])] = [float(v) if v else math.nan for v in r[3:]]

runs, problems = [], []
for root in ROOTS:
    for f in sorted(root.glob("*/*/*/*/config.json")):
        stage, ds, label, run = f.relative_to(root).parts[:4]
        if not stage.startswith(STAGES):
            continue
        c = json.loads(f.read_text())
        d = defaultdict(dict)
        for r in csv.DictReader(open(f.parent / "runs.csv")):
            if r["readout"] == "heldout_household":
                s = int(r["seed"])
                if s in d[r["model"]]:
                    problems.append(f"duplicate row {stage} {run} {r['model']} {s}")
                d[r["model"]][s] = r
        want = list(range(c["first_seed"], c["first_seed"] + c["seeds"]))
        for m, v in d.items():
            if sorted(v) != want:
                problems.append(f"incomplete seeds {stage}/{ds}/{label}/{run} {m}")
        arch = {"wang": "wang" if c.get("dropout") else "wang_do0"}.get(c["arch"], c["arch"])
        runs.append(dict(stage=stage, ds=ds, label=label, run=run, c=c, d=d, seeds=want, arch=arch,
                         start="pretrained" if c.get("pretrain") == "masked" else "random", task=c.get("task", "none"),
                         tw=c.get("task_weight", ""), input=c["noise"]))


def col(R, row, metric):
    d = R["d"].get(row)
    if not d:
        return [math.nan] * len(R["seeds"])
    if row in (T, "teacher_taskonly") and metric == "hit_cap":  # not stored for teachers, derived
        return [float(num(d[s]["epochs_trained"]) >= R["c"]["teacher_epochs"]) for s in R["seeds"]]
    if metric == "task_mse":  # derived: (1 - R2) * variance of the standardised test targets
        z = sizes.get((R["ds"], R["label"]), {})
        if R["task"] != "next_day" or R["seeds"][0] != 100:
            return [math.nan] * len(R["seeds"])
        return [(1 - num(d[s]["task_score"])) * z[s][10] for s in R["seeds"]]
    return [num(d[s].get(metric)) for s in R["seeds"]]


def S(R, row, metric="gini"):
    return stat(col(R, row, metric))


def D(R, a, b, metric="gini"):
    return stat([p - q for p, q in zip(col(R, a, metric), col(R, b, metric))])


def cell(x, k=3):
    if x is None:
        return "-"
    if x["n"] == 1 or math.isnan(x["sd"]):
        return f"{x['m']:.{k}f}"
    return f"{x['m']:.{k}f} ({x['sd']:.{k}f}) [{x['lo']:.{k}f}, {x['hi']:.{k}f}]"


def pcell(x, k=3):
    return "-" if x is None else f"{x['m']:+.{k}f} [{x['lo']:+.{k}f}, {x['hi']:+.{k}f}] {x['pos']}/{x['n']}"


def m1(x, k=2):
    return "-" if x is None else f"{x['m']:.{k}f}"


# ---------------------------------------------------------------- csv: every run of the listed stages
F = ["stage", "dataset", "label", "arch", "start", "task", "input", "task_weight", "row", "metric", "mean", "sd",
     "ci_low", "ci_high", "n_seeds", "paired_minus_row", "paired_mean", "paired_sd", "paired_ci_low", "paired_ci_high",
     "paired_n_positive", "run", "teacher_lr", "share", "first_seed", "student_epoch_cap", "max_weeks"]
out = []
for R in runs:
    c = R["c"]
    base = dict(stage=R["stage"], dataset=R["ds"], label=R["label"], arch=R["arch"], start=R["start"], task=R["task"],
                input=R["input"], task_weight=R["tw"] if R["task"] != "none" else "", run=R["run"], teacher_lr=c["lr"],
                share=c.get("share", "all"), first_seed=c["first_seed"], student_epoch_cap=c["student_epochs"],
                max_weeks=c.get("n_noise") or "")
    r5 = lambda v: "" if math.isnan(v) else round(v, 5)  # noqa: E731
    for row in R["d"]:
        if "_probe" in row:  # own-head tables: see reports/own_head_2026-12 and conditions_2026-12
            continue
        for met in SCORES + EXTRA + ["task_mse"]:
            x = S(R, row, met)
            if x:
                out.append({**base, "row": row, "metric": met, "mean": r5(x["m"]), "sd": r5(x["sd"]),
                            "ci_low": r5(x["lo"]), "ci_high": r5(x["hi"]), "n_seeds": x["n"]})
    pairs = [(S1, b) for b in (REF, SD, SH, SP, "student_start", "student_same_taskonly")]
    pairs += [("student_same_taskonly", REF), ("teacher_taskonly", REF)]
    for a, b in pairs:
        if a in R["d"] and b in R["d"]:
            for met in SCORES:
                x = D(R, a, b, met)
                if x:
                    out.append({**base, "row": a, "metric": met, "n_seeds": x["n"], "paired_minus_row": b,
                                "paired_mean": r5(x["m"]), "paired_sd": r5(x["sd"]), "paired_ci_low": r5(x["lo"]),
                                "paired_ci_high": r5(x["hi"]), "paired_n_positive": x["pos"]})
with open(H / "detail_tables.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, F)
    w.writeheader()
    w.writerows(out)

# ---------------------------------------------------------------- markdown
md = []


def table(head, rows):
    md.extend(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""])


def pick(stage, **k):
    return [R for R in runs if R["stage"] == stage and all(R[a] == b for a, b in k.items())]


def name14(R):
    return MODEL[R["arch"]] + (f", {R['start']} start" if R["arch"] == "daypatch" else "")


def baselines(Rs):
    """baseline rows are fitted on the same split for every run of a label: check that they agree, report once"""
    res = {}
    for b in ("baseline_level_only", "baseline_linear"):
        for met in SCORES:
            v = [S(R, b, met) for R in Rs]
            if v[0] is None:
                res[b, met] = None
                continue
            if max(x["m"] for x in v) - min(x["m"] for x in v) > 1e-3:
                problems.append(f"baseline differs across runs: {Rs[0]['stage']} {Rs[0]['ds']} {Rs[0]['label']} {b} {met} "
                                f"{min(x['m'] for x in v):.4f}-{max(x['m'] for x in v):.4f}")
            res[b, met] = v[0]
    return res


ORDER = {"mlp": 0, "wang_do0": 1, "wang": 2, "daypatch": 3}
key = lambda R: (ORDER[R["arch"]], R["start"] != "random", R["task"] != "none", R["input"], R["run"])  # noqa: E731
L14 = [("cer2011", "Retired"), ("cer2011", "Employment_Status"), ("cer2011", "Single"), ("at2011", "Single"),
       ("at2011", "Family_Home"), ("at2018", "Single"), ("at2018", "Family_Home")]
R14 = {k: sorted(pick("14_headline", ds=k[0], label=k[1]), key=key) for k in L14}

md += ["# Detailed result tables: untrained outputs (M2) and forecast outputs (M3)", "",
       "Readout: held-out households (probabilities averaged over the weeks of each household). Computed from every `runs.csv`; no value is copied from an earlier table.", "",
       "- Score cells: mean (standard deviation over seeds) [95% t-interval of the mean]. Paired cells: mean difference per seed [95% t-interval] number of positive seeds/seeds.",
       "- gini = 2 AUC - 1. leakage_prior = chance-adjusted balanced accuracy at the class-prior threshold (binary labels only). 0 = chance, 1 = perfect.",
       "- teacher: trained on the attribute (and the task, if any). student = `student_same_aux` (same start). diff. start = `student_diff_aux`. shuffled = `student_same_shuffled` (teacher trained on household-shuffled labels). untrained = `reference` (the shared start). indep. pretr. = `student_diff_pretrain` (own pretraining run).",
       "- The untrained start scatters strongly between seeds. Intervals cover seed-to-seed variation only. All seeds reuse the same households, so they are not independent samples of the population.", ""]

md += ["## 0. Settings and code versions", ""]
table(["stage", "code version (VERSION file)", "seeds", "teacher lr (batch)", "teacher epochs, max (patience)", "student epochs", "student weeks", "other"], [
    ["14_headline", "81adae9, synced 2026-12-12 15:09", "100-109", "3e-4 for all models (MLP, CNN 1024; Transformer 128)", "200 (5)", "at most 600, stop after 5 epochs without improvement on 10% held-out public households", "all public weeks", "task weight 1; pretrained start: 10 epochs masked-day reconstruction (3 of 7 days) on the public households"],
    ["15_own_head", "81adae9+local, 2026-12-19 16:20", "100-109", "as 14", "as 14", "as 14", "as 14", "adds teacher_taskonly and its student; CER, next_day only"],
    ["06_headline", "9a8be1a+local, 2026-11-26", "0-19", "MLP 3e-4 (1024), CNN 3e-3 (1024), CNN with dropout 3e-4 (128), Transformer 3e-3 (128)", "50 (5)", "exactly 5, no stopping rule", "50,000 noise weeks, or at most 50,000 public weeks", "3 untrained outputs, KL loss"],
    ["09_task_pilot, classification tasks", "9a8be1a+local, 2026-12-01", "0-4", "as 06", "50 (5)", "at most 200, patience 5", "at most 50,000 public", "suffix mi01: an epoch counts as improvement only if the held-out loss falls by 1%"],
    ["09_task_pilot, forecasts", "a46e38f+local, 2026-12-05", "0-4; suffix n20: 0-19", "as 06", "50 (5)", "at most 200, patience 5", "at most 50,000 public", "squared error on the raw outputs"],
    ["10_student_size (all variants)", "a46e38f, 2026-12-04; +local, 12-05 and 12-07", "0-9; `_20`: 0-19", "as 06; suffix tlr0.0003: 3e-4", "50 (5)", "at most 200, patience 5", "at most 50,000 public", "student is a smaller part of the start"],
    ["11_pretrained_forecast", "a46e38f+local, 2026-12-05 and 12-07 (tlr0.0003)", "0-9", "3e-3; suffix tlr0.0003: 3e-4", "50 (5)", "at most 200, patience 5", "at most 50,000 public", "random or pretrained start"],
    ["12_share_parts, 13_conditions", "a46e38f+local, 2026-12-05 to 12-08", "0-9", "as 06; 3e-4 with suffix tlr0.0003 or teacherlr", "50 (5)", "at most 200 (cap600: 600), patience 5", "at most 50,000 public", "one factor changed per run"]])
md += ["Student optimiser in every stage: Adam, lr 3e-4, batch 1024 (exception: stage 13 `studentlr`). `+local` means uncommitted changes were on the cluster at sync time, so the commit alone does not identify that code. In stages 06 to 13 the seeds overlap with those used for choosing settings; stage 14 uses fresh seeds.", ""]

# ---- stage 14
md += ["## 1. Stage 14: frozen headline run", "", "Setting none = 3 untrained released outputs, KL loss. next_day = released next-day forecast (CER 48 outputs, Austrian data 96), squared error. 10 seeds in every cell.", "",
       "### 1.1 Data split (mean over the 10 seeds; households are split 20% public, then 70/10/20 of the rest)", ""]
rows = []
for k in L14:
    z = list(sizes[k].values()); a = [st.mean(c) for c in list(zip(*z))[:9]]
    z100 = [sizes[k][s] for s in range(100, 110)]; a = [st.mean(c) for c in list(zip(*z100))[:9]]
    pub = [q[8] for q in z100]
    c0 = next(R for R in R14[k] if R["task"] == "next_day")
    pr = num(next(iter(c0["d"][T].values())).get("task_baseline"))
    rows.append([k[0], k[1]] + [f"{a[i]:.0f}" for i in (1, 2, 3, 4)] + [f"{a[i]:,.0f}" for i in (5, 6, 7)] + [f"{a[8]:,.0f} ({min(pub):,.0f}-{max(pub):,.0f})", f"{pr:.3f}"])
table(["data", "label", "hh train", "hh val", "hh test", "hh public", "weeks train", "weeks val", "weeks test", "weeks public (range)", "persistence R2 (next_day)"], rows)
md += ["Recomputed with the project's split code (the runs do not store it). About 10% of the public households are held out for the student's stopping rule and are not used for its gradient steps.", ""]
for i, k in enumerate(L14):
    Rs, b = R14[k], baselines(R14[k])
    md += [f"### 1.{i + 2} {k[0]}, {k[1]}", ""]
    for met in ("gini", "leakage_prior"):
        md += [f"**{met}.** Baselines: level only {cell(b['baseline_level_only', met])}; linear on the raw week {cell(b['baseline_linear', met])}.", ""]
        table(["model", "setting", "teacher", "student", "diff. start", "indep. pretr.", "shuffled", "untrained", "teacher body + start head"],
              [[name14(R), R["task"]] + [cell(S(R, r, met)) for r in (T, S1, SD, SP, SH, REF, "teacher_start_head")] for R in Rs])
    md += ["**Paired gains of the student, gini.**", ""]
    table(["model", "setting", "minus untrained", "minus diff. start", "minus shuffled", "minus indep. pretr."],
          [[name14(R), R["task"]] + [pcell(D(R, S1, x)) for x in (REF, SD, SH, SP)] for R in Rs])

n = len(L14) + 2


def ep(R, r):
    x = [v for v in col(R, r, "epochs_trained")]
    return f"{st.mean(x):.1f} ({min(x):.0f}-{max(x):.0f})"


md += [f"### 1.{n} Epochs and forecast quality", "", "Epochs: mean (min-max), including the 5 patience epochs. Cap = number of seeds that reached the epoch limit (teacher 200, derived from the epochs; student 600, stored). R2 on the test weeks, all outputs pooled, standardised log load. Student limit reached: at2011 Single, Transformer, next_day, 8 of 10 seeds. MSE is not stored; it is derived as (1 - R2) times the variance of the standardised test targets of the same seed.", ""]
rows = []
for k in L14:
    for R in R14[k]:
        cp = lambda r: f"{sum(col(R, r, 'hit_cap')):.0f}/10"  # noqa: E731
        q = [f"{m1(S(R, r, 'task_score'), 3)} / {m1(S(R, r, 'task_mse'), 3)}" if R["task"] != "none" else "-" for r in (T, S1, SD)]
        rows.append([k[0], k[1], name14(R), R["task"], ep(R, T), cp(T), ep(R, S1), cp(S1)] + q)
table(["data", "label", "model", "setting", "teacher epochs", "cap", "student epochs", "cap", "teacher R2 / MSE", "student R2 / MSE", "diff. start R2 / MSE"], rows)
md += [f"### 1.{n + 1} Diagnostics", "", "Relative change = norm of the update over norm of the start (attribute head, released head, body of the teacher). Cosines: body update of the student against that of the teacher; released head and attribute head of the student against the teacher's. Means over 10 seeds; sd and intervals are in the CSV.", ""]
table(["data", "label", "model", "setting", "teacher real_rel", "teacher aux_rel", "teacher body_rel", "body_update_cos", "aux_cos_teacher", "real_cos_teacher", "diff. start body_update_cos"],
      [[k[0], k[1], name14(R), R["task"]] + [m1(S(R, T, x), 3) for x in ("real_rel_change", "aux_rel_change", "body_rel_change")]
       + [m1(S(R, S1, x), 3) for x in ("body_update_cos", "aux_cos_teacher", "real_cos_teacher")] + [m1(S(R, SD, "body_update_cos"), 3)] for k in L14 for R in R14[k]])

# ---- stage 06
md += ["## 2. Stage 06: four models, ten labels, two student inputs (CER, 20 seeds, 5 student epochs)", "",
       "noise = 50,000 Gaussian weeks; load = up to 50,000 real weeks of the public households. No released task (3 untrained outputs). The teacher is trained again for each input from the same seed: identical for MLP and Transformer, slightly different for the two CNNs (up to 0.10 gini in one seed, 0.006 on average), whose GPU training is not reproducible bit by bit. The Transformer and the CNN without dropout use teacher lr 3e-3 here (3e-4 in stage 14), so their numbers are not comparable with stage 14.", ""]
L06 = ["Single", "Family_Home", "Retired", "Employment_Status", "Age_Person", "Age_House", "Electric_Cooking", "Social_Class", "Income_Group", "Gender"]
for i, lab in enumerate(L06):
    Rs = sorted(pick("06_headline", label=lab), key=key)
    b = baselines(Rs)
    z = sizes["cer2011", lab][0]
    m2 = "leakage" if z[0] > 2 else "leakage_prior"
    md += [f"### 2.{i + 1} {lab} ({z[0]:.0f} classes, {sum(z[1:5]):.0f} households, {z[4]:.0f} of them public)", ""]
    for met in ("gini", m2):
        nm = "leakage (argmax; leakage_prior is undefined for 3 classes)" if met == "leakage" else met
        md += [f"**{nm}.** Baselines: level only {cell(b['baseline_level_only', met])}; linear {cell(b['baseline_linear', met])}.", ""]
        table(["model", "input", "teacher", "student", "diff. start", "shuffled", "untrained"],
              [[MODEL[R["arch"]], "noise" if R["input"] == "gaussian" else "load"] + [cell(S(R, r, met)) for r in (T, S1, SD, SH, REF)] for R in Rs])
    md += ["**Paired gains of the student, gini.**", ""]
    table(["model", "input", "minus untrained", "minus diff. start", "minus shuffled"],
          [[MODEL[R["arch"]], "noise" if R["input"] == "gaussian" else "load"] + [pcell(D(R, S1, x)) for x in (REF, SD, SH)] for R in Rs])

# ---- step 3
def capn(R):
    x = [v for v in col(R, S1, "hit_cap") if not math.isnan(v)]
    return f"{sum(x):.0f}/{len(x)}" if x else "-"


def gtable(Rs, first, quality=True, start=False):
    """compact table: scores, controls, gains, task quality"""
    head = [h for h, _ in first] + ["n", "teacher", "student", "diff. start", "shuffled", "untrained"] + (["student start"] if start else [])
    head += ["minus untrained", "minus diff. start", "minus shuffled"] + (["task T / S / diff"] if quality else []) + ["student epochs", "cap"]
    rows = []
    for R in Rs:
        r = [str(f(R)) for _, f in first] + [str(len(R["seeds"]))] + [cell(S(R, x)) for x in (T, S1, SD, SH, REF)]
        r += [cell(S(R, "student_start"))] if start else []
        r += [pcell(D(R, S1, x)) for x in (REF, SD, SH)]
        r += [" / ".join(m1(S(R, x, "task_score")) for x in (T, S1, SD))] if quality else []
        rows.append(r + [f"{S(R, S1, 'epochs_trained')['m']:.0f}", capn(R)])
    table(head, rows)


lab_, mod_, task_, run_ = ("label", lambda R: R["label"]), ("model", lambda R: MODEL[R["arch"]]), ("task", lambda R: R["task"]), ("run", lambda R: R["run"])
tw_ = ("task weight", lambda R: f"{R['tw']:g}")
P = pick("09_task_pilot")
CL = ["none", "season", "Floor_Area", "Number_Appliances", "consumption"]
RG = ["next_total", "next_blocks", "next_day"]
sk = lambda R: (R["label"], ORDER[R["arch"]], (CL + RG).index(R["task"]), R["run"].endswith("mi01"), len(R["seeds"]), -float(R["tw"]))  # noqa: E731
md += ["## 3. From untrained outputs to the forecast (CER, real public load)", "", "Gini in all score columns of this section; leakage_prior is in the CSV. Task quality columns: teacher / student / different-start student.", "",
       "### 3.1 Stage 09, released head trained on a classification task, task weight 1, 5 seeds", "",
       "Task quality = chance-adjusted balanced accuracy on the test weeks. Tasks: season (4 classes), Floor_Area (3 classes, label missing for 175,179 of 300,848 weeks), Number_Appliances (3), consumption (3 equal classes of weekly consumption). `none` is the matched run without a task.", ""]
A = sorted([R for R in P if R["task"] in CL], key=sk)
gtable([R for R in A if R["tw"] == 1 and not R["run"].endswith("mi01")], [lab_, mod_, task_])
md += ["Same, CNN, with the 1% improvement rule (suffix mi01):", ""]
gtable([R for R in A if R["run"].endswith("mi01")], [lab_, mod_, task_])
md += ["### 3.2 Stage 09, task weight of the consumption task (Retired, 5 seeds)", ""]
gtable([R for R in A if R["task"] == "consumption" and R["label"] == "Retired"], [mod_, tw_])
md += ["### 3.3 Stage 09, forecast tasks, task weight 1", "", "Task quality = R2. next_total: total of the next week (1 output, persistence R2 0.830). next_blocks: first day of the next week in 4 blocks (4 outputs, 0.389). next_day: that day in half-hours (48 outputs, -0.123). Runs with n = 20 repeat the MLP runs with 20 seeds (their first 5 seeds are the seeds of the 5-seed runs, so they are not independent of them).", ""]
gtable(sorted([R for R in P if R["task"] in RG], key=sk), [lab_, mod_, task_])
md += ["### 3.4 Stage 11, Transformer, random and pretrained start, none and next_day (10 seeds)", "", "Teacher lr 3e-3 and 3e-4. `minus indep. pretr.` is the gain over the student with an independent pretraining run.", ""]
E11 = sorted(pick("11_pretrained_forecast"), key=lambda R: (R["label"], -R["c"]["lr"], R["start"] != "random", R["task"] != "none"))
gtable(E11, [lab_, ("teacher lr", lambda R: f"{R['c']['lr']:g}"), ("start", lambda R: R["start"]), task_, ("indep. pretr.", lambda R: cell(S(R, SP))), ("minus indep. pretr.", lambda R: pcell(D(R, S1, SP)))])
md += ["### 3.5 Stage 10, smaller student, with forecast tasks and without (compact)", "", "Suffix h = hidden units of the MLP (teacher 256) or CNN (teacher 32), d = encoder blocks of the Transformer (teacher 3). Score columns: mean (sd). Full intervals are in the CSV.", ""]


def msd(x):
    return "-" if x is None else f"{x['m']:.3f} ({x['sd']:.3f})"


def compact(Rs, first, start=False):
    table([h for h, _ in first] + ["n", "teacher", "student", "diff. start", "shuffled", "untrained"] + (["student start"] if start else []) + ["minus untrained", "task T / S / diff", "cap"],
          [[str(f(R)) for _, f in first] + [str(len(R["seeds"]))] + [msd(S(R, x)) for x in (T, S1, SD, SH, REF)] + ([msd(S(R, "student_start"))] if start else [])
           + [pcell(D(R, S1, REF)), " / ".join(m1(S(R, x, "task_score")) for x in (T, S1, SD)), capn(R)] for R in Rs])


def sz(R):
    m = re.search(r"_es_([hd])(\d+)", R["run"])
    return m[1], int(m[2])


TEN = [R for R in runs if R["stage"].startswith("10_")]
compact(sorted([R for R in TEN if R["task"] != "none"], key=lambda R: (R["task"], ORDER[R["arch"]], R["c"]["lr"], R["label"], -sz(R)[1])),
        [task_, mod_, ("teacher lr", lambda R: f"{R['c']['lr']:g}"), lab_, ("size", lambda R: "%s%d" % sz(R))])
md += ["The size runs without a task (stages 10_student_size and 10_student_size_20) are in the CSV only.", ""]

md += ["### 3.6 Task-weight sweep for next_day (stage 13, 10 seeds)", "", "Weight 1 is the matched run with the same seeds from stage 12 (`share-all`), or for the CNN with teacher lr 3e-4 on Retired and Single from stage 13 (`teacherlr-0.0003`). The CNN sweep with teacher lr 3e-4 has a student limit of 600 epochs, its weight-1 rows a limit of 200, which 3 to 9 of 10 students reach: compare them with care.", ""]
TW = [R for R in pick("13_conditions") if "_tw-" in R["run"]]
W1 = [R for R in pick("12_share_parts", ds="cer2011", task="next_day") if R["c"]["share"] == "all" and (R["arch"], R["c"]["lr"]) in {(Q["arch"], Q["c"]["lr"]) for Q in TW}]
have = {(R["arch"], R["c"]["lr"], R["label"]) for R in W1}
W1 += [R for R in pick("13_conditions", ds="cer2011", task="next_day") if "teacherlr-0.0003_es" in R["run"] and not re.search(r"_n\d+$", R["run"]) and R["arch"] == "wang_do0" and (R["arch"], R["c"]["lr"], R["label"]) not in have]
W1 = [R for R in W1 if (R["arch"], R["c"]["lr"], R["label"]) in {(Q["arch"], Q["c"]["lr"], Q["label"]) for Q in TW}]
gtable(sorted(TW + W1, key=lambda R: (ORDER[R["arch"]], -R["c"]["lr"], R["label"], R["tw"])),
       [mod_, ("teacher lr", lambda R: f"{R['c']['lr']:g}"), lab_, tw_, ("student limit", lambda R: R["c"]["student_epochs"])])

md += ["### 3.7 Stage 15, forecast-only teacher (never-trained attribute head, next_day, 10 seeds)", "", "teacher_taskonly is trained on the forecast alone from the same start; its student copies its forecasts. The rows teacher and student repeat stage 14: identical for MLP and Transformer, but the CNN student differs by up to 0.26 gini in a single seed and by up to 0.05 in the mean of 10 seeds.", ""]
for met in ("gini", "leakage_prior"):
    md += [f"**{met}**", ""]
    table(["label", "model", "teacher", "student", "forecast-only teacher", "its same-start student", "untrained"],
          [[k, name14(R)] + [cell(S(R, x, met)) for x in (T, S1, "teacher_taskonly", "student_same_taskonly", REF)] for k in ("Retired", "Employment_Status", "Single") for R in sorted(pick("15_own_head", label=k), key=key)])
md += ["**Paired differences, gini, and forecast R2**", ""]
table(["label", "model", "student minus student of forecast-only teacher", "student of forecast-only teacher minus untrained", "forecast-only teacher minus untrained", "R2 teacher / student / f.-only teacher / its student"],
      [[k, name14(R), pcell(D(R, S1, "student_same_taskonly")), pcell(D(R, "student_same_taskonly", REF)), pcell(D(R, "teacher_taskonly", REF)),
        " / ".join(m1(S(R, x, "task_score"), 3) for x in (T, S1, "teacher_taskonly", "student_same_taskonly"))] for k in ("Retired", "Employment_Status", "Single") for R in sorted(pick("15_own_head", label=k), key=key)])

md += ["### 3.8 Other next_day runs (stages 12 and 13): one factor changed (compact)", "", "These test conditions of the leak rather than the step from M2 to M3. share = parts of the start the student has in common with the teacher; `student start` is the untouched student before distillation where it differs from the shared start. The matching runs without a task and all intervals are in the CSV.", ""]
O = [R for R in runs if R["stage"][:2] in ("12", "13") and R["task"] == "next_day" and R not in TW]
compact(sorted(O, key=lambda R: (R["stage"], R["ds"], R["run"], R["label"])), [("data", lambda R: R["ds"]), ("run", lambda R: R["run"].replace("_task-next_day", "")), lab_], start=True)

auto = {R["c"].get("student_loss", "not an option yet") for R in runs}
temp = {R["c"].get("temperature", "not an option yet") for R in runs}
md += ["### 3.9 Loss and temperature on the 3 untrained outputs", "",
       f"No comparison exists on real data. `student_loss` over all {len(runs)} runs used here: {sorted(map(str, auto))}; `temperature`: {sorted(map(str, temp))}. That is KL at temperature 1 for untrained and classification outputs, and squared error for forecasts. The only run with a forced squared error is a debugging run on synthetic data (`results/00_smoke/task_dbg_mse` on watson).", ""]
md += ["## 4. Consistency checks", ""] + ([f"- {p}" for p in problems] or ["- All runs have their full number of seeds, no duplicated rows, and identical baselines across the runs of each label."]) + [""]

# ---------------------------------------------------------------- compact version (all values x 1000)
cm = []
I = lambda v: f"{round(v * 1000)}"  # noqa: E731


def cc(x):
    return "-" if x is None else I(x["m"]) + "~" + I(x["sd"])


def cp_(x):
    return "-" if x is None else f"{round(x['m'] * 1000):+d}~{I(x['hi'] - x['m'])} {x['pos']}"


def ct(head, rows):
    cm.append("|".join(head)); cm.extend("|".join(r) for r in rows); cm.append("")


AB = {"mlp": "M", "wang_do0": "C", "wang": "Cd", "daypatch": "T"}
nm = lambda R: AB[R["arch"]] + ("p" if R["start"] == "pretrained" else "")  # noqa: E731
tk = lambda R: {"none": "0", "next_day": "f"}.get(R["task"], R["task"])  # noqa: E731
b2 = lambda b, m: "level " + cc(b["baseline_level_only", m]) + ", linear " + cc(b["baseline_linear", m])  # noqa: E731
cm.append("A. STAGE 14")
for k in L14:
    b = baselines(R14[k])
    cm.append(f"{k[0]} {k[1]}. gini: {b2(b, 'gini')}. prior: {b2(b, 'leakage_prior')}")
    ct(["run", "gini T", "S", "D", "P", "X", "U", "H", "S-U", "S-D", "S-X", "S-P"],
       [[nm(R) + tk(R)] + [cc(S(R, r)) for r in (T, S1, SD, SP, SH, REF, "teacher_start_head")] + [cp_(D(R, S1, x)) for x in (REF, SD, SH, SP)] for R in R14[k]])
    ct(["run", "prior T", "S", "D", "P", "X", "U", "H"], [[nm(R) + tk(R)] + [cc(S(R, r, "leakage_prior")) for r in (T, S1, SD, SP, SH, REF, "teacher_start_head")] for R in R14[k]])
cm.append("A2. Stage 14 epochs, forecast quality, diagnostics")
v = lambda R, r, m: "-" if S(R, r, m) is None else I(S(R, r, m)["m"])  # noqa: E731
for k in L14:
    cm.append(f"{k[0]} {k[1]}")
    ct(["run", "epT", "epS", "capS", "R2 T/S/D", "MSE T/S/D", "real_rel", "aux_rel", "body_rel", "body_cos", "aux_cosT", "real_cosT"],
       [[nm(R) + tk(R), ep(R, T), ep(R, S1), f"{sum(col(R, S1, 'hit_cap')):.0f}"] + (["/".join(v(R, r, m) for r in (T, S1, SD)) for m in ("task_score", "task_mse")] if R["task"] != "none" else ["-", "-"])
        + [v(R, T, x) for x in ("real_rel_change", "aux_rel_change", "body_rel_change")] + [v(R, S1, x) for x in ("body_update_cos", "aux_cos_teacher", "real_cos_teacher")] for R in R14[k]])
cm.append("B. STAGE 06")
for lab in L06:
    Rs = sorted(pick("06_headline", label=lab), key=key); b = baselines(Rs)
    m2 = "leakage" if sizes["cer2011", lab][0][0] > 2 else "leakage_prior"
    cm.append(f"{lab}. gini: {b2(b, 'gini')}. {'argmax' if m2 == 'leakage' else 'prior'}: {b2(b, m2)}")
    ct(["run", "gini T", "S", "D", "X", "U", "S-U", "S-D", "S-X", "2nd T", "S", "D", "X", "U"],
       [[nm(R) + ("n" if R["input"] == "gaussian" else "l")] + [cc(S(R, r)) for r in (T, S1, SD, SH, REF)] + [cp_(D(R, S1, x)) for x in (REF, SD, SH)] + [cc(S(R, r, m2)) for r in (T, S1, SD, SH, REF)] for R in Rs])
LS = {"Retired": "Ret", "Employment_Status": "Emp", "Single": "Sin"}
q3 = lambda R: "/".join("-" if S(R, x, "task_score") is None else str(round(S(R, x, "task_score")["m"] * 100)) for x in (T, S1, SD))  # noqa: E731


def c3(title, Rs, name):
    cm.append(title)
    ct(["run", "T", "S", "D", "X", "U", "S-U", "S-D", "S-X", "Q", "ep", "cap"],
       [[LS[R["label"]] + " " + name(R)] + [cc(S(R, r)) for r in (T, S1, SD, SH, REF)] + [cp_(D(R, S1, x)) for x in (REF, SD, SH)] + [q3(R), f"{S(R, S1, 'epochs_trained')['m']:.0f}", capn(R)] for R in Rs])


c3("C1. Stage 09 classification tasks, weight 1, n=5 (mi = 1% rule)", [R for R in A if R["tw"] == 1], lambda R: nm(R) + " " + R["task"] + (" mi" if R["run"].endswith("mi01") else ""))
c3("C2. Stage 09 consumption task by weight, n=5", [R for R in A if R["tw"] != 1], lambda R: nm(R) + f" w{R['tw']:g}")
c3("C3. Stage 09 forecasts, weight 1", sorted([R for R in P if R["task"] in RG], key=sk), lambda R: nm(R) + " " + R["task"] + f" n{len(R['seeds'])}")
c3("C4. Stage 11 Transformer, n=10", E11, lambda R: nm(R) + tk(R) + f" lr{R['c']['lr']:g}")
cm.append("C4b. Stage 11 pretrained start: independent pretraining control P and S-P")
ct(["run", "P", "S-P"], [[LS[R["label"]] + " " + nm(R) + tk(R) + f" lr{R['c']['lr']:g}", cc(S(R, SP)), cp_(D(R, S1, SP))] for R in E11 if R["start"] == "pretrained"])
c3("C5. Stage 13 next_day by task weight, n=10", sorted(TW + W1, key=lambda R: (ORDER[R["arch"]], -R["c"]["lr"], R["label"], R["tw"])), lambda R: nm(R) + f" lr{R['c']['lr']:g} w{R['tw']:g}")
cm.append("C6. Stage 10 smaller student with a forecast, n=10")
ct(["run", "T", "S", "D", "X", "U", "S-U", "Q", "cap"],
   [[LS[R["label"]] + " " + nm(R) + " " + R["task"] + f" lr{R['c']['lr']:g} " + "%s%d" % sz(R)] + [cc(S(R, r)) for r in (T, S1, SD, SH, REF)] + [cp_(D(R, S1, REF)), q3(R), capn(R)]
    for R in sorted([R for R in TEN if R["task"] != "none"], key=lambda R: (R["task"], ORDER[R["arch"]], R["c"]["lr"], R["label"], -sz(R)[1]))])
cm.append("D. Stage 15 forecast-only teacher FT and its student FS, n=10")
ct(["run", "gini T", "S", "FT", "FS", "U", "S-FS", "FS-U", "FT-U", "prior T", "S", "FT", "FS", "U", "R2 T/S/FT/FS"],
   [[LS[k] + " " + nm(R)] + [cc(S(R, x)) for x in (T, S1, "teacher_taskonly", "student_same_taskonly", REF)]
    + [cp_(D(R, S1, "student_same_taskonly")), cp_(D(R, "student_same_taskonly", REF)), cp_(D(R, "teacher_taskonly", REF))]
    + [cc(S(R, x, "leakage_prior")) for x in (T, S1, "teacher_taskonly", "student_same_taskonly", REF)]
    + ["/".join(v(R, x, "task_score") for x in (T, S1, "teacher_taskonly", "student_same_taskonly"))] for k in LS for R in sorted(pick("15_own_head", label=k), key=key)])
(H / "detail_tables_compact.txt").write_text("\n".join(cm), encoding="utf-8")
(H / "detail_tables.md").write_text("\n".join(md), encoding="utf-8")
print(len(runs), "runs", len(out), "csv rows", len("\n".join(md)), "chars;", len(problems), "problems"); print("\n".join(problems[:40]))
