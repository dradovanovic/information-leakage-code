"""Summary tables of stage 15_own_head from the copied runs.csv files (standard library only).
Run from anywhere:  python build_tables.py"""
import csv, math, statistics as st
from pathlib import Path
H = Path(__file__).resolve().parent
NEW = H / "raw/results/15_own_head/cer2011"
OLD = H.parent / "headline_2026-12/raw/results/14_headline/cer2011"
LABELS = ["Retired", "Employment_Status", "Single"]
VAR = ["mlp_random", "wang_do0_random", "daypatch_random", "daypatch_masked"]
KS = [10, 30, 100, 300]
SEEDS = list(range(100, 110))
BODIES = ["student_same_aux", "reference", "student_diff_aux", "student_same_taskonly", "student_same_shuffled",
          "teacher", "teacher_taskonly", "student_diff_pretrain", "baseline_linear"]
HEADS = ["teacher", "student_same_aux", "student_diff_aux", "student_diff_pretrain", "student_same_shuffled",
         "teacher_taskonly", "student_same_taskonly", "reference"]
REPEAT = ["teacher", "student_same_aux", "student_diff_aux", "student_same_shuffled"]
rows, problems = [], []


def load(root, l, v):
    d = {}
    with open(root / l / f"{v}_task-next_day" / "runs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["readout"] == "heldout_household":
                key = (r["model"], int(r["seed"]))
                if key in d:
                    problems.append(f"duplicate {l} {v} {key}")
                d[key] = r
    return d


def num(r, c):
    s = (r.get(c) or "").strip()
    return {"True": 1.0, "False": 0.0}.get(s, float(s) if s else float("nan"))


def vals(d, m, c):
    return [num(d[m, s], c) if (m, s) in d else float("nan") for s in SEEDS]


def ci(x):
    """mean and half width of the 95% t interval (n = 10, t = 2.262)"""
    assert len(x) == 10 and not any(map(math.isnan, x))
    return st.mean(x), 2.262 * st.stdev(x) / math.sqrt(10)


def add(table, l, v, k, row, metric, m, h=None, n_pos=None):
    rows.append(dict(table=table, label=l, variant=v, k=k, row=row, metric=metric, mean=m,
                     ci_low="" if h is None else m - h, ci_high="" if h is None else m + h,
                     n_seeds=10, n_positive="" if n_pos is None else n_pos))


def f(m, h):
    return f"{m:.3f} [{m - h:.3f}, {m + h:.3f}]"


md = ["# Own-head run (stage 15_own_head): summary tables", "",
      "Source: watson `results/15_own_head/`, jobs 161927-161935, code 81adae9+local_2026-12-19_1620, copied to `raw/`. "
      "Dataset cer2011, task next_day, 10 seeds (100-109), readout held-out households. "
      "Values: mean [95% t interval over seeds]. Built by `build_tables.py`.", "",
      "Own-head rows: each seed is the mean over 5 draws of the k labelled households (public group). "
      "`reference` is the shared start before distillation (random, or masked-pretrained for daypatch_masked).", ""]
A, B, C, D = [], [], [], []
for l in LABELS:
    for v in VAR:
        d = load(NEW, l, v)
        models = {m for m, _ in d}
        if {s for _, s in d} != set(SEEDS) or len(d) != 10 * len(models):
            problems.append(f"incomplete seeds {l} {v}")
        need = [f"{b}_probe{k}" for b in BODIES for k in KS if b != "student_diff_pretrain" or v == "daypatch_masked"]
        problems += [f"missing {l} {v} {m}" for m in need if m not in models]
        with open(NEW / l / f"{v}_task-next_day" / "runs.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                for c in ("gini", "leakage", "leakage_prior"):
                    if math.isnan(num(r, c)):
                        problems.append(f"NaN {l} {v} {r['model']} {r['seed']} {r['readout']} {c}")
        for metric in ("gini", "leakage_prior"):
            A += [f"### {l}, {v}, {metric}", "", "| own head on | " + " | ".join(f"k={k}" for k in KS) + " |",
                  "|---" * 5 + "|"]
            for b in BODIES:
                if f"{b}_probe10" not in models:
                    continue
                cells = []
                for k in KS:
                    m, h = ci(vals(d, f"{b}_probe{k}", metric))
                    add("A", l, v, k, b, metric, m, h); cells.append(f(m, h))
                A.append(f"| {b} | " + " | ".join(cells) + " |")
            A.append("")
        B += [f"### {l}, {v}", "", "| student_same_aux minus | " + " | ".join(f"k={k}" for k in KS) + " |", "|---" * 5 + "|"]
        for b in ["reference", "student_diff_aux", "student_diff_pretrain", "student_same_taskonly", "baseline_linear"]:
            if f"{b}_probe10" not in models:
                continue
            cells = []
            for k in KS:
                x = [p - q for p, q in zip(vals(d, f"student_same_aux_probe{k}", "gini"), vals(d, f"{b}_probe{k}", "gini"))]
                m, h = ci(x); n = sum(i > 0 for i in x)
                add("B", l, v, k, "student_same_aux - " + b, "gini", m, h, n); cells.append(f"{f(m, h)}, {n}/10")
            B.append(f"| {b} | " + " | ".join(cells) + " |")
        B.append("")
        C += [f"### {l}, {v}", "", "| model | gini | forecast R2 | epochs (mean) | hit_cap |", "|---" * 5 + "|"]
        for b in HEADS:
            if b not in models:
                continue
            m, h = ci(vals(d, b, "gini")); add("C", l, v, "", b, "gini", m, h)
            r2 = vals(d, b, "task_score"); ep = vals(d, b, "epochs_trained"); hc = vals(d, b, "hit_cap")
            c2 = c3 = c4 = "-"
            if not any(map(math.isnan, r2)):
                a, e = ci(r2); add("C", l, v, "", b, "task_score", a, e); c2 = f(a, e)
            if not any(map(math.isnan, ep)):
                a, e = ci(ep); add("C", l, v, "", b, "epochs_trained", a, e); c3 = f"{a:.1f}"
                if b.startswith("teacher"):  # teachers carry no hit_cap column; the cap is 200 epochs
                    hc = [float(i >= 200) for i in ep]
            if not any(map(math.isnan, hc)):
                c4 = f"{int(sum(hc))}/10"; add("C", l, v, "", b, "hit_cap_share", sum(hc) / 10)
            C.append(f"| {b} | {f(m, h)} | {c2} | {c3} | {c4} |")
        rr = vals(d, "teacher_taskonly", "real_rel_change")
        if any(x != 0 for x in rr):
            problems.append(f"teacher_taskonly head moved {l} {v}")
        C.append("")
        o = load(OLD, l, v)
        for b in REPEAT:
            x, y = vals(o, b, "gini"), vals(d, b, "gini")
            (mo, _), (mn, _), (dm, dh) = ci(x), ci(y), ci([q - p for p, q in zip(x, y)])
            mx = max(abs(p - q) for p, q in zip(x, y))
            add("D", l, v, "", b, "gini_headline", mo); add("D", l, v, "", b, "gini_new", mn)
            add("D", l, v, "", b, "gini_new_minus_headline", dm, dh); add("D", l, v, "", b, "max_abs_seed_difference", mx)
            D.append((abs(dm), f"| {l} | {v} | {b} | {mo:.3f} | {mn:.3f} | {f(dm, dh)} | {mx:.3f} |", l, v, b))
md += ["## A. Own head (attack 2)", ""] + A + ["## B. Paired differences per seed, gini", "",
       "Mean [95% interval], number of seeds with a positive difference.", ""] + B
md += ["## C. Never-trained head (attack 1)", "", "Teacher cap 200 epochs, student cap 600.", ""] + C
md += ["## D. Repeat check against 14_headline (gini)", "",
       "| label | variant | model | headline | new | new - headline (paired) | largest single-seed difference |", "|---" * 7 + "|"]
md += [x[1] for x in D] + [""]
big = max(D)
md += [f"Largest difference of means: {big[0]:.3f} ({big[2]}, {big[3]}, {big[4]}).", "", "## Completeness", "",
       "No problems found." if not problems else "\n".join("- " + p for p in problems), ""]
(H / "summary_tables.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
with open(H / "summary_tables.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader()
    w.writerows({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()} for r in rows)
print("problems:", problems[:20], len(problems), "| rows", len(rows), "| largest", big[0], big[2:])
