"""Tables of the positioning pilot (stage 16) from the copied runs.csv files. Standard library only.
    python build_tables.py [folder with <dataset>/<label>/<run>/runs.csv]     default: raw/results/16_positioning
Writes summary_tables.md. Cells: mean (sd over seeds); paired cells: mean difference per seed
[95% t-interval] positive seeds/seeds. Readout: held-out households."""
import csv, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "raw/results/16_positioning"
TQ = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262]
KS = ("30", "300")


def load(f):
    d = defaultdict(dict)
    for r in csv.DictReader(open(f)):
        if r["readout"] == "heldout_household":
            d[r["model"]][int(r["seed"])] = r
    return d


def vals(d, row, met):
    return {s: float(r[met]) for s, r in d.get(row, {}).items() if r.get(met) not in (None, "")}


def cell(d, row, met="gini", k=3):
    v = list(vals(d, row, met).values())
    if not v:
        return "-"
    return f"{st.mean(v):.{k}f}" + (f" ({st.stdev(v):.{k}f})" if len(v) > 1 else "")


def pair(d, a, b, met="gini"):
    x, y = vals(d, a, met), vals(d, b, met)
    v = [x[s] - y[s] for s in sorted(x) if s in y]
    if not v:
        return "-"
    m = st.mean(v)
    if len(v) == 1:
        return f"{m:+.3f}"
    h = TQ[len(v) - 2] * st.stdev(v) / math.sqrt(len(v))
    return f"{m:+.3f} [{m - h:+.3f}, {m + h:+.3f}] {sum(i > 0 for i in v)}/{len(v)}"


MODELS = [("reference", "untrained start"), ("baseline_linear", "linear on raw week, all training labels"),
          ("teacher", "teacher"), ("teacher_start_head", "teacher body + start head"),
          ("teacher_taskonly", "forecast-only teacher"),
          ("student_same_aux", "same start, public"), ("student_same_aux_owner", "same start, owner"),
          ("student_same_aux_ownersmall", "same start, owner, public-sized"),
          ("student_diff_aux", "different start, public"), ("student_diff_aux_owner", "different start, owner"),
          ("student_same_shuffled", "shuffled label, public"), ("student_same_shuffled_owner", "shuffled label, owner"),
          ("student_same_taskonly", "forecast-only teacher's student, public"),
          ("student_same_taskonly_owner", "forecast-only teacher's student, owner"),
          ("teacher_suppressed", "suppressed teacher"),
          ("teacher_suppressed_start_head", "suppressed teacher body + start head"),
          ("student_same_suppressed", "student of suppressed teacher, public"),
          ("student_same_suppressed_owner", "student of suppressed teacher, owner")]
for a in ("0.25", "0.5", "0.75"):
    MODELS += [(f"student_noise{a}", f"start mixed {a}, own head"),
               (f"student_noise{a}_start_head", f"start mixed {a}, public start head")]
P = "_probe"
A1 = [(f"teacher_forecast{P}", f"student_same_aux{P}", "same-start student minus forecast only"),
      (f"teacher_weekforecast{P}", f"student_same_aux{P}", "same-start student minus week + forecast"),
      (f"baseline_linear{P}", f"student_same_aux{P}", "same-start student minus raw week"),
      (f"baseline_linear{P}", f"teacher_weekforecast{P}", "week + forecast minus raw week"),
      (f"teacher_taskonly_forecast{P}", f"teacher_forecast{P}", "forecast only: teacher minus forecast-only teacher")]
B = [("student_same_aux", "student_same_aux_owner", "owner minus public transfer set"),
     ("student_same_aux", "student_same_aux_ownersmall", "owner (public-sized) minus public"),
     ("student_diff_aux_owner", "student_same_aux_owner", "owner: same minus different start"),
     ("student_same_shuffled_owner", "student_same_aux_owner", "owner: same start minus shuffled label"),
     ("student_same_taskonly_owner", "student_same_aux_owner", "owner: same start minus forecast-only teacher"),
     ("student_same_aux", "student_same_suppressed", "public: suppressed minus unsuppressed"),
     ("student_same_aux_owner", "student_same_suppressed_owner", "owner: suppressed minus unsuppressed"),
     ("student_same_taskonly_owner", "student_same_suppressed_owner", "owner: suppressed minus forecast-only teacher")]

md = ["# Positioning pilot (stage 16): who distils?", "", __doc__.split("Writes summary_tables.md. ")[1].strip(), ""]


def table(head, rows):
    md.extend(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""])


for f in sorted(ROOT.rglob("runs.csv")):
    d = load(f)
    md += [f"## {' / '.join(f.parent.relative_to(ROOT).parts)} ({len(d['teacher'])} seeds)", "",
           "**Scores.** Attack 1 = the model's own attribute head, no labels; Attack 2 = new head, k labelled public households.", ""]
    table(["model", "Attack 1 gini", "Attack 1 leakage_prior"] + [f"Attack 2 gini, k={k}" for k in KS]
          + ["forecast R2", "epochs", "share at limit"],
          [[name, cell(d, m), cell(d, m, "leakage_prior")] + [cell(d, f"{m}{P}{k}") for k in KS]
           + [cell(d, m, "task_score"), cell(d, m, "epochs_trained", 0), cell(d, m, "hit_cap", 1)]
           for m, name in MODELS if m in d])
    md += ["**A1, no student (gini).**", ""]
    table(["attacker input"] + [f"k={k}" for k in KS],
          [[n, *(cell(d, f"{m}{P}{k}") for k in KS)] for m, n in
           [("baseline_linear", "raw week"), ("teacher_forecast", "forecast"), ("teacher_weekforecast", "week + forecast"),
            ("teacher_taskonly_forecast", "forecast of forecast-only teacher"),
            ("teacher_taskonly_weekforecast", "week + forecast of forecast-only teacher")]])
    md += ["**A1, paired differences (gini).**", ""]
    table(["comparison"] + [f"k={k}" for k in KS], [[n, *(pair(d, a + k, b + k) for k in KS)] for b, a, n in
                                                   [(x, y, n) for x, y, n in A1]])
    md += ["**B1 and B2, paired differences (gini).**", ""]
    table(["comparison", "Attack 1"] + [f"Attack 2, k={k}" for k in KS],
          [[n, pair(d, a, b), *(pair(d, f"{a}{P}{k}", f"{b}{P}{k}") for k in KS)] for b, a, n in B if a in d])
    s = "teacher_suppressed"
    md += [f"Suppression: epochs {cell(d, s, 'suppress_epochs', 1)}, at limit {cell(d, s, 'suppress_hit_cap', 1)}, "
           f"validation cross-entropy above uniform {cell(d, s, 'suppress_excess_before')} before, "
           f"{cell(d, s, 'suppress_excess', 4)} after.", ""]
(H / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
