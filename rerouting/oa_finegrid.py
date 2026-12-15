"""OA tuned on a finer (theta0, alpha) grid, overlap penalty, instance B. self-contained (needs only model.py).

the first grid (alpha in {0, .5, 1, 1.5, 2}) has no alpha = 0.25, which is the value the failure scenarios of E5/E6 need,
so OA looked as bad as TH at the largest penalty. this script reports TH, OA (first grid) and OA (fine grid) side by side.

usage: python oa_finegrid.py e2|e3|e5|e6     (e5 needs results/adversarial_overlap.csv from adversarial_search.py)
writes results/oa_finegrid_<exp>.csv and prints mean / max gap and the number of failures at 2% and 5%.
"""
import csv
import os
import sys
import numpy as np
import model as md

gamma = 0.95
thetas = np.arange(0, 3.01, 0.25)
th0s, alphas = np.arange(0, 2.01, 0.5), [0.0, 0.5, 1.0, 1.5, 2.0]                 # first grid (25 members)
th0s_f, alphas_f = np.arange(0, 2.01, 0.25), np.arange(0, 2.01, 0.125)           # fine grid (153 members)
inst = md.make_instance([[0, 1, 2], [0, 1, 3], [4, 5, 6]])
m, cc = inst["m"], inst["cc"]
here = os.path.dirname(os.path.abspath(__file__))


def scenarios(which):
    if which == "e2":
        for rho in [-0.4, 0.0, 0.5, 0.8, 0.95]:
            for s0 in [0.25, 0.5, 1.0, 2.0, 4.0]:
                yield "rho%.2f_s%.2f" % (rho, s0), np.full(m, 0.3), np.full(m, rho), s0
    elif which == "e3":                                                           # same draws as stress.py (seed 1)
        rng = np.random.default_rng(1)
        for n in range(100):
            pi = rng.uniform(0.1, 0.6, m); rho = rng.uniform(-0.1, 0.95, m); s0 = float(rng.choice([0.5, 1.0, 2.0]))
            yield "n%d" % n, pi, rho, s0
    elif which == "e5":
        for row in csv.DictReader(open(os.path.join(here, "results", "adversarial_overlap.csv"))):
            pi = np.array([float(row["pi_%d" % e]) for e in range(m)])
            rho = np.array([float(row["rho_%d" % e]) for e in range(m)])
            rho = np.maximum(rho, 1 - 1 / np.maximum(pi, 1 - pi) + 1e-6)           # csv rounding can leave rho just outside the valid range
            yield "seed%s" % row["seed"], pi, rho, float(row["s0"])
    elif which == "e6":
        for s0 in [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]:
            for pc in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
                pi = np.full(m, 0.3); pi[2] = pc; pi[3] = 0.1
                yield "pc%.2f_s%.1f" % (pc, s0), pi, np.full(m, 0.5), s0


if __name__ == "__main__":
    which = sys.argv[1]
    rows = []
    for name, pi, rho, s0 in scenarios(which):
        p, q = md.chain_params(pi, rho)
        px = md.transition(m, p, q)
        s = md.penalty(inst, s0, "overlap")
        mu = md.initial_dist(inst, pi)
        vv, _ = md.value_iteration(cc, px, s, gamma)
        jo = md.cost_of(vv, mu)
        th = md.best_threshold(cc, px, s, gamma, mu, thetas)
        oa = md.best_threshold(cc, px, s, gamma, mu, th0s, alphas)
        of = md.best_threshold(cc, px, s, gamma, mu, th0s_f, alphas_f)
        g = lambda j: 100 * (j - jo) / jo
        rows.append((name, s0, g(th[0]), g(oa[0]), g(of[0]), of[1], of[2]))
        if which == "e5":
            print("%s: s0=%.2f  TH %.2f  OA(first) %.2f  OA(fine) %.2f at theta0=%.2f alpha=%.3f" % (
                name, s0, rows[-1][2], rows[-1][3], rows[-1][4], rows[-1][5], rows[-1][6]))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    with open(os.path.join(here, "results", "oa_finegrid_%s.csv" % which), "w") as f:
        f.write("scenario,s0,gap_th,gap_oa_first,gap_oa_fine,theta0_fine,alpha_fine\n")
        for r in rows:
            f.write("%s,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f\n" % r)
    a = np.array([[r[2], r[3], r[4]] for r in rows])
    print("== %s: %d scenarios, gap to the optimum (%%)" % (which, len(rows)))
    for i, nm in enumerate(["TH", "OA first grid", "OA fine grid"]):
        print("%-14s mean %.2f  max %.2f  >2%%: %d  >5%%: %d" % (nm, a[:, i].mean(), a[:, i].max(), (a[:, i] > 2).sum(), (a[:, i] > 5).sum()))
