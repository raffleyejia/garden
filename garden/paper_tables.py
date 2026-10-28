"""All numbers of Section IV, recomputed from results/ (no clustering, no API call), and compared with the paper.
  Table I      dataset statistics
  Table II     EQ1   Louvain, SN-modularity, SemLocal, GARDEN (tag main)
  Table III    EQ2   SemLocal vs SemLocal-Desc
  Table IV     EQ3   structural trapping in the final SemLocal partitions, fixed by GARDEN
  Table V      EQ4-1 Correct dest. (post-hoc descriptions, results/desc_{ds}.jsonl) and Prec. (move statistics)
  Table VI     EQ4-2 Centroid-NL, Description-NL, GARDEN
  Table VII    EQ5   lambda sweep of GARDEN (tag lambda; lambda = 0.5 from tag main)
  text         EQ1/EQ3/EQ4/EQ5 numbers, footnote 2 (pass cap), small communities, Cost paragraph (tag cost)
Every reproduced value is printed next to the value reported in the paper. Timings depend on the machine and
are compared for information only.
Usage: python paper_tables.py [datasets]   ->  results/paper_tables.txt   (default: all four datasets)"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DS = ["cora", "citeseer", "wikics", "arxiv"]
ALL = list(DS)
NAME = {"cora": "Cora", "citeseer": "CiteSeer", "wikics": "WikiCS", "arxiv": "ogbn-arxiv"}
SEEDS = [0, 1, 2, 3, 4]
GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
NL = ["centroid-nl", "desc-nl", "garden"]
NL_LAB = {"centroid-nl": "Centroid-NL", "desc-nl": "Desc.-NL", "garden": "GARDEN"}

# ---------------------------------------------------------------- values reported in the paper (as printed)
P_T1 = {"cora": (2708, 5278, 7, 78), "citeseer": (3186, 4225, 6, 472), "wikics": (11701, 215603, 10, 356),
        "arxiv": (169343, 1157799, 40, 1)}
P_T2 = {  # metric -> method -> four cells
    "NMI": {"louvain": "0.381±.015 0.135±.016 0.397±.008 0.397±.003", "sn": "0.418±.015 0.202±.017 0.424±.011 0.406±.004",
            "semlocal": "0.505±.010 0.239±.010 0.461±.013 0.457±.004", "garden": "0.562±.015 0.418±.011 0.462±.006 0.478±.001"},
    "ARI": {"louvain": "0.286±.018 0.092±.011 0.360±.006 0.255±.008", "sn": "0.329±.016 0.127±.011 0.361±.010 0.260±.009",
            "semlocal": "0.459±.014 0.193±.024 0.410±.019 0.303±.020", "garden": "0.519±.028 0.425±.012 0.414±.008 0.291±.023"},
    "ACC": {"louvain": "0.517±.040 0.360±.028 0.508±.013 0.370±.010", "sn": "0.569±.038 0.402±.014 0.525±.011 0.376±.010",
            "semlocal": "0.680±.019 0.471±.013 0.571±.024 0.401±.015", "garden": "0.706±.020 0.651±.006 0.568±.005 0.396±.017"},
    "purity": {"louvain": "0.584±.025 0.407±.012 0.598±.007 0.502±.006", "sn": "0.605±.007 0.452±.020 0.603±.010 0.507±.006",
               "semlocal": "0.717±.007 0.511±.020 0.664±.014 0.523±.008", "garden": "0.754±.014 0.689±.013 0.667±.006 0.561±.004"},
    "Q": {"louvain": "0.766±.002 0.788±.001 0.645±.003 0.712±.002", "sn": "0.769±.002 0.789±.003 0.643±.002 0.711±.001",
          "semlocal": "0.740±.005 0.775±.013 0.615±.004 0.686±.002", "garden": "0.715±.002 0.750±.009 0.613±.004 0.655±.006"},
}
P_T3 = {"cora": "0.505 0.494 -0.011 (1)", "citeseer": "0.239 0.241 +0.002 (3)", "wikics": "0.461 0.435 -0.026 (0)",
        "arxiv": "0.457 0.430 -0.026 (0)"}
P_T4 = {"cora": "22.2 28.3 46.3 45.1", "citeseer": "45.6 48.9 73.3 54.2", "wikics": "10.3 33.6 19.6 32.9",
        "arxiv": "19.9 47.7 29.5 28.8"}
P_T5 = {"cora": "67.2 47.8 43.1 35.1 40.6", "citeseer": "68.8 53.6 51.5 44.1 56.2", "wikics": "50.4 30.4 29.7 20.1 20.3",
        "arxiv": "27.5 21.3 36.4 26.1 39.7"}
P_T6 = {
    "cora": {"centroid-nl": "10,778 337 64.0 0.556 0.708", "desc-nl": "21,647 247 62.6 0.554 0.713", "garden": "5,292 220 62.0 0.562 0.715"},
    "citeseer": {"centroid-nl": "22,965 576 62.3 0.404 0.757", "desc-nl": "38,444 453 66.6 0.402 0.747", "garden": "12,137 439 71.2 0.418 0.750"},
    "wikics": {"centroid-nl": "49,644 2,143 40.6 0.455 0.611", "desc-nl": "128,551 1,126 33.7 0.463 0.612", "garden": "19,857 881 38.0 0.462 0.613"},
    "arxiv": {"centroid-nl": "1,978,914 57,235 40.0 0.482 0.648", "desc-nl": "4,998,081 41,683 40.1 0.482 0.650",
              "garden": "808,412 33,025 42.0 0.478 0.655"},
}
P_T7 = {0.0: "0.378 0.767 0.141 0.789 0.394 0.644 0.397 0.712", 0.1: "0.445 0.768 0.205 0.793 0.449 0.643 0.423 0.707",
        0.3: "0.528 0.753 0.244 0.783 0.466 0.629 0.476 0.686", 0.5: "0.562 0.715 0.418 0.750 0.462 0.613 0.478 0.655",
        0.7: "0.522 0.657 0.470 0.698 0.451 0.573 0.481 0.606", 0.9: "0.485 0.600 0.440 0.628 0.433 0.445 0.466 0.552",
        1.0: "0.454 0.549 0.433 0.589 0.417 0.399 0.460 0.498"}

OUT = []
CHECKS = []          # (label, reproduced, paper, exact?)


def out(s=""):
    OUT.append(s)


def check(label, got, paper, exact=True):
    CHECKS.append((label, got, paper, exact))


def pm(v):
    return f"{v.mean():.3f}±.{round(v.std() * 1000):03d}"


def sub(cells, width):
    """paper cells of the datasets in DS (when a subset of datasets is evaluated)"""
    c = cells.split()
    return " ".join(" ".join(c[width * ALL.index(ds):width * (ALL.index(ds) + 1)]) for ds in DS)


def tex(s):
    return "$" + s.replace("±", "{\\pm}") + "$"


# ---------------------------------------------------------------- results
def load_rows():
    R = defaultdict(dict)                 # (ds, method, tag, lam) -> {seed: row}; the last row of a run wins
    for ds in DS:
        p = RES / f"{ds}.jsonl"
        if p.exists():
            for r in map(json.loads, open(p)):
                R[(ds, r["method"], r["tag"], r["lam"])][r["seed"]] = r
    return R


ROWS = None


def runs(ds, method, tag="main", lam="default"):
    if lam == "default":
        lam = None if method in ("louvain", "sn") else 0.5
    return ROWS.get((ds, method, tag, lam), {})


def col(ds, method, key, tag="main", lam="default"):
    R = runs(ds, method, tag, lam)
    return np.array([R[s][key] for s in SEEDS if s in R], dtype=float)


def have(ds, method, tag="main", lam="default"):
    return sorted(runs(ds, method, tag, lam)) == SEEDS


def pred(ds, method, seed, tag="main", lam="default"):
    if lam == "default":
        lam = None if method in ("louvain", "sn") else 0.5
    return np.load(RES / "preds" / f"{ds}_{method}_{lam}_{seed}_{tag}.npy")


# ---------------------------------------------------------------- analyses
def centroid_preferred(E, comm):
    K = int(comm.max()) + 1
    C = np.zeros((K, E.shape[1])); np.add.at(C, comm, E.astype(np.float64))
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    return (E @ C.T).argmax(1)


def majority(y, comm):
    L = int(y.max()) + 1
    return np.array([np.bincount(y[comm == c], minlength=L).argmax() if (comm == c).any() else -1
                     for c in range(int(comm.max()) + 1)])


def trapped_mask(E, nbrs, comm):
    """Section III-A: the centroid-preferred community lies outside A(v) = own community + neighbour communities.
    Uses no ground-truth label."""
    pref = centroid_preferred(E, comm)
    return np.array([pref[v] != comm[v] and not (comm[nbrs[v]] == pref[v]).any() for v in range(len(comm))]), pref


def trapping(y, E, nbrs, before, after):
    """Table IV for one seed: before = SemLocal partition, after = GARDEN partition from the same C(0).
    A residual error is a node whose class differs from the majority class of its community."""
    trapped, _ = trapped_mask(E, nbrs, before)
    wrong = majority(y, before)[before] != y
    te = trapped & wrong
    fixed = majority(y, after)[after] == y
    return dict(trapped=trapped.mean(), errors=wrong.mean(), trapped_of_err=te.sum() / max(wrong.sum(), 1),
                fixed=fixed[te].mean() if te.any() else float("nan"))


def correct_dest(y, E, nbrs, comm, texts, encode):
    """Table V 'Correct dest.' for one seed: structurally trapped residual errors of a SemLocal partition, split by
    whether the nearest description (over all described communities) is the centroid-preferred community."""
    trapped, pref = trapped_mask(E, nbrs, comm)
    maj = majority(y, comm)
    te = trapped & (maj[comm] != y)
    ok = maj[pref] == y
    K = int(comm.max()) + 1
    Z = np.zeros((K, E.shape[1]), dtype=np.float32); has = np.zeros(K, bool)
    cids = sorted(texts)
    for c, z in zip(cids, encode([texts[c] for c in cids])):
        Z[c] = z; has[c] = True
    S = E @ Z.T; S[:, ~has] = -np.inf
    agree = S.argmax(1) == pref
    a, d = te & agree, te & ~agree
    return a.sum(), (a & ok).sum(), d.sum(), (d & ok).sum()


# ---------------------------------------------------------------- tables
def table1(data):
    import networkx as nx
    out("## Table I"); out("```")
    for ds in DS:
        d = data[ds]
        G = nx.Graph(); G.add_nodes_from(range(d["n"])); G.add_edges_from(map(tuple, d["edges"]))
        got = (d["n"], len(d["edges"]), len(d["label_names"]), nx.number_connected_components(G))
        out(f"{NAME[ds]} & ${got[0]:,}$ & ${got[1]:,}$ & ${got[2]}$ & ${got[3]}$ \\\\")
        check(f"Table I {NAME[ds]}", " ".join(map(str, got)), " ".join(map(str, P_T1[ds])))
    out("```")


def table2():
    out("## Table II (EQ1)"); out("```")
    for met, lab in [("NMI", "NMI"), ("ARI", "ARI"), ("ACC", "ACC"), ("purity", "Purity"), ("Q", "Q_graph")]:
        out(f"% {lab}")
        for m, ml in [("louvain", "Louvain"), ("sn", "SN-mod."), ("semlocal", "SemLocal"), ("garden", "GARDEN")]:
            cells = [pm(col(ds, m, met)) if have(ds, m) else "--" for ds in DS]
            out(f"{ml} & " + " & ".join(tex(c) if c != "--" else c for c in cells) + " \\\\")
            check(f"Table II {lab} {ml}", " ".join(cells), sub(P_T2[met][m], 1))
    out("```")


def table3():
    out("## Table III (EQ2)"); out("```")
    for ds in DS:
        if not (have(ds, "semlocal") and have(ds, "semlocal-desc")):
            continue
        c, d = col(ds, "semlocal", "NMI"), col(ds, "semlocal-desc", "NMI")
        dl = (d - c).mean()
        got = f"{c.mean():.3f} {d.mean():.3f} {dl:+.3f} ({int(((d - c) > 0).sum())})".replace("+-", "-")
        out(f"{NAME[ds]} & ${c.mean():.3f}$ & ${d.mean():.3f}$ & ${dl:+.3f}$ (${int(((d - c) > 0).sum())}$) \\\\".replace("$-", "$-"))
        check(f"Table III {NAME[ds]}", got, P_T3[ds])
    out("```")


def table4(data, E_, NB):
    out("## Table IV (EQ3)"); out("```")
    sd = {}
    for ds in DS:
        y = np.asarray(data[ds]["y"])
        rs = [trapping(y, E_[ds], NB[ds], pred(ds, "semlocal", s), pred(ds, "garden", s)) for s in SEEDS]
        m = {k: 100 * np.mean([r[k] for r in rs]) for k in rs[0]}
        sd[ds] = {k: 100 * np.std([r[k] for r in rs]) for k in rs[0]}
        got = f"{m['trapped']:.1f} {m['errors']:.1f} {m['trapped_of_err']:.1f} {m['fixed']:.1f}"
        out(f"{NAME[ds]} & " + " & ".join(f"${x}\\%$" for x in got.split()) + " \\\\")
        check(f"Table IV {NAME[ds]}", got, P_T4[ds])
    out("```")
    tr = max((sd[ds][k], ds) for ds in DS for k in ("trapped", "trapped_of_err"))   # Trapped, Trapped err.
    fx = max((sd[ds]["fixed"], ds) for ds in DS)
    out(f"- std over seeds: trapping rates at most {tr[0]:.1f}% ({NAME[tr[1]]}), fixed rate at most {fx[0]:.1f}% ({NAME[fx[1]]})")
    check("EQ3 std of trapping rates", f"{tr[0]:.1f} {NAME[tr[1]]}", "1.6 CiteSeer")
    check("EQ3 std of fixed rate", f"{fx[0]:.1f} {NAME[fx[1]]}", "4.8 WikiCS")


def prec_match(ds, m):
    R = runs(ds, m)
    mv = [R[s]["moves"] for s in SEEDS]
    prec = 100 * np.mean([x["proposals_correct"] / max(x["proposals_nonlocal"], 1) for x in mv])
    match = 100 * np.mean([x["moves_match"] / max(x["moves_nonlocal"], 1) for x in mv])
    return dict(prop=np.mean([x["proposals"] for x in mv]), moves=np.mean([x["moves_nonlocal"] for x in mv]),
                prec=prec, match=match, nmi=col(ds, m, "NMI").mean(), q=col(ds, m, "Q").mean())


def table5_6(data, E_, NB):
    from data import encode
    V = {(ds, m): prec_match(ds, m) for ds in DS for m in NL if have(ds, m)}
    out("## Table V (EQ4-1)"); out("```")
    for ds in DS:
        y = np.asarray(data[ds]["y"]); desc = {}
        p = RES / f"desc_{ds}.jsonl"
        if p.exists():
            for r in map(json.loads, open(p)):
                if r["method"] == "semlocal" and r["tag"] == "main":
                    desc[r["seed"]] = {int(k): v for k, v in r["descriptions"].items()}
        if sorted(desc) != SEEDS:
            out(f"% {NAME[ds]}: descriptions missing (run describe.py)"); continue
        t = np.zeros(4)
        for s in SEEDS:
            t += correct_dest(y, E_[ds], NB[ds], pred(ds, "semlocal", s), desc[s], encode)
        A, D = 100 * t[1] / max(t[0], 1), 100 * t[3] / max(t[2], 1)
        cells = [f"{A:.1f}", f"{D:.1f}"] + [f"{V[(ds, m)]['prec']:.1f}" if (ds, m) in V else "--" for m in NL]
        out(f"{NAME[ds]} & " + " & ".join(f"${c}$" for c in cells) + " \\\\")
        check(f"Table V {NAME[ds]}", " ".join(cells), P_T5[ds])
    out("```")
    out("## Table VI (EQ4-2)"); out("```")
    for ds in DS:
        for i, m in enumerate(NL):
            if (ds, m) not in V:
                continue
            v = V[(ds, m)]
            got = f"{v['prop']:,.0f} {v['moves']:,.0f} {v['match']:.1f} {v['nmi']:.3f} {v['q']:.3f}"
            out(f"{NAME[ds] if i == 0 else ''} & {NL_LAB[m]} & " + " & ".join(f"${c}$" for c in got.split()) + " \\\\")
            check(f"Table VI {NAME[ds]} {NL_LAB[m]}", got, P_T6[ds][m])
    out("```")
    if all((ds, m) in V for ds in DS for m in NL):
        rc = [100 * V[(ds, "garden")]["prop"] / V[(ds, "centroid-nl")]["prop"] for ds in DS]
        rd = [100 * V[(ds, "garden")]["prop"] / V[(ds, "desc-nl")]["prop"] for ds in DS]
        out(f"- GARDEN proposals as % of Centroid-NL: {', '.join(f'{x:.1f}' for x in rc)}; of Desc.-NL: {', '.join(f'{x:.1f}' for x in rd)}")
        check("EQ4-2 proposals vs Centroid-NL", f"{min(rc):.0f}-{max(rc):.0f}%", "40-53%")
        check("EQ4-2 proposals vs Desc.-NL", f"{min(rd):.0f}-{max(rd):.0f}%", "15-32%")
        fewest = [NAME[ds] for ds in DS if V[(ds, "garden")]["moves"] == min(V[(ds, m)]["moves"] for m in NL)]
        check("EQ4-2 fewest non-local moves", ", ".join(fewest), "Cora, CiteSeer, WikiCS, ogbn-arxiv")
        hm = [NAME[ds] for ds in DS if round(V[(ds, "garden")]["match"], 1) >= max(round(V[(ds, m)]["match"], 1) for m in NL)]
        check("EQ4-2 highest match rate", ", ".join(hm), "CiteSeer, ogbn-arxiv")
        hq = [NAME[ds] for ds in DS if round(V[(ds, "garden")]["q"], 3) >= max(round(V[(ds, m)]["q"], 3) for m in NL)]
        check("EQ4-2 highest mean Q_graph", ", ".join(hq), "Cora, WikiCS, ogbn-arxiv")
        pd_ = [NAME[ds] for ds in DS if round(V[(ds, "garden")]["prec"], 1) > round(V[(ds, "desc-nl")]["prec"], 1)]
        pc_ = [NAME[ds] for ds in DS if round(V[(ds, "garden")]["prec"], 1) > round(V[(ds, "centroid-nl")]["prec"], 1)]
        check("EQ4-1 Prec. GARDEN > Desc.-NL", ", ".join(pd_), "Cora, CiteSeer, WikiCS, ogbn-arxiv")
        check("EQ4-1 Prec. GARDEN > Centroid-NL", ", ".join(pc_), "CiteSeer, ogbn-arxiv")


def table7():
    T = {}
    for ds in DS:
        for lam in GRID:
            tag = "main" if lam == 0.5 else "lambda"
            if have(ds, "garden", tag, lam):
                T[(ds, lam)] = (col(ds, "garden", "NMI", tag, lam).mean(), col(ds, "garden", "Q", tag, lam).mean())
    out("## Table VII (EQ5, bold = column maximum)"); out("```")
    for lam in GRID:
        if not all((ds, lam) in T for ds in DS):
            out(f"% lambda = {lam}: runs missing"); continue
        cells, plain = [], []
        for ds in DS:
            for k in (0, 1):
                s = f"{T[(ds, lam)][k]:.3f}"
                best = max(f"{T[(ds, l)][k]:.3f}" for l in GRID if (ds, l) in T)
                cells.append(f"$\\mathbf{{{s}}}$" if s == best else f"${s}$"); plain.append(s)
        out(f"${lam:.1f}$ & " + " & ".join(cells) + " \\\\")
        check(f"Table VII lambda = {lam}", " ".join(plain), sub(P_T7[lam], 2))
    out("```")
    if len(T) == len(DS) * len(GRID):
        best = {ds: max(T[(ds, l)][0] for l in GRID) for ds in DS}
        low0 = all(T[(ds, 0.0)][0] == min(T[(ds, l)][0] for l in GRID) for ds in DS)
        peak = sorted({max(GRID, key=lambda l: T[(ds, l)][0]) for ds in DS})
        loss = {lam: np.mean([best[ds] - T[(ds, lam)][0] for ds in DS]) for lam in GRID}
        dq = [T[(ds, 0.5)][1] - T[(ds, 0.7)][1] for ds in DS]
        out(f"- mean NMI loss to the best lambda: " + ", ".join(f"{l}: {loss[l]:.4f}" for l in GRID))
        check("EQ5 NMI lowest at lambda = 0", str(low0), "True")
        check("EQ5 NMI peak lambda range", f"{min(peak)}-{max(peak)}", "0.3-0.7")
        check("EQ5 smallest mean NMI loss", str(min(GRID, key=lambda l: loss[l])), "0.7")
        check("EQ5 Q_graph drop 0.5 -> 0.7", f"{min(dq):.2f}-{max(dq):.2f}", "0.04-0.06")


def text_numbers():
    out("## Text numbers")
    w = {NAME[ds]: int((col(ds, "garden", "NMI") > col(ds, "semlocal", "NMI")).sum()) for ds in DS
         if have(ds, "garden") and have(ds, "semlocal")}
    out(f"- EQ1 GARDEN > SemLocal in NMI (seeds of 5): {w}")
    check("EQ1 paired wins GARDEN vs SemLocal", " ".join(f"{k} {v}" for k, v in w.items()),
          "Cora 5 CiteSeer 5 WikiCS 3 ogbn-arxiv 5")
    caps = sum(runs(ds, "garden")[s]["moves"]["cap_hits"] for ds in DS if have(ds, "garden") for s in SEEDS)
    calls = sum(len(runs(ds, "garden")[s]["moves"]["passes"]) for ds in DS if have(ds, "garden") for s in SEEDS)
    out(f"- footnote 2: GARDEN LocalMove calls that used all 20 passes: {caps} of {calls}")
    check("footnote 2 pass cap reached by GARDEN", str(caps), "0")
    out("- communities below n_min = 5 nodes in the first GARDEN iteration (per seed: at C(0) -> emptied by moves -> left after merge):")
    for ds in DS:
        if have(ds, "garden"):
            f = [runs(ds, "garden")[s]["first_iter"] for s in SEEDS]
            out(f"  {NAME[ds]}: " + ", ".join(f"{x['small_init']}->{x['emptied_by_moves']}->{x['small_after_merge']}" for x in f))

    out("- EQ5 document selection (mean NMI):")
    gaps = []
    for ds in ["cora", "citeseer"]:
        m = {t: col(ds, "garden", "NMI", t).mean() for t in ("main", "ev-centroid", "ev-random") if have(ds, "garden", t)}
        if len(m) == 3:
            gaps.append(max(m.values()) - min(m.values()))
            out(f"  {NAME[ds]}: graph-aware {m['main']:.4f}, centroid-nearest {m['ev-centroid']:.4f}, random {m['ev-random']:.4f}")
    if gaps:
        out(f"  largest gap {max(gaps):.4f}")
        check("EQ5 document selection: largest NMI gap < 0.005", str(max(gaps) < 0.005), "True")
    out("- EQ5 merge score with recomputed centroids, minus the fixed-prototype default (mean over seeds, wins):")
    for ds in ["cora", "citeseer", "wikics"]:
        if have(ds, "garden", "merge-exact"):
            dn = col(ds, "garden", "NMI", "merge-exact") - col(ds, "garden", "NMI")
            do = col(ds, "garden", "obj_cent", "merge-exact") - col(ds, "garden", "obj_cent")
            out(f"  {NAME[ds]}: NMI {dn.mean():+.4f} ({int((dn > 0).sum())}/5), objective {do.mean():+.4f} ({int((do > 0).sum())}/5)")


def cost():
    out("## Cost (tag cost; timings depend on the machine)")
    env = RES / "environment.txt"
    if env.exists():
        out("```"); out(env.read_text().strip()); out("```")
    lat = {}
    p = RES / "latency_bench.jsonl"
    if p.exists():
        for r in map(json.loads, open(p)):
            lat[(r["dataset"], r["seed"])] = r
    fmt = lambda t: f"{t:.0f} s" if t < 120 else f"{t / 60:.1f} min"
    sl, ga, calls, llm_s = [], [], [], []
    for ds in DS:
        if not (have(ds, "semlocal", "cost") and have(ds, "garden", "cost")):
            out(f"- {NAME[ds]}: cost runs missing"); continue
        a, b = col(ds, "semlocal", "time", "cost"), col(ds, "garden", "time", "cost")
        c = col(ds, "garden", "llm_calls", "cost")
        w = [lat[(ds, s)]["llm_wall"] for s in SEEDS if (ds, s) in lat]
        sl.append(fmt(a.mean())); ga.append(fmt(b.mean() - a.mean())); calls.append(f"{c.mean():.0f}")
        llm_s.append(f"{np.mean(w):.0f} s" if w else "--")
        out(f"- {NAME[ds]}: SemLocal {a.mean():.1f} s, GARDEN {b.mean():.1f} s (+{b.mean() - a.mean():.1f} s), "
            f"{c.mean():.0f} language-model calls, language-model wall time {np.mean(w) if w else float('nan'):.1f} s")
    if len(sl) == 4:
        check("Cost SemLocal time", ", ".join(sl), "1 s, 10 s, 39 s, 3.9 min", exact=False)
        check("Cost GARDEN computation added", ", ".join(ga), "a few seconds (first three), 2.3 min", exact=False)
        check("Cost language-model calls", ", ".join(calls), "50, 88, 39, 291")
        check("Cost language-model time", ", ".join(llm_s), "14 s, 24 s, 13 s, 62 s", exact=False)


def main():
    global ROWS, DS
    import sys
    DS = [d for d in DS if d in sys.argv[1:]] or DS
    from data import load, node_embeddings, adjacency
    ROWS = load_rows()
    data = {ds: load(ds) for ds in DS}
    E_ = {ds: node_embeddings(data[ds]) for ds in DS}
    NB = {ds: adjacency(data[ds])[0] for ds in DS}
    out("# Section IV recomputed from results/"); out()
    table1(data); table2(); table3(); table4(data, E_, NB); table5_6(data, E_, NB); table7(); text_numbers(); cost()
    out(); out("## Comparison with the paper"); out()
    out("| item | reproduced | paper | |"); out("|---|---|---|---|")
    n_ok = n_ex = 0
    for lab, got, paper, exact in CHECKS:
        same = got.replace("+", "") == paper.replace("+", "")
        if exact:
            n_ex += 1; n_ok += same
        out(f"| {lab} | {got} | {paper} | {('same' if same else 'DIFFERENT') if exact else 'timing (info)'} |")
    out(); out(f"{n_ok} / {n_ex} reproduced values are identical to the paper.")
    txt = "\n".join(OUT) + "\n"
    (RES / "paper_tables.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
