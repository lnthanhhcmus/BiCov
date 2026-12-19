"""Analysis of the two human studies of the BiCoV revision (Sections 4.4.7 and 4.4.11).

Usage:
    python human_studies_analysis.py <round1_folder> <output_folder>

<round1_folder> must contain
    human_eval/caption da cham/{1,2,3}/phieu_cham_caption_nguoi_1.xlsx      three caption rating sheets
    human_eval/_khoa_khong_gui_nguoi_cham/khoa_AB.csv                        which system is caption A / B
    triple_eval/triple da cham/{1,2}/phieu_cham_triple_{MSVD,MSRVTT}_nguoi_1.xlsx
    triple_eval/llm_judge_labels_499.csv                                     labels of the model judge
Needs openpyxl, pandas, numpy, scipy.
"""
import sys, os, json, itertools, collections
import numpy as np, pandas as pd, openpyxl
from scipy import stats

base, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)


def read_sheet(path):
    ws = openpyxl.load_workbook(path)["Cham"]
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df[df.iloc[:, 0].astype(str) != "VÍ DỤ"].reset_index(drop=True)   # drop the worked example row


def krippendorff(units, metric):
    vals = sorted({v for u in units for v in u}); idx = {v: i for i, v in enumerate(vals)}; q = len(vals); o = np.zeros((q, q))
    for u in units:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[u[a]], idx[u[b]]] += 1 / (m - 1)
    nc = o.sum(1); n = nc.sum(); d2 = np.zeros((q, q))
    for c in range(q):
        for k in range(q):
            if metric == "nominal": d2[c, k] = float(c != k)
            else:
                lo, hi = min(c, k), max(c, k); d2[c, k] = (nc[lo:hi + 1].sum() - (nc[c] + nc[k]) / 2) ** 2   # ordinal
    return 1 - ((o * d2).sum() / n) / ((np.outer(nc, nc) * d2).sum() / (n * (n - 1)))


def cohen(a, b):
    a = np.array(a, dtype=object); b = np.array(b, dtype=object); cats = sorted(set(a) | set(b), key=str)
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# ---------------------------------------------------------------- captions (Section 4.4.11)
key = pd.read_csv(f"{base}/human_eval/_khoa_khong_gui_nguoi_cham/khoa_AB.csv")
N = len(key); ident = key.identical.values.astype(bool); diff = ~ident
ad = {s: np.zeros((3, N)) for s in ("cxn3", "nokg")}; fl = {s: np.zeros((3, N)) for s in ("cxn3", "nokg")}
pref = np.empty((3, N), dtype=object)
for k in (1, 2, 3):
    d = read_sheet(f"{base}/human_eval/caption da cham/{k}/phieu_cham_caption_nguoi_1.xlsx")
    d.columns = ["stt", "video", "A", "B", "aA", "fA", "aB", "fB", "pref", "note"]
    assert (d.stt.astype(int).values == key.stt.values).all()
    for i in range(N):
        a_sys = key.A[i].split("_")[0]; b_sys = key.B[i].split("_")[0]
        aA, fA = float(d.aA[i]), float(d.fA[i])
        if ident[i]: aB, fB, p = aA, fA, "tie"          # identical captions were rated once
        else:
            aB, fB = float(d.aB[i]), float(d.fB[i]); p = {"A": a_sys, "B": b_sys, "=": "tie"}[str(d.pref[i]).strip()]
        ad[a_sys][k - 1, i] = aA; fl[a_sys][k - 1, i] = fA; ad[b_sys][k - 1, i] = aB; fl[b_sys][k - 1, i] = fB; pref[k - 1, i] = p
rng = np.random.default_rng(20261219)


def boot_ci(x, B=10000):
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1); return np.percentile(m, [2.5, 97.5])


S = {}
print("CAPTIONS: %d videos, %d with identical captions, %d with different captions" % (N, ident.sum(), diff.sum()))
for name, M in (("adequacy", ad), ("fluency", fl)):
    for lab, mask in (("all", np.ones(N, bool)), ("different", diff)):
        c = M["cxn3"][:, mask]; n = M["nokg"][:, mask]; dlt = c.mean(0) - n.mean(0); lo, hi = boot_ci(dlt)
        print(f"  {name:9s} {lab:9s}: final model {c.mean():.2f}, without graph {n.mean():.2f}, difference {dlt.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        S[f"{name}_{lab}"] = dict(final=float(c.mean()), without_graph=float(n.mean()), difference=float(dlt.mean()), ci_low=float(lo), ci_high=float(hi))
    d44 = M["cxn3"][:, diff].mean(0) - M["nokg"][:, diff].mean(0); w = stats.wilcoxon(d44[d44 != 0])
    print(f"  {name}: Wilcoxon signed-rank p = {w.pvalue:.2f}"); S[f"{name}_wilcoxon_p"] = float(w.pvalue)
P = pref[:, diff]; votes = collections.Counter(P.ravel()); maj = []
for j in range(P.shape[1]):
    top, cnt = collections.Counter(P[:, j]).most_common(1)[0]; maj.append(top if cnt >= 2 else "none")
mc = collections.Counter(maj); sign_p = stats.binomtest(mc["cxn3"], mc["cxn3"] + mc["nokg"], 0.5).pvalue
print("  votes:", dict(votes), "| majority:", dict(mc), "| sign test p = %.2f" % sign_p)
S["votes"] = dict(votes); S["majority"] = dict(mc); S["sign_test_p"] = float(sign_p)
ad_u, fl_u = [], []
for i in range(N):
    ad_u.append([ad["cxn3"][k, i] for k in range(3)]); fl_u.append([fl["cxn3"][k, i] for k in range(3)])
    if diff[i]:
        ad_u.append([ad["nokg"][k, i] for k in range(3)]); fl_u.append([fl["nokg"][k, i] for k in range(3)])
for nm, U in (("adequacy", ad_u), ("fluency", fl_u)):
    A = np.array(U); pairs = ((0, 1), (0, 2), (1, 2))
    within1 = np.mean([(abs(A[:, a] - A[:, b]) <= 1).mean() for a, b in pairs]); alpha = krippendorff(U, "ordinal")
    print(f"  {nm}: Krippendorff alpha (ordinal) {alpha:.2f}, rating pairs within one point {100 * within1:.0f}%, share of ratings equal to 5: {100 * (A == 5).mean():.0f}%")
    S[f"{nm}_alpha"] = float(alpha); S[f"{nm}_within_one"] = float(within1)
PU = [list(P[:, j]) for j in range(P.shape[1])]; cats = ["cxn3", "nokg", "tie"]
Mx = np.array([[u.count(c) for c in cats] for u in PU]); Pi = ((Mx ** 2).sum(1) - 3) / 6; pj = Mx.sum(0) / Mx.sum()
fleiss = (Pi.mean() - (pj ** 2).sum()) / (1 - (pj ** 2).sum())
print(f"  preference: Fleiss kappa {fleiss:.2f}"); S["preference_fleiss_kappa"] = float(fleiss)
rows = []
for i in range(N):
    r = dict(stt=int(key.stt[i]), video=key.video[i], identical=bool(ident[i]))
    for k in range(3):
        r[f"adequacy_final_r{k+1}"] = ad["cxn3"][k, i]; r[f"adequacy_nograph_r{k+1}"] = ad["nokg"][k, i]
        r[f"fluency_final_r{k+1}"] = fl["cxn3"][k, i]; r[f"fluency_nograph_r{k+1}"] = fl["nokg"][k, i]
        r[f"preference_r{k+1}"] = {"cxn3": "final", "nokg": "nograph", "tie": "tie"}[pref[k, i]]
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{out_dir}/caption_human_eval_per_video.csv", index=False)

# ---------------------------------------------------------------- triples (Section 4.4.7)
J = pd.read_csv(f"{base}/triple_eval/llm_judge_labels_499.csv").set_index("gid"); T = {}; allrows = []
print("TRIPLES")
for ds in ("MSVD", "MSRVTT"):
    d = [read_sheet(f"{base}/triple_eval/triple da cham/{k}/phieu_cham_triple_{ds}_nguoi_1.xlsx") for k in (1, 2)]
    cols = ["gid", "ds", "video", "cap", "s", "r", "o", "ok", "err"] + (["vid"] if ds == "MSVD" else []) + ["note"]
    for x in d: x.columns = cols
    gids = d[0].gid.astype(int).values; assert (gids == d[1].gid.astype(int).values).all()
    judge = (J.loc[gids].judge.astype(str).values == "1").astype(int); a1 = d[0].ok.astype(int).values; a2 = d[1].ok.astype(int).values
    print(f"  {ds}: accepted by annotator 1 / annotator 2 / model judge: {a1.sum()} / {a2.sum()} / {judge.sum()} of {len(gids)}; agreement 1-2 {int((a1 == a2).sum())}, 1-judge {int((a1 == judge).sum())}, 2-judge {int((a2 == judge).sum())}")
    T[ds] = dict(n=len(gids), annotator1=int(a1.sum()), annotator2=int(a2.sum()), judge=int(judge.sum()), agree_1_2=int((a1 == a2).sum()), agree_1_judge=int((a1 == judge).sum()), agree_2_judge=int((a2 == judge).sum()))
    v1 = v2 = None
    if ds == "MSVD":
        v1 = d[0].vid.astype(str).str.strip().values; v2 = d[1].vid.astype(str).str.strip().values; both = (v1 != "?") & (v2 != "?")
        T["MSVD_video"] = dict(annotator1=dict(collections.Counter(v1)), annotator2=dict(collections.Counter(v2)), decided_by_both=int(both.sum()), agree=int((v1[both] == v2[both]).sum()),
                               kappa=float(cohen(v1[both], v2[both])), wrong_for_both=int(((v1 == "0") & (v2 == "0")).sum()), wrong_for_at_least_one=int(((v1 == "0") | (v2 == "0")).sum()))
        print("  MSVD, correct with respect to the video:", T["MSVD_video"])
    for i, g in enumerate(gids):
        r = dict(gid=int(g), dataset=ds, subject=d[0].s[i], relation=d[0].r[i], object=d[0].o[i], llm_judge=J.loc[g].judge, annotator1_caption=int(a1[i]), annotator1_error=d[0].err[i] or "", annotator2_caption=int(a2[i]), annotator2_error=d[1].err[i] or "")
        if ds == "MSVD": r["annotator1_video"] = v1[i]; r["annotator2_video"] = v2[i]
        allrows.append(r)
R = pd.DataFrame(allrows); jo = (R.llm_judge.astype(str) == "1").astype(int).values
T["pooled"] = dict(annotator1=int(R.annotator1_caption.sum()), annotator2=int(R.annotator2_caption.sum()), judge=int(jo.sum()), agree_1_2=int((R.annotator1_caption == R.annotator2_caption).sum()),
                   kappa_1_2=float(cohen(R.annotator1_caption.values, R.annotator2_caption.values)), accepted_by_all_three=int(((R.annotator1_caption == 1) & (R.annotator2_caption == 1) & (jo == 1)).sum()))
print("  pooled:", T["pooled"])
R.to_csv(f"{out_dir}/triple_human_check_100.csv", index=False)
json.dump(dict(captions=S, triples=T), open(f"{out_dir}/human_studies_summary.json", "w"), indent=1, default=str)
