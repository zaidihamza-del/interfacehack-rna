"""
Step 2 of Path A: does the thermodynamic ensemble explain binding?

Three models on the strict split (whole design families held out), then two
analyses that decide the hypothesis.

Run:  python run_path_a.py | tee results_path_a.txt     (~30 s)
Needs: interactions.csv, vienna_feats.csv
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

d = pd.read_csv("interactions.csv"); d["y"] = d.rscore.clip(-20, 50)
y  = d.y.values
yb = (d.rscore.values > 3.5).astype(int)      # the published binder threshold
g  = d.design_class.values                    # the strict split

# ---------- features ----------
def base_feats(r):
    f = {}
    for k in (1, 2, 3):
        for i in range(len(r.aptamer_rna) - k + 1):
            m = 'k_' + r.aptamer_rna[i:i+k]; f[m] = f.get(m, 0) + 1
    s = r.structure
    f['paired'] = s.count('(') * 2; f['unpaired'] = s.count('.')
    runs = [len(x) for x in s.replace('(', ' ').replace(')', ' ').split() if x]
    f['longest_unpaired_run'] = max(runs) if runs else 0; f['n_unpaired_runs'] = len(runs)
    return f

def struct_feats(r):
    s, q = r.structure, r.aptamer_rna; f = {}
    fo, lcl = s.find('('), s.rfind(')')
    lo = s.rfind('(', 0, s.find(')')); lc = s.find(')', lo); loop = q[lo+1:lc]
    f['loop_len'] = len(loop)
    for n in 'ACGU': f['loop_' + n] = loop.count(n)
    if loop: f['loopfirst_' + loop[0]] = 1; f['looplast_' + loop[-1]] = 1
    f['closing_' + q[lo] + q[lc]] = 1
    left = s[fo:lo+1].split('.')
    f['upper_stem'] = len(left[-1]); f['lower_stem'] = len(left[0]) if len(left) > 1 else 0
    f['n_segments'] = len(left)
    f['bulge5'] = s[fo:lo+1].count('.'); f['bulge3'] = s[lc:lcl+1].count('.')
    f['overhang5'] = fo; f['overhang3'] = len(s) - 1 - lcl
    b = s[fo:lo+1].find('.')
    if b >= 0: f['bulgenuc_' + q[fo+b]] = 1
    return f

def pos_feats(r):
    """Base identities indexed relative to the loop, so hairpins of different lengths align."""
    s, q, f = r.structure, r.aptamer_rna, {}
    lo = s.rfind('(', 0, s.find(')')); lc = s.find(')', lo); loop = q[lo+1:lc]
    for i, nt in enumerate(loop[:8]):        f[f'loop{i}_{nt}'] = 1
    for j, nt in enumerate(loop[::-1][:4]):  f[f'loopr{j}_{nt}'] = 1
    for k in range(8):
        i5 = lo - k
        if i5 >= 0: f[f'u5_{k}_{q[i5]}'] = 1; f[f'u5_{k}_pair'] = int(s[i5] == '(')
        i3 = lc + k
        if i3 < len(q): f[f'u3_{k}_{q[i3]}'] = 1; f[f'u3_{k}_pair'] = int(s[i3] == ')')
    return f

B = pd.DataFrame([base_feats(r)   for r in d.itertuples()]).fillna(0)
F = pd.DataFrame([struct_feats(r) for r in d.itertuples()]).fillna(0)
P = pd.DataFrame([pos_feats(r)    for r in d.itertuples()]).fillna(0)
for c in ['mfe', 'site_length', 'edit_dist_pp7', 'edit_dist_ms2', 'edit_dist_qb']:
    B[c] = d[c].values
for p in ['PP7', 'MS2', 'Qb']:
    B['rbp_' + p] = (d.rbp == p).astype(int).values

# published recognition rules, no threshold fitted on this data
tot = F.bulge5 + F.bulge3
paired = d.apply(lambda r: ''.join(a for a, c in zip(r.aptamer_rna, r.structure) if c in '()'), axis=1)
rule = pd.Series(0.0, index=d.index)
m = d.rbp == 'MS2'; rule[m] = ((tot > 0) & F.loop_len.isin([4, 5]))[m].astype(float)
m = d.rbp == 'PP7'; rule[m] = ((F.upper_stem >= 4) & F.loop_len.between(5, 8))[m].astype(float)
m = d.rbp == 'Qb';  rule[m] = ((~paired.str.contains('A')) & (tot > 0))[m].astype(float)   # exploratory

V  = pd.read_csv("vienna_feats.csv")
Vd = d[['aptamer_rna']].merge(V, on='aptamer_rna', how='left').drop(columns='aptamer_rna')

ed = ['edit_dist_pp7', 'edit_dist_ms2', 'edit_dist_qb']
km = [c for c in B.columns if c.startswith('k_')]
X_base = B.copy()                                                   # 1 generic baseline
X_bio  = B.drop(columns=ed + km).join(F).join(P).assign(rule=rule.values)   # 2 biology
X_vien = X_bio.join(Vd)                                             # 3 biology + ensemble

# ---------- evaluation ----------
def get_pred(Xm, groups):
    pr = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(Xm, y, groups):
        mo = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, verbose=-1).fit(Xm.iloc[tr], y[tr])
        pr[te] = mo.predict(Xm.iloc[te])
    return pr

by_cls = {c: np.where(g == c)[0] for c in np.unique(g)}
rng = np.random.RandomState(0)
def report(pred, label, nb=200):
    sp = spearmanr(pred, y)[0]
    bs = [spearmanr(pred[ii], y[ii])[0] for ii in
          (np.concatenate([by_cls[c] for c in rng.choice(list(by_cls), len(by_cls))]) for _ in range(nb))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    auc = {p: round(roc_auc_score(yb[d.rbp == p], pred[d.rbp == p]), 3) for p in ['PP7', 'MS2', 'Qb']}
    ap  = {p: round(average_precision_score(yb[d.rbp == p], pred[d.rbp == p]), 3) for p in ['PP7', 'MS2', 'Qb']}
    print(f"{label}\n  Spearman {sp:.3f} [{lo:.3f},{hi:.3f}]  AUROC {auc}  PR-AUC {ap}")
    return pred

print("=== held-out design families (strict split) ===")
print("binder base rates:", {p: round(yb[d.rbp == p].mean(), 3) for p in ['PP7', 'MS2', 'Qb']}, "\n")
p0 = report(get_pred(X_base, g), "1 generic baseline (k-mers + edit distances)")
p1 = report(get_pred(X_bio,  g), "2 biology (structure + position + published rule)")
p2 = report(get_pred(X_vien, g), "3 biology + ViennaRNA ensemble")

rng2 = np.random.RandomState(1); rows = []
for _ in range(300):
    ii = np.concatenate([by_cls[c] for c in rng2.choice(list(by_cls), len(by_cls))])
    rows.append({p: roc_auc_score(yb[k := ii[d.rbp.values[ii] == p]], p2[k])
                  - roc_auc_score(yb[k], p1[k]) for p in ['PP7', 'MS2', 'Qb']})
print("\nAUROC gain of adding the ensemble features (95% interval over design families):")
print(pd.DataFrame(rows).quantile([.025, .5, .975]).round(3))

# ---------- test 1: does P(motif folded) separate binders among right-shaped hairpins? ----------
print("\n=== among hairpins that satisfy the shape rule, do ensemble features call binders? ===")
for p in ['PP7', 'MS2']:
    mk = ((d.rbp == p) & (rule == 1)).values
    print(f"{p}: n={mk.sum()}, binder rate {yb[mk].mean():.3f}")
    for col in ['p_closepair', 'ctx_p_closepair', 'p_mfe_struct', 'dp_dT', 'ctx_atg_open', 'ens_div']:
        v = Vd[col].values[mk]; ok = ~np.isnan(v)
        print(f"   {col:16s} AUROC {roc_auc_score(yb[mk][ok], v[ok]):.3f}")

# ---------- test 2: are the ensemble features tracking non-binding variance? ----------
print("\n=== Spearman with rscore: all rows vs non-binders only ===")
print(f"{'feature':18s} {'all':>8s} {'non-binders':>13s}")
nbm = (yb == 0)
for c in Vd.columns:
    v = Vd[c].values; ok = ~np.isnan(v); k = ok & nbm
    print(f"{c:18s} {spearmanr(v[ok], y[ok])[0]:8.3f} {spearmanr(v[k], y[k])[0]:13.3f}")

# ---------- test 3: same fold, different loop sequence ----------
print("\n=== MS2, 4-nt loops: identical structure, identical P(fold), different binder rate ===")
loops = [r.aptamer_rna[(lo := r.structure.rfind('(', 0, r.structure.find(')'))) + 1:
                        r.structure.find(')', lo)] for r in d.itertuples()]
t = pd.DataFrame({'loop': loops, 'struct': d.structure, 'binder': yb,
                  'p_fold': Vd.p_closepair.values, 'rbp': d.rbp})
t = t[(t.rbp == 'MS2') & (t.loop.str.len() == 4)]
top = t.groupby('loop').agg(binder_rate=('binder', 'mean'), n=('binder', 'size'),
                            p_fold=('p_fold', 'mean'),
                            main_structure=('struct', lambda x: x.mode().iat[0]))
print(top[top.n >= 15].sort_values('binder_rate', ascending=False).head(8).round(3))
