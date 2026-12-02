"""
Step 1 of Path A: thermodynamic-ensemble features from ViennaRNA.

Why: the dataset gives ONE MFE structure per hairpin, as if every molecule adopted
exactly that fold. In a cell at 37 C a hairpin populates a Boltzmann ensemble.
Hypothesis: right-shaped hairpins fail to bind because the shape is not dominant
in that ensemble.

Also folds each site IN CONTEXT. The site sits one base past the mCherry start
codon, and the mechanism is occlusion of translation initiation, so the flanks
matter. Flanking sequences are the published construct (Katz et al. 2021, CC BY 4.0).

Run:  python vienna_features.py      (~1 min for 9,850 unique sites)
Out:  vienna_feats.csv
"""
import pandas as pd, numpy as np, RNA, time

TSS = "AATTGTGAGCGCTCACAATTATGATAGATTCAATTGGATTAATTAAAGAGGAGAAAGGTACCCATG"  # 5' UTR, ends in ATG
MC  = "GTGAGCAAGGGCGAGGAGGATAACATGGCCATCATCAAGGAGTTCATGCGCTTCAAGGTGCACATGGAGGGCTCC"  # mCherry 5' end
PRE = TSS[-10:]          # GGTACCCATG
WIN = 50                 # context window, as in the original analysis

d = pd.read_csv("interactions.csv")
u = d.drop_duplicates("aptamer_rna")[["aptamer_rna", "structure", "suffix"]].reset_index(drop=True)
u["suffix"] = u.suffix.fillna("")
print("unique sites:", len(u))

def anchors(s):
    """0-based indices of the base pair that closes the loop."""
    lo = s.rfind('(', 0, s.find(')')); lc = s.find(')', lo)
    return lo, lc

def pf(seq, md=None):
    fc = RNA.fold_compound(seq, md) if md else RNA.fold_compound(seq)
    ss, mfe = fc.mfe(); fc.exp_params_rescale(mfe)
    _, efe = fc.pf()
    return fc, ss, mfe, efe

def unpaired_prob(bpp, i, n):
    k = i + 1
    return max(0.0, 1.0 - sum(bpp[min(k, j)][max(k, j)] for j in range(1, n + 1) if j != k))

md30 = RNA.md(); md30.temperature = 30.0
md42 = RNA.md(); md42.temperature = 42.0

rows, t0 = [], time.time()
for r in u.itertuples():
    q, s, suf = r.aptamer_rna, r.structure, r.suffix
    n = len(q); lo, lc = anchors(s)
    f = {"aptamer_rna": q}

    # --- isolated site, 37 C ---
    fc, ss, mfe, efe = pf(q); bpp = fc.bpp()
    f["p_closepair"]  = bpp[lo + 1][lc + 1]        # P(the loop-closing pair is formed)
    f["p_mfe_struct"] = fc.pr_structure(ss)        # P(the whole MFE fold)
    f["ens_div"]      = fc.mean_bp_distance()      # ensemble diversity
    f["efe"]          = efe                        # ensemble free energy
    f["dG_ens_gap"]   = mfe - efe
    f["p_loop_open"]  = np.mean([unpaired_prob(bpp, i, n) for i in range(lo + 1, lc)])
    bul = [i for i in range(lo) if s[i] == '.' and i >= s.find('(')]
    f["p_bulge_open"] = np.mean([unpaired_prob(bpp, i, n) for i in bul]) if bul else np.nan
    f["mfe_matches"]  = float(ss == s)

    # --- thermal fragility: is the motif still folded at growth temperature? ---
    for tag, md in (("30", md30), ("42", md42)):
        fcT, ssT, mfeT, _ = pf(q, md)
        f["p_closepair_" + tag] = fcT.bpp()[lo + 1][lc + 1]
        f["mfe_" + tag] = mfeT
    f["dp_dT"]   = (f["p_closepair_42"] - f["p_closepair_30"]) / 12.0
    f["dmfe_dT"] = (f["mfe_42"] - f["mfe_30"]) / 12.0

    # --- in context: 5' UTR + start codon + site + mCherry ---
    ctx = (PRE + "C" + q.replace("U", "T") + suf + MC)[:WIN].replace("T", "U")
    off = len(PRE) + 1
    fcc, ssc, mfec, _ = pf(ctx); bppc = fcc.bpp(); m = len(ctx)
    f["ctx_mfe"]         = mfec
    f["ctx_p_closepair"] = bppc[off + lo + 1][off + lc + 1] if off + lc + 1 <= m else np.nan
    f["ctx_atg_open"]    = np.mean([unpaired_prob(bppc, i, m) for i in range(len(PRE) - 3, len(PRE))])
    f["ctx_rbs_open"]    = np.mean([unpaired_prob(bppc, i, m) for i in range(0, len(PRE) - 3)])
    f["ctx_site_intact"] = min(f["ctx_p_closepair"] / max(f["p_closepair"], 1e-6), 2.0)
    rows.append(f)

F = pd.DataFrame(rows)
F.to_csv("vienna_feats.csv", index=False)
print("done in %.0f s" % (time.time() - t0), F.shape, "-> vienna_feats.csv")
