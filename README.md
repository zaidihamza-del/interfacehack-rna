# Shape is necessary, sequence decides: what does and does not predict protein–RNA binding on unseen hairpin families

A51 × AWS BioWeek Hackathon, 1–2 December 2026.
Data: Katz et al., *Nat. Commun.* **12**:1576 (2021), CC BY 4.0. No data used beyond the provided files.

## The question

Can a model predict `rscore` for hairpins **unlike the ones it was trained on**, and does information
from outside the dataset help? We tested three outside sources: a pretrained RNA language model,
published recognition rules, and thermodynamic ensemble calculations.

## How we split, and why it is the whole problem

97% of rows share their RNA site with another row, and the library is built as families of
near-identical designs, so a random split leaks. We report three splits, each answering a
different question:

| Split | Question |
|---|---|
| by `aptamer_id` | a new hairpin sequence, same design families |
| by distance-to-wild-type shell | hairpins further from the natural site than anything in training |
| **by `design_class`** (main) | **a whole new design family** |

5-fold grouped cross-validation throughout. A random split gives Spearman 0.43 for our baseline —
the regime of the published ~0.5 — and 0.28 once families are held out. We report the second.

## Metrics

Spearman over all rows **and** AUROC / PR-AUC for the binder call (`rscore` > 3.5), because most of
the label range is noise and a correlation over all rows mostly measures it. Binder base rates:
PP7 0.116, MS2 0.080, Qβ 0.176. Confidence intervals bootstrap over design families.

Ceiling: repeat measurements of the same pair agree at ρ = 0.757, so the attenuation-corrected
ceiling is ≈ 0.87 — 0.76 is the assay's reproducibility, not a model target. Katz et al. also
report that scoring the same raw data two ways correlates at only ~0.5, so the label is itself
model-dependent.

## Results

| Model (held-out design families) | Spearman [95% CI] | AUROC PP7 / MS2 / Qβ | PR-AUC PP7 / MS2 / Qβ |
|---|---|---|---|
| 1 Generic baseline (k-mers + edit distances) | 0.281 [0.212, 0.333] | 0.629 / **0.441** / 0.538 | 0.169 / 0.070 / 0.188 |
| 2 Biology (structure + position + published rule) | 0.304 [0.240, 0.353] | 0.661 / **0.574** / 0.563 | 0.215 / 0.128 / 0.195 |
| 3 Biology + thermodynamic ensemble | 0.317 [0.246, 0.390] | 0.648 / **0.534** / 0.556 | 0.195 / 0.123 / 0.198 |

Paired bootstrap, model 3 minus model 2, AUROC, 95% interval over design families:
**MS2 −0.040 [−0.074, −0.011]**, PP7 −0.013 [−0.032, 0.008], Qβ −0.006 [−0.023, 0.008].

## What we found

**1. A generic model is worse than a coin flip at calling MS2 binders on a new family** (AUROC 0.441).
It leans on features that identify the design family — edit distances to the three wild types and
k-mer composition — and those are exactly what a held-out family removes. Dropping them *improves*
generalisation.

**2. Published recognition rules, with nothing fitted, beat the fitted model.** MS2 needs a bulge and
a 4–5 nt loop; PP7 needs an upper stem ≥ 4 bp and a 5–8 nt loop (dataset README and Katz et al.).
As a standalone binary predictor: MS2 AUROC 0.569, PP7 0.597. The generic model scored 0.441 on MS2.
Encoding the rules plus base identities indexed relative to the loop lifts MS2 to 0.574
(+0.14 over baseline, interval excluding zero).

**3. The rules are necessary but not sufficient.** Among the 2,627 MS2 hairpins satisfying the shape
rule, only 11.3% bind (versus 6.5% of those that don't). Something else decides.

**4. We tested the obvious explanation and it is wrong.** Hypothesis: the shape rule fails because the
dataset gives one MFE structure per hairpin, as if every molecule adopted it, while in a cell the
hairpin populates a Boltzmann ensemble — a marginally stable hairpin presents the right shape only
part of the time. We computed 19 ensemble features with ViennaRNA: probability the loop-closing pair
is formed across the ensemble, probability of the whole MFE structure, ensemble diversity, thermal
fragility from folding at 30/37/42 °C, and — not done before, as far as we know — **refolding every
site in its real context**, with the 5′ UTR, the mCherry start codon and the first 40 nt of mCherry,
giving start-codon accessibility.

Among rule-satisfying hairpins these separate binders at chance: MS2 P(fold) 0.522, in-context 0.548,
P(MFE structure) 0.556, thermal fragility 0.545; PP7 0.483–0.519. Added to the model they *reduce*
MS2 binder detection by 0.040, with the interval entirely below zero.

**5. Why they hurt: they track the assay's confound, not binding.** Every ensemble feature correlates
*more strongly* with `rscore` among non-binders than across all rows (`ctx_mfe` −0.270 → −0.334,
`efe` −0.244 → −0.295, `mfe_30` −0.245 → −0.292). The readout is translation of mCherry, so fold
stability moves the number through ribosome occlusion whether or not the protein binds. That is also
why Spearman rises (0.304 → 0.317) while every AUROC falls: two signals, and only one of them is binding.

**6. The answer is visible in the raw data, with no model.** MS2 hairpins with a 4-nt loop, all folding
to the same structure `(((((.((....)))))))` with the same fold probability:

| Loop | Binder rate | n | P(fold) |
|---|---|---|---|
| AUCA | 50.5% | 91 | 0.914 |
| AAUA | 33.9% | 62 | 0.890 |
| ACUA | 25.9% | 54 | 0.890 |
| AUUA (wild type) | 20.9% | 383 | 0.919 |
| AGUA | 15.6% | 45 | 0.900 |

Identical fold, identical stability, **3.2× spread in binding**, against a base rate of 8%. Every
strong loop starts and ends with A. The residual is base identity at contact positions, not
thermodynamics. AUCA is the higher-affinity C variant noted in the dataset README, and it is the
best loop in the library — the natural wild type is not.

## Negative results

Stated in full, because a well-supported negative is the point:

- **RNA-FM embeddings did not help.** Mean-pooled embeddings of all 9,850 sites (PCA to 64 dims) added
  to the baseline: Spearman 0.258 vs 0.276, intervals overlapping; AUROC 0.619 / 0.448 / 0.537.
  Embeddings alone were worse (0.169). Mean-pooling likely discards the loop and bulge identity that
  turns out to matter.
- **Hand-built structure features alone changed nothing** (0.277 vs 0.276) — the generic features
  already carried that information.
- **Thermodynamic ensemble features hurt binder detection** (above).
- **Qβ remains near chance** in every model (best AUROC 0.569, PR-AUC 0.199 against a base rate of 0.176).
  We could not construct a working Qβ shape rule: a rule read from Katz et al. (B-rich stem, bulge
  present) fired on 11 of 7,995 rows and is reported as untested rather than as a result.
- **A CNN reproduces the published level and does not beat the rules.** Re-implemented in PyTorch
  (one-hot bases + 5 structure-region channels). MS2, random split, one seed: Spearman 0.41,
  AUROC 0.64, near the ~0.5 Pearson reported by Katz et al. Held-out families, 5 seeds:
  Spearman 0.213 (0.153–0.259), AUROC 0.529 (0.502–0.560) — below the rule-based model's 0.574.

## Limits

- Feature selection (dropping edit distances and k-mers) was decided on the `design_class` split, so
  that interval is optimistic. The same ranking holds on the `aptamer_id` and distance-shell splits,
  which were not tuned on. There is no untouched test set; about eight model variants were compared.
- LightGBM is not bit-reproducible across machines; our two runs differ by ~0.005 Spearman and
  ~0.004 AUROC. All conclusions are far larger than that.
- `mfe` and `site_length` act partly through ribosome accessibility, not binding. Removing them drops
  Spearman (0.305 → 0.264) and leaves AUROC nearly unchanged — the two-signal result again.
- The in-silico mutation scans use models fitted on all data and hold the wild-type structure fixed;
  they illustrate what a model learned and are not held-out evidence.
- Structure-region labels were re-implemented in Python from the published parsing logic and handle a
  5′ bulge, not every structure.

## Licences and provenance

- **ViennaRNA 2.7.2**, used for all ensemble features.
- **RNA-FM**: code MIT; weights labelled Apache-2.0 on the Hugging Face card (`cuhkaih/rnafm`), while
  the GitHub repository states no separate licence for the weights. We report the ambiguity rather
  than assume it.
- **The authors' code and pretrained models were not used.** `OrensteinLab/SynRBPbind` (V1.0) carries
  no licence file, and its models were trained on the full dataset, so they cannot be evaluated on
  held-out families. We re-implemented from the paper.
- Flanking sequences for in-context folding are the published construct from Katz et al. 2021 (CC BY 4.0).

## Reproducing

```
pip install ViennaRNA lightgbm pandas numpy scipy scikit-learn matplotlib
python vienna_features.py          # ~1 min  -> vienna_feats.csv
python run_path_a.py | tee results_path_a.txt   # ~30 s, every number above
python make_figures.py             # -> fig1_models.png, fig2_loops.png
```

## Files

| File | What it is |
|---|---|
| `vienna_features.py` | 19 thermodynamic ensemble features, isolated and in context |
| `run_path_a.py` | three models, three tests, all reported numbers |
| `make_figures.py` | the two figures |
| `results_path_a.txt` | raw output of the run above |
| `analysis.ipynb` | baseline, splits, rule test, RNA-FM, CNN reproduction, mutation scans |

## What we would do next

- Position-specific RNA-FM features at the loop and bulge, instead of mean-pooling — point 6 says that
  is where the signal is, and point 5 of the negatives says mean-pooling is where we lost it.
- Natural operator hairpins from other ssRNA phages (*Leviviricetes*) as an out-of-distribution
  positive control no split can provide.
- Orthogonal cassette design: propose hairpins predicted to bind one coat protein and not the other
  two, with the falsification criterion stated in advance.
