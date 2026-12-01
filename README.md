# Region-Guided Genetic Label Correction for Binary Mental-Health Text Classification

## Overview

Labels in mental-health text corpora (suicidal-intent tweets, depression posts on Reddit) are often noisy: they come from weak annotation, hashtags, or subreddit membership. A classifier trained on such labels learns the noise. A natural remedy is to search for the set of labels to flip with a genetic algorithm (GA) whose fitness is the score of a classifier on a held-out set. Applied globally, this search overfits its validation objective and rewrites many labels that were correct.

**Hypothesis.** Restricting label mutations to geometrically uncertain parts of the embedding space preserves clean labels while still recovering noisy ones. The uncertain parts are defined without ground truth, from the k-nearest-neighbour structure of the training embeddings: an `AMBIGUOUS` region (dense area, neighbours disagree with the label), a `SPARSE` region (low-density area), and the set of samples on which label propagation disagrees with the given label.

**What this repository contains.** A reproducible pipeline in four stages:

1. data curation, leakage-free splits and Sentence-BERT embeddings for two datasets;
2. synthetic noise injection (symmetric and asymmetric, rates 0.1 to 0.4) and label-free region partitioning;
3. a benchmark of eight label-correction strategies, scored on clean test data, together with the quality of the label edits themselves (flip precision, flip recall, false-flip rate);
4. a cross-classifier test (RBF-SVM and MLP, neither used in the GA fitness) and the figures and LaTeX tables reported below.

**Main findings** (5 seeds; details in [Results](#results)):

- Unguided GA overfits the validation set. Its validation macro-F1 exceeds the clean-label oracle's (Reddit, eta = 0.3: 0.9400 against 0.9201) while its test score is not better than no correction at low noise, and it flips 24.16% of the clean labels on Reddit.
- Guided search lowers collateral damage. With label-propagation candidates (`lp_ga_region`), the false-flip rate is 3.25% on Reddit and 2.02% on Twitter at eta = 0.3, with flip precision 0.87 and 0.84.
- Under symmetric noise at eta >= 0.3 the corrected labels raise test macro-F1 substantially (Twitter, eta = 0.4: 0.7981 to 0.8803; Reddit, eta = 0.4: 0.7060 to 0.8289) and the gain transfers to an RBF-SVM (Reddit +15.82 points, Twitter +11.39 points). It does not transfer reliably to an MLP, which is already noise-tolerant on Twitter.
- There is little to gain at eta <= 0.2, and under asymmetric noise corrected labels give small or no improvement.
- On Twitter at eta = 0.4, plain label propagation without any GA (`lp_only`) scores 0.8847, above every GA variant. The benefit of the GA over label propagation is clear only on Reddit at eta = 0.4.

## Datasets and experimental protocol

| | Suicide_Twitter | Depression_Reddit |
|---|---|---|
| Source | tweets labelled with suicidal intention (`laxmimerit/twitter-suicidal-intention-dataset`) | depression vs. control Reddit users (Pirina and Çöltekin, 2018) |
| Raw size | 9,119 | 1,839 (one file per user) |
| Cleaning | dropped 12 texts shorter than 3 characters, 27 rows of texts with conflicting labels, 327 duplicates | dropped 1 duplicate; two `[deleted]` files skipped |
| Clean size | 8,753 (4,808 class 0 / 3,945 class 1) | 1,838 (547 class 0 / 1,291 class 1) |
| Train / val / test | 5,822 / 1,172 / 1,759 | 1,222 / 246 / 370 |
| Positive share | 45.1% in every split | 70.2% in train, 70.3% in val and test |
| Split | stratified, seed 42, disjointness asserted | stratified and user-disjoint, seed 42 |

The Twitter split keeps the proportions of the 6,021 / 1,212 / 1,819 target; the counts are lower because cleaning removes rows. Reddit is split by user so that no author contributes to more than one split.

**Embeddings.** `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, L2-normalised, maximum length 256 tokens (longer texts are truncated). Embeddings are cached on disk under a name that contains a hash of the exact texts, so changing the cleaning or the split cannot silently reuse stale vectors. All experiments run on CPU.

**Noise injection (training labels only).**

| Mode | Definition |
|---|---|
| `symmetric` | exactly `round(eta * N)` labels flipped, chosen uniformly at random |
| `asymmetric` | class 0 flipped to 1 at rate `eta`, class 1 flipped to 0 at rate `eta / 2`; the overall rate is lower than `eta` (for example 31.0% at eta = 0.4 on Twitter) |

Noise rates are `eta` in {0.1, 0.2, 0.3, 0.4}; seeds are 42, 43, 44, 45, 46. The random generator is seeded by (seed, eta, mode), so every noisy label set is reproducible. Validation and test labels are never modified (asserted at the end of each run). The test set is used once per configuration, after the search has ended.

**Experimental grid.** 2 datasets x 2 noise modes x 4 noise rates x 5 seeds = 80 configurations, each evaluated with every method.

## Methodology

### Label-free region partitioning

For every training sample `i`, with embedding `x_i` and (possibly noisy) label `y_i`, let `N_k(i)` be its `k` nearest neighbours (Euclidean distance, `k = 15`) and `r_k(i)` the distance to the `k`-th one.

Local density (log scale) from the k-NN density estimator:

$$
\ell_i = \log k - \log N - \log V_d - d \log r_k(i), \qquad \log V_d = \tfrac{d}{2}\log\pi - \log\Gamma\!\left(\tfrac{d}{2}+1\right)
$$

Label agreement:

$$
A_i = \frac{1}{k}\,\bigl|\{\, j \in N_k(i) : y_j = y_i \,\}\bigr|
$$

Let `tau_rho` be the `q_rho`-quantile of the `ell_i` (`q_rho = 0.20`) and `tau_A = 0.50`.

| Region | Condition | Interpretation |
|---|---|---|
| `SAFE` | `ell >= tau_rho` and `A >= tau_A` | dense area, neighbours agree: label probably correct |
| `AMBIGUOUS` | `ell >= tau_rho` and `A < tau_A` | dense area, neighbours disagree: label suspicious |
| `SPARSE` | `ell < tau_rho` | too isolated to judge |

Only embeddings and the observed (noisy) labels are used. Two properties matter when reading the results. First, the `SPARSE` share is about 20% by construction (it is the `q_rho` quantile). Second, the regions are computed from the noisy labels, so a flipped label tends to disagree with its neighbours and to land in `AMBIGUOUS`; this is the signal the method exploits, and it is partly circular.

Region shares on the clean training labels:

| | SAFE | AMBIGUOUS | SPARSE |
|---|---|---|---|
| Twitter | 71.3% | 8.7% | 20.0% |
| Reddit | 74.6% | 5.3% | 20.1% |

Where the corrupted labels fall once symmetric noise is injected (regions estimated on the noisy labels):

| Dataset | eta | corrupted labels in `AMBIGUOUS` | in `AMBIGUOUS + SPARSE` | noise rate inside `AMBIGUOUS` |
|---|---|---|---|---|
| Twitter | 0.1 | 73.9% | 91.9% | 48.4% |
| Twitter | 0.2 | 69.7% | 91.0% | 65.1% |
| Twitter | 0.3 | 67.6% | 87.6% | 68.7% |
| Twitter | 0.4 | 57.2% | 77.9% | 64.5% |
| Reddit | 0.1 | 81.2% | 92.6% | 61.9% |
| Reddit | 0.2 | 71.7% | 92.6% | 72.9% |
| Reddit | 0.3 | 69.2% | 90.2% | 79.4% |
| Reddit | 0.4 | 54.0% | 73.8% | 60.3% |

At eta = 0.3 to 0.4 the union of `AMBIGUOUS` and `SPARSE` contains 74% to 90% of the corrupted labels, but it also covers roughly half of the training set (the noise rate inside it is 1.3 to 2.0 times the overall rate). `SPARSE` holds corrupted labels at close to its base rate. The partition narrows where to look; it is not a detector.

### Label propagation candidates

Only labels of `SAFE` samples are trusted; labels of `AMBIGUOUS` and `SPARSE` samples are masked. Labels are propagated over a symmetrised k-NN graph (`k = 15`) with row-normalised transition matrix `P = D^-1 W`, iterating `F <- P F` with the trusted rows re-clamped after each step. Samples that stay tied or unreached keep their noisy label. The candidate set is `D = { i : y_LP(i) != y_noisy(i) }`.

### Genetic search

A chromosome is a boolean mask `C` over the training samples; `C_i = 1` replaces `y_noisy[i]` by an alternative label `alt[i]` (the opposite label in flip mode, the propagated label `y_LP[i]` in label-propagation mode). The search starts from `C = 0`, uses mutation only and `(mu + lambda)` survivor selection, so the best fitness never decreases.

- Per-gene flip probability `p_i = min(1, m * w_i / sum(w))` with `m = 40` expected new flips per offspring. Every variant therefore receives the same mutation budget; only where the budget goes differs. Flipped genes revert with probability `eps = 0.02`.
- Population: 10 offspring per generation, 5 survivors, at most 40 generations, patience 15.
- Fitness: macro-F1 on the clean validation set of a logistic regression (`C = 1.0`) trained on the corrected labels, minus `0.05 * (#flips / N)`. A label-free alternative based on neighbourhood agreement is implemented but was not used for the reported runs.
- Starting individuals additionally flip candidates whose neighbourhood agreement is below 0.2 and below 0.35. This uses no ground truth, but it gives the unguided variants some neighbourhood information as well.

### The eight benchmarked configurations

| Method | Candidate genes | Weights | Alternative label | GA |
|---|---|---|---|---|
| `clean_oracle` | | | | trained on the true labels (upper reference) |
| `no_correction` | | | | trained on the noisy labels (lower reference) |
| `lp_only` | `D` | | `y_LP` | no: applies every label-propagation change |
| `unguided_ga` | all samples | uniform | `1 - y` | yes |
| `guided_ambiguous` | `AMBIGUOUS` | uniform | `1 - y` | yes |
| `guided_amb_sparse` | `AMBIGUOUS` and `SPARSE` | 1.0 / 0.25 | `1 - y` | yes |
| `lp_ga_uniform` | `D` | uniform | `y_LP` | yes |
| `lp_ga_region` | `D` within `AMBIGUOUS` and `SPARSE` | 1.0 / 0.25 | `y_LP` | yes |

### Metrics

- Downstream: test macro-F1 (also accuracy and F1 of class 1) of a classifier trained on the corrected training labels, evaluated on the clean test split.
- Label edits, using the known corruption mask: flip precision (fraction of flips that fixed a corrupted label), flip recall (fraction of corrupted labels fixed), false-flip rate (percentage of clean labels altered).
- Cross-classifier: the same corrected labels used to train an RBF-SVM `SVC(C=2.0, kernel="rbf", class_weight="balanced")` and an MLP `MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=42)`.

All values below are means over 5 seeds; "+/-" is the population standard deviation (`ddof = 0`).

## Results

### Test macro-F1, logistic regression, symmetric noise

Bold: best among the rows other than the oracle.

**Suicide_Twitter** (oracle 0.9217)

| Method | eta = 0.1 | eta = 0.2 | eta = 0.3 | eta = 0.4 |
|---|---|---|---|---|
| `no_correction` | 0.9185 +/- 0.0041 | 0.9077 +/- 0.0024 | 0.8824 +/- 0.0030 | 0.7981 +/- 0.0190 |
| `lp_only` | 0.9011 +/- 0.0050 | 0.8981 +/- 0.0045 | 0.8926 +/- 0.0033 | **0.8847 +/- 0.0104** |
| `unguided_ga` | 0.9177 +/- 0.0017 | 0.9076 +/- 0.0066 | 0.8888 +/- 0.0095 | 0.8566 +/- 0.0143 |
| `guided_ambiguous` | 0.9174 +/- 0.0031 | 0.9090 +/- 0.0061 | 0.8897 +/- 0.0074 | 0.8480 +/- 0.0101 |
| `guided_amb_sparse` | **0.9186 +/- 0.0040** | 0.9073 +/- 0.0066 | 0.8920 +/- 0.0099 | 0.8647 +/- 0.0107 |
| `lp_ga_uniform` | 0.9158 +/- 0.0027 | **0.9114 +/- 0.0044** | **0.8996 +/- 0.0045** | 0.8803 +/- 0.0073 |
| `lp_ga_region` | 0.9168 +/- 0.0036 | 0.9101 +/- 0.0053 | 0.8940 +/- 0.0070 | 0.8755 +/- 0.0080 |

**Depression_Reddit** (oracle 0.9171; 370 test samples, so deviations are large)

| Method | eta = 0.1 | eta = 0.2 | eta = 0.3 | eta = 0.4 |
|---|---|---|---|---|
| `no_correction` | 0.9072 +/- 0.0100 | 0.8991 +/- 0.0061 | 0.8591 +/- 0.0126 | 0.7060 +/- 0.0332 |
| `lp_only` | 0.8835 +/- 0.0108 | 0.8580 +/- 0.0135 | 0.8530 +/- 0.0204 | 0.7555 +/- 0.0858 |
| `unguided_ga` | 0.8988 +/- 0.0163 | 0.8714 +/- 0.0149 | 0.8684 +/- 0.0274 | 0.7940 +/- 0.0567 |
| `guided_ambiguous` | **0.9148 +/- 0.0042** | **0.9039 +/- 0.0043** | **0.9013 +/- 0.0124** | 0.7945 +/- 0.0375 |
| `guided_amb_sparse` | 0.9093 +/- 0.0054 | 0.9024 +/- 0.0085 | 0.8859 +/- 0.0079 | 0.7939 +/- 0.0434 |
| `lp_ga_uniform` | 0.9042 +/- 0.0112 | 0.9019 +/- 0.0153 | 0.8862 +/- 0.0135 | **0.8289 +/- 0.0396** |
| `lp_ga_region` | 0.9054 +/- 0.0074 | 0.8956 +/- 0.0105 | 0.8958 +/- 0.0141 | 0.8167 +/- 0.0550 |

### Test macro-F1, logistic regression, asymmetric noise

| Method | Twitter 0.2 | Twitter 0.3 | Twitter 0.4 | Reddit 0.2 | Reddit 0.3 | Reddit 0.4 |
|---|---|---|---|---|---|---|
| `no_correction` | **0.9120** | 0.8858 | 0.8029 | 0.8932 | 0.8420 | 0.7644 |
| `lp_only` | 0.8877 | 0.8684 | 0.7765 | 0.8422 | 0.7945 | 0.6173 |
| `unguided_ga` | 0.9082 | 0.8857 | 0.8141 | 0.8753 | 0.8513 | **0.8015** |
| `guided_ambiguous` | 0.9067 | 0.8832 | 0.8089 | 0.8942 | 0.8409 | 0.7714 |
| `guided_amb_sparse` | 0.9100 | 0.8835 | 0.8102 | 0.8955 | 0.8531 | 0.7901 |
| `lp_ga_uniform` | 0.9073 | **0.8903** | **0.8154** | 0.8980 | 0.8529 | 0.7581 |
| `lp_ga_region` | 0.9083 | 0.8880 | 0.8152 | **0.8999** | **0.8624** | 0.7657 |

Here `eta` is the 0-to-1 flip rate. Differences between rows are mostly within one standard deviation; the full table with deviations and eta = 0.1 is in `results/tables/`.

### Quality of the label edits, symmetric noise

P = flip precision, R = flip recall, FFR = false-flip rate (% of clean labels flipped).

**Suicide_Twitter**

| Method | P (0.3) | R (0.3) | FFR % (0.3) | P (0.4) | R (0.4) | FFR % (0.4) |
|---|---|---|---|---|---|---|
| `lp_only` | 0.80 | 0.82 | 8.99 | 0.82 | 0.70 | 9.98 |
| `unguided_ga` | 0.61 | 0.35 | 7.96 | 0.65 | 0.31 | 11.21 |
| `guided_ambiguous` | 0.75 | 0.19 | 2.52 | 0.70 | 0.25 | 7.27 |
| `guided_amb_sparse` | 0.72 | 0.28 | 3.98 | 0.72 | 0.33 | 8.41 |
| `lp_ga_uniform` | 0.84 | 0.35 | 2.69 | 0.85 | 0.34 | 4.09 |
| `lp_ga_region` | 0.84 | 0.24 | 2.02 | 0.85 | 0.34 | 3.95 |

**Depression_Reddit**

| Method | P (0.3) | R (0.3) | FFR % (0.3) | P (0.4) | R (0.4) | FFR % (0.4) |
|---|---|---|---|---|---|---|
| `lp_only` | 0.82 | 0.85 | 7.74 | 0.79 | 0.67 | 11.92 |
| `unguided_ga` | 0.49 | 0.56 | 24.16 | 0.53 | 0.47 | 28.40 |
| `guided_ambiguous` | 0.78 | 0.51 | 6.25 | 0.66 | 0.39 | 13.48 |
| `guided_amb_sparse` | 0.69 | 0.45 | 9.03 | 0.63 | 0.45 | 17.84 |
| `lp_ga_uniform` | 0.86 | 0.52 | 3.51 | 0.83 | 0.45 | 6.11 |
| `lp_ga_region` | 0.87 | 0.52 | 3.25 | 0.83 | 0.45 | 5.89 |

### Cross-classifier transfer (test macro-F1, eta = 0.4)

LR is the GA fitness model; SVM and MLP are not used in the search. The SVM uses balanced class weights, LR and MLP do not.

| Method | Twitter sym. LR | SVM | MLP | Reddit sym. LR | SVM | MLP |
|---|---|---|---|---|---|---|
| `no_correction` | 0.7981 | 0.7552 | 0.8815 | 0.7060 | 0.6384 | 0.7587 |
| `lp_only` | 0.8847 | 0.8817 | 0.8822 | 0.7555 | 0.7598 | 0.7820 |
| `unguided_ga` | 0.8566 | 0.8233 | 0.8827 | 0.7940 | 0.7070 | 0.8314 |
| `guided_ambiguous` | 0.8480 | 0.8194 | 0.8770 | 0.7945 | 0.7349 | 0.8637 |
| `lp_ga_uniform` | 0.8803 | 0.8691 | 0.8864 | 0.8289 | 0.7966 | 0.8396 |
| `lp_ga_region` | 0.8755 | 0.8687 | 0.8856 | 0.8167 | 0.7846 | 0.8004 |

| Method | Twitter asym. LR | SVM | MLP | Reddit asym. LR | SVM | MLP |
|---|---|---|---|---|---|---|
| `no_correction` | 0.8029 | 0.8435 | 0.8286 | 0.7644 | 0.8062 | 0.8060 |
| `lp_only` | 0.7765 | 0.7924 | 0.7768 | 0.6173 | 0.6744 | 0.6240 |
| `unguided_ga` | 0.8141 | 0.8328 | 0.8467 | 0.8015 | 0.7191 | 0.8439 |
| `guided_ambiguous` | 0.8089 | 0.8461 | 0.8206 | 0.7714 | 0.8485 | 0.7750 |
| `lp_ga_uniform` | 0.8154 | 0.8433 | 0.8297 | 0.7581 | 0.8182 | 0.7079 |
| `lp_ga_region` | 0.8152 | 0.8431 | 0.8209 | 0.7657 | 0.8228 | 0.7419 |

The cross-classifier test comprises 980 classifier fits: 6 label sets (no correction and the five correction methods) x 2 classifiers x 80 configurations = 960, plus the clean-label oracle fitted once per dataset, seed and classifier (20). Results at eta = 0.3 and the standard deviations are in `results/cross_model/cross_model_summary.csv`.

### Analysis

**Validation overfitting of unguided search.** The unguided GA reaches validation macro-F1 values above what a classifier trained on the true labels achieves: on Reddit, 0.9634, 0.9490 and 0.9400 at eta = 0.1, 0.2 and 0.3, against an oracle validation score of 0.9201; on Twitter at eta = 0.1, 0.9332 against 0.9212. A fitness that can exceed the clean-label ceiling is fitting the validation set, not recovering labels. The test score shows the cost: at eta = 0.2 on Reddit, `unguided_ga` scores 0.8714 against 0.8991 without correction, and it flips 17.6% to 28.4% of the clean Reddit labels at eta = 0.2 to 0.4.

**Constraining the search lowers collateral damage.** The label-propagation variants roughly halve or better the false-flip rate of the unguided search while reaching precision 0.83 to 0.87 at eta >= 0.3 under symmetric noise. The price is recall: the GA variants correct 19% to 56% of the corrupted labels, so substantial noise remains (at eta = 0.4 the residual noise after `lp_ga_uniform` is 28.9% on Twitter and 25.6% on Reddit). `lp_only` removes more noise (18.1% and 20.3% remain) but alters 8% to 12% of the clean labels, and its test score is below no correction for eta <= 0.2 on both datasets (and at eta = 0.3 on Reddit: 0.8530 against 0.8591).

**Where the gains are.** The corrected labels help when noise is high and symmetric: they recover most of the 12-point drop on Twitter at eta = 0.4 and about 12 of the 21-point drop on Reddit. On Twitter at eta <= 0.2 the noisy-label classifier is within about 1.4 points of the oracle, and no method improves on it by more than one standard deviation.

**Region weighting adds little over the label-propagation candidate set.** `lp_ga_region` and `lp_ga_uniform` differ by less than one standard deviation in most cells, and neither is consistently ahead. On Twitter at eta = 0.4, plain label propagation scores higher than any GA variant. The contribution of the GA over label propagation is visible mainly on Reddit at eta = 0.4 (0.8289 against 0.7555 for `lp_only`; 0.7966 against 0.7598 for the SVM).

**Transfer to other classifiers.** Gains are large for the logistic regression and the RBF-SVM under symmetric noise (Reddit, eta = 0.4: SVM 0.6384 to 0.7966 with `lp_ga_uniform`, +15.82 points; MLP 0.7587 to 0.8637 with `guided_ambiguous`, +10.50 points, where the uncorrected MLP has a standard deviation of 0.13; Twitter, eta = 0.4: SVM 0.7552 to 0.8691, +11.39 points). The MLP with early stopping is already close to its corrected score on Twitter (0.8815 uncorrected against 0.8864 at best), so label recovery there is not demonstrated. Under asymmetric noise the transfer is not established: corrected labels often match, or fall below, no correction, and `lp_only` is worse than no correction for every classifier.

**Asymmetric noise.** The flip recall of the GA variants at eta = 0.3 to 0.4 is 0.10 to 0.26 on Twitter and 0.15 to 0.50 on Reddit, and downstream gains are small. One explanation consistent with this is that directional corruption forms groups of neighbours that agree on a wrong label, which neighbourhood-based candidate sets cannot see. This was not tested directly; the runs record the share of corrupted labels that fall inside each candidate set (`candidate_recall_ceiling` in `results/ga/*_runs.csv`) for that purpose.

## Limitations

- The GA fitness uses a **clean validation set**. The partition and label propagation need no ground truth, but the search does, so the reported correction assumes access to a small trusted set. The label-free neighbourhood fitness is implemented but not evaluated here.
- Noise is synthetic. No experiment uses annotation errors that occur in practice, which may be structured differently from random flips.
- Regions are estimated from the noisy labels, which makes the `AMBIGUOUS` enrichment partly circular, and they cover about half of the training set at eta = 0.4.
- Five seeds and population standard deviations; the Reddit test set has 370 samples. Many differences between corrected variants are within one standard deviation and should not be read as rankings.
- One embedding model, one set of GA and region hyper-parameters (`k = 15`, `q_rho = 0.20`, `tau_A = 0.50`), no tuning.
- Class balance differs between datasets (45% and 70% positive); the SVM uses balanced class weights while logistic regression and MLP do not.

Planned work: combine out-of-fold classifier margins with the geometric region constraints so that candidate sets can cover locally consistent wrong labels, and test the asymmetric-noise explanation above with `candidate_recall_ceiling`.

## Figures and tables

Generated by `src/stage4_eval_and_plots.py` (300 DPI PNG and PDF in `results/figures/`):

| File | Content |
|---|---|
| `fig1_macro_f1_curves.png` | test macro-F1 against eta, mean and standard deviation over 5 seeds; Twitter (top) and Reddit (bottom), symmetric (left) and asymmetric (right) |
| `fig2_precision_vs_false_flip.png` | flip precision against false-flip rate at eta = 0.3 and 0.4, per dataset and noise mode |
| `fig3_cross_classifier.png` | test macro-F1 of logistic regression, RBF-SVM and MLP at eta = 0.3 and 0.4 |

![Figure 1](results/figures/fig1_macro_f1_curves.png)
![Figure 2](results/figures/fig2_precision_vs_false_flip.png)
![Figure 3](results/figures/fig3_cross_classifier.png)

LaTeX tables in `results/tables/` use `booktabs` and report mean and standard deviation in percent: `tab1_main_<dataset>.tex`, `tab2_recovery_<dataset>_<mode>.tex`, `tab3_cross_model_<dataset>_<mode>.tex`, and `all_tables.tex` that bundles them. Add `\usepackage{booktabs}` to the preamble.

## Repository layout

```
src/
  config.py                   paths, seeds, region and embedding defaults
  prepare_data.py             cleaning, leakage-free splits (user-disjoint for Reddit)
  embeddings.py               Sentence-BERT embeddings with a disk cache (CPU by default)
  ambiguous_regions.py        k-NN density, label agreement, SAFE / AMBIGUOUS / SPARSE
  noise_injection.py          symmetric and asymmetric noise, region diagnostics
  baseline_classifier.py      oracle and no-correction baselines
  ga_label_correction.py      label propagation and the six correction variants
  stage4_eval_and_plots.py    cross-classifier test, figures, LaTeX tables
cache/                        embeddings (.npy)
data_processed/               splits, noisy labels, corrected labels
results/
  ambiguous_analysis/  baselines/  ga/  cross_model/  figures/  tables/
```

## Reproducing the results

The datasets are not redistributed. Place the Twitter CSV at `twitter-suicidal-intention-dataset-master/twitter-suicidal_data.csv` and the Reddit user files (`reddit_depression/`, `reddit_non_depression/`) under the project root; `src/config.py` lists the expected locations.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install numpy pandas scikit-learn scipy matplotlib joblib torch sentence-transformers
```

The experiments were run with Python 3.11 on a CPU-only Windows machine. Run the stages from the repository root:

```bash
# Stage 1: splits, embeddings, regions
python src/prepare_data.py --dataset both
python src/embeddings.py --dataset twitter
python src/embeddings.py --dataset reddit
python src/ambiguous_regions.py --dataset twitter
python src/ambiguous_regions.py --dataset reddit

# Stage 2: noise diagnostics and baselines
python src/noise_injection.py --dataset twitter --mode symmetric
python src/baseline_classifier.py --dataset twitter --seeds 42 43 44 45 46
python src/baseline_classifier.py --dataset reddit  --seeds 42 43 44 45 46

# Stage 3: label correction (all six variants, both noise modes, eta 0.1-0.4)
python src/ga_label_correction.py --dataset twitter --seeds 42 43 44 45 46
python src/ga_label_correction.py --dataset reddit  --seeds 42 43 44 45 46

# Stage 4: cross-classifier test, figures and tables
python src/stage4_eval_and_plots.py --n-jobs 4
```

Quick check on one configuration: `python src/stage4_eval_and_plots.py --datasets twitter --modes symmetric --etas 0.3 --seeds 42`. Stage 4 resumes from `results/cross_model/cross_model_runs.csv`, so an interrupted run continues where it stopped. `--ddof 1` switches the reported deviations to sample standard deviations.

Reproducibility safeguards: fixed seeds 42 to 46; noise generators seeded by (seed, eta, mode); the splits are checked for disjointness; the corrected-label files are checked against the training split (row order and clean labels); validation and test labels are asserted unchanged after every run; the test set is evaluated once per configuration after the search.

## Acknowledgements

This work was carried out at the LRDSI Laboratory, University of Blida 1, with Sihem Nouas, who formalised the label-propagation and genetic-search pseudocode, and under the supervision of Prof. Lamia Oukid.

## References

- Pirina, I. and Çöltekin, Ç. (2018). Identifying depression on Reddit: The effect of training data. Workshop on Social Media Mining for Health Applications.
- Twitter suicidal-intention dataset: https://github.com/laxmimerit/twitter-suicidal-intention-dataset
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
