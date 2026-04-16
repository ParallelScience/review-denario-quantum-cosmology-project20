# **_Skepthical_** review: *Cosmological Parameter Inference from Filtered Merger Tree Motifs via Quantum Tensor Train Decomposition*

## Summary

The manuscript presents an end-to-end pipeline to infer cosmological parameters ($\Omega_m$, $\sigma_8$) from dark-matter halo merger trees (1000 trees from 40 cosmologies $\times$ 25 trees). The approach (Sec. 2; Sec. 4.1–4.5) (i) converts merger trees to directed graphs, (ii) counts directed 3- and 4-node motifs under a scale-factor time-ordering constraint (Sec. 2.2; Sec. 4.2.1), (iii) filters motifs using a degree-preserving configuration-model null and Z-scores (Sec. 2.3; Sec. 4.2.2–4.2.3), (iv) engineers 10 motif-instance features and stacks them into a per-tree matrix $X_t \approx$ (26722 $\times$ 10) with padding (Sec. 2.4–2.5; Sec. 4.3), (v) applies a Tensor Train (TT) decomposition with fixed TT-rank [1,5,1] and pools cores into 55 features per tree (Sec. 2.6; Sec. 4.4), and (vi) trains Gradient Boosting Regressors with cosmology-grouped splits (Sec. 2.7; Sec. 4.5.1). On a held-out cosmology-wise test set, the method attains moderate performance for $\Omega_m$ ($R^2 \approx 0.36$) but fails for $\sigma_8$ ($R^2 < 0$) (Sec. 4.5.2–4.5.3). While the general idea—motif-level summaries of assembly histories combined with compact representations—is promising, several core technical ambiguities currently limit confidence and interpretability: (a) TT reconstruction is reported as near machine precision despite very low rank (Sec. 4.4.3), (b) key motifs have zero observed counts (Sec. 4.2.3) suggesting either structural impossibility or a counting/definition bug, (c) padding and pooling may allow “tree size / motif count” proxies to dominate, (d) the null model/Z-score procedure is underspecified and yields extremely large Z-scores, and (e) baselines, robustness across splits, and physically interpretable diagnostics are insufficient to support the stronger cosmological conclusions (Sec. 4.6; Sec. 5).

## Strengths

- The pipeline is clearly laid out from merger trees $\rightarrow$ motifs $\rightarrow$ filtering $\rightarrow$ features $\rightarrow$ TT $\rightarrow$ regression, with many intermediate tensor shapes reported (Sec. 2; Sec. 4.1–4.4).
- Interesting and potentially novel combination of merger-tree motif analysis with TT/MPS-style factorization for downstream cosmology inference (Introduction; Sec. 2.2–2.6).
- The evaluation protocol groups by cosmology ID (lh_id), which is an appropriate first step to avoid leakage between trees from the same cosmology (Sec. 2.7.3; Sec. 4.5.1).
- Using a null ensemble to avoid overinterpreting raw motif counts is a good principle, and chain / fan-in dominance is qualitatively plausible for tree-like DAGs (Sec. 2.3; Sec. 4.2.3).
- The manuscript is candid about the $\sigma_8$ failure and does not overclaim performance (Sec. 4.5.3–4.5.4; Sec. 5).

## Major issues

1.  **TT decomposition vs. reported near-perfect reconstruction is mathematically implausible as stated. The paper reports relative reconstruction error $\sim 5 \times 10^{-15}$ for matrices $X_t \in \mathbb R^{26722 \times 10}$ using TT-rank [1,5,1] (Sec. 2.6; Sec. 4.4.1–4.4.3). For a generic dense matrix, an effective rank-5 factorization should not reconstruct to machine precision unless $X_t$ is (numerically) rank $\leq 5$, the TT routine is not actually truncated/low-rank, the rank argument is being ignored, or the error computation/reconstruction uses the original data inadvertently. This undermines the central motivation of TT as a compression/feature-extraction step and makes downstream interpretation unclear.**
    
    *Recommendation:* In Sec. 2.6 and Sec. 4.4, precisely document the TT implementation: the exact TensorLy (or other) function name, call signature, tolerance/truncation settings, initialization, and how rank=[1,5,1] is enforced for a 2D tensor. Add sanity checks: (i) compare reconstruction error against truncated SVD rank-5 on the same $X_t$; (ii) report singular value spectra or numerical rank estimates for representative $X_t$; (iii) show reconstruction error as a function of TT-rank (e.g., [1,2,1], [1,5,1], [1,10,1], [1,20,1]). Also verify the error computation ($\lVert X_t{-}\hat X_t\rVert_F / \lVert X_t\rVert_F$) is applied to the reconstructed matrix computed only from TT cores. If the decomposition is effectively lossless, revise claims throughout (Abstract; Sec. 1; Sec. 4.4; Sec. 5) to describe TT as a structured factorization rather than compression.

2.  **Motif feasibility/counting appears inconsistent: zero counts for fan-out and feed-forward-loop motifs likely reflect structural constraints or a bug. The observed counts for M3_3_fan_out and M4_3_FFL are zero (Sec. 4.2.3; Table 1), which the text calls “unexpected.” However, in many merger-tree conventions each halo has a unique descendant (out-degree $\leq 1$) and potentially many progenitors (in-degree $\geq 0$). Under that constraint, fan-out (one node with two outgoing edges) and FFL motifs are structurally impossible, making their inclusion and “unexpected absence” misleading. Alternatively, a direction-convention error or a DiGraphMatcher/pattern-definition issue could be eliminating matches. Since motif statistics drive all downstream features, this is a critical validity risk.**
    
    *Recommendation:* Before using motif significance or features, add explicit structural diagnostics in Sec. 2.2–2.3 and Sec. 4.2.1–4.2.3: (i) state the directed-edge convention unambiguously (what edge_index[0]/[1] means; progenitor$\rightarrow$descendant vs descendant$\rightarrow$progenitor) and the effect of the scale-factor filter; (ii) plot/report in-degree and out-degree distributions after filtering to verify whether out-degree $\leq 1$; (iii) unit-test motif counting on small synthetic DAGs with known numbers of fan-out and FFL motifs (with and without the scale-factor constraint); (iv) document the exact pattern graphs and NetworkX DiGraphMatcher settings/constraints. If out-degree $\leq 1$ is indeed enforced by the data structure, remove fan-out/FFL from the “candidate motif” set (or reframe them as impossible by construction) and adjust the discussion and Table 1 accordingly.

3.  **Padding to the global maximum motif-instance count ($D_1{=}26722$) plus mean pooling risks turning the representation into a proxy for tree size / motif count rather than motif-property information (Sec. 2.5.2; Sec. 4.3.2; Sec. 4.4.2). Most trees will contain many padded all-zero rows; mean pooling over the first core can directly encode the padding fraction, and the TT features may largely reflect “how many motifs/nodes” a tree has. If motif counts/tree size correlate with $\Omega_m$, this could explain the $\Omega_m$ signal without demonstrating that motif substructure is informative.**
    
    *Recommendation:* Add explicit controls in Sec. 4.5: (i) a simple baseline regressor using only size proxies (number of nodes, edges, motif instances per type, or total significant motifs) evaluated on the same cosmology-grouped split; (ii) re-run TT feature extraction with padding-aware pooling (mask padded rows; normalize by the true number of motif instances; or use sum-pooling with count normalization); (iii) test alternative fixed-size set summaries that avoid padding (e.g., per-tree quantiles/histograms of motif features or subsampling a fixed number of motif instances per tree). Report how $\Omega_m$ and $\sigma_8$ performance changes; if size-only baselines match the TT model, substantially temper claims that motifs/TT capture richer assembly information.

4.  **Null model and Z-score methodology are underspecified and may be statistically inconsistent, especially given extremely large Z-scores. The manuscript does not cleanly define the random variable used for Z (per-tree vs total over 1000 trees), the aggregation procedure, or the null ensemble size (descriptions vary; in places it appears very small, e.g., $\sim$5 random graphs per tree) (Sec. 2.3; Sec. 4.2.2–4.2.3). Additionally, a directed configuration model may create multi-edges/self-loops and does not preserve acyclicity or temporal constraints; applying time-order filtering can make the null incomparable. These factors can dramatically deflate null variance and inflate Z (Sec. 4.2.3; Table 1).**
    
    *Recommendation:* Rewrite Sec. 2.3 and align with Sec. 4.2.2–4.2.3: (i) specify the exact number of random graphs per tree used for Table 1; (ii) state whether the null graphs are constrained to be simple and/or DAGs and how violations are handled; (iii) define Z with explicit aggregation (e.g., compute per-tree counts and then compare observed vs null per tree; or compute totals and compute mean/std over an ensemble of totals—but be explicit). Increase the null ensemble size (at least tens to hundreds per tree, or fewer trees with many randomizations) and report per-tree distributions of observed vs null counts (not only totals). Consider reporting effect sizes (observed/expected ratios) in addition to Z, and discuss multiple testing and the rationale for $Z>2$.

5.  **Lack of strong baselines and ablations makes it unclear what TT contributes beyond simpler summaries (Sec. 2.6–2.7; Sec. 4.3–4.5). The final model uses 55 TT-derived features; given the near-lossless reconstruction claim and padding concerns, the benefit over straightforward per-tree aggregation, PCA/SVD, or even motif counts is not established. Without baselines, the manuscript cannot substantiate claims that TT-based motif compression is an effective representation for cosmology inference.**
    
    *Recommendation:* Add a dedicated baseline/ablation subsection in Results (Sec. 4.5.x): compare (i) motif counts/frequencies only; (ii) per-tree aggregated motif-feature stats (mean/var/quantiles per motif type) without TT; (iii) truncated SVD/PCA on $X_t$ (with masking or fixed sampling) $+$ same regressor; (iv) TT features as currently used; and (v) combinations (counts $+$ TT, etc.). Report test $R^2$/RMSE for $\Omega_m$ and $\sigma_8$ under the same cosmology-grouped protocol. Use these comparisons to calibrate claims in Abstract/Sec. 5 about what component drives performance.

6.  **Robustness/uncertainty is not adequately quantified given only 40 cosmologies (6 in test), and hyperparameter/model choices are minimally explored (Sec. 2.7.2–2.7.3; Sec. 4.5.1–4.5.3). Performance estimates may be split-dependent, and the negative $\sigma_8$ $R^2$ could reflect underfitting or an unlucky split rather than true insensitivity. Similarly, using a single TT rank and one GBR configuration conflates representational limits with model capacity.**
    
    *Recommendation:* Quantify variability with repeated GroupShuffleSplit runs (e.g., 20 repeats) or group K-fold cross-validation over cosmologies (e.g., 5-fold over 40 cosmologies), reporting mean$\pm$SD (or confidence intervals) for $R^2$/RMSE (Sec. 4.5). Perform a modest hyperparameter search for GBR (n_estimators, depth, learning_rate, min_samples_leaf) on the validation set, and compare to at least one linear baseline (ridge) and one alternative non-linear model (random forest or XGBoost-style). For TT, vary rank and (if claimed) test higher-order reshaping; summarize the best achieved performance vs rank and the stability of results.

7.  **The cosmological interpretation (“motifs encode $\Omega_m$ but not $\sigma_8$”) is not yet empirically supported with direct diagnostics, and TT features are not linked back to interpretable motif/tree properties (Sec. 4.5.4; Sec. 4.6; Sec. 5). As written, the interpretation is largely qualitative. Without showing how motif counts/feature distributions change across cosmologies or which physical aspects the most important TT features represent, it is difficult to assess whether the model is learning meaningful assembly-history information versus size/resolution artifacts.**
    
    *Recommendation:* Add targeted analyses in Sec. 4.5.4–4.6: (i) correlations (or partial correlations controlling for tree size) between simple motif statistics (per-type counts/frequencies; mean scale factor spans; mass-related motif summaries) and $\Omega_m$/$\sigma_8$; (ii) dependence of key TT-derived features (from permutation importance/SHAP, averaged over CV) on cosmology parameters; (iii) “back-projection” by regressing important TT features on interpretable motif summary stats to explain what they encode. Use these results to refine/limit claims in Sec. 5 and to propose physically plausible mechanisms with explicit caveats.

## Minor issues

1.  Terminology overemphasizes “Quantum Tensor Train (QTT)” despite the implementation appearing to be standard TT/MPS on a 2D matrix without explicit quantized reshaping (title; Abstract; Sec. 2.6 vs Sec. 4.4). This risks confusing readers and overstating the quantum connection.
    
    *Recommendation:* Clarify in Sec. 2.6 what is meant by QTT and whether any quantization (e.g., power-of-two mode splitting) is actually performed. If not, rename throughout to “Tensor Train (TT)” and consider removing “Quantum” from the title/keywords/claims. If quantization is used, explicitly show the index factorization and why it helps here.

2.  Methods (Sec. 2) intermittently uses prospective/option-list language (adaptive ranks, alternative isomorphism tools) while concrete choices appear later in Results (Sec. 4), creating redundancy and ambiguity about what was actually run.
    
    *Recommendation:* Refactor Sec. 2 to state the implemented choices definitively (motif set; filtering thresholds; null ensemble size; TT rank; pooling; regressor settings), and move optional variants to a short “Future work” paragraph (Sec. 5). Reduce duplication by referencing Sec. 2 from Sec. 4.

3.  Feature design: several per-instance features are constant for a fixed motif template (e.g., node count; density, depending on definition), so they may primarily act as motif-type identifiers rather than encoding per-instance variation (Sec. 2.4; Sec. 4.3). This can be fine, but it should be explicit and tested.
    
    *Recommendation:* In Sec. 2.4 and Sec. 4.3, state which features vary per instance vs are constant by motif type; consider encoding motif type explicitly (categorical/one-hot) and dropping redundant constants. Add a small ablation removing constant features and report the effect on performance (Sec. 4.5).

4.  Directed density definition is ambiguous for motifs (directed vs undirected maximum edges; self-loops excluded) (Sec. 2.4.2; Sec. 4.3).
    
    *Recommendation:* Provide the exact formula used for density for directed graphs (e.g., $m/(n(n{-}1))$ for simple directed graphs without self-loops) and confirm whether induced subgraphs can include multi-edges/self-loops after conversion/filtering.

5.  Reproducibility details are incomplete and scattered (motif pattern graphs; DiGraphMatcher settings; random seeds; software versions; file artifacts/paths) (Sec. 2.1–2.3; Sec. 4.1–4.4). Given the apparent sensitivity of motif counts and TT behavior, this is important.
    
    *Recommendation:* Add an “Implementation & Reproducibility” subsection listing library versions (PyG, NetworkX, TensorLy, scikit-learn), all random seeds, exact motif pattern graph definitions (as code or pseudocode), matcher options, and a plan/link for code and processed artifacts. Remove local file paths from the main text.

6.  Computational feasibility is not discussed: VF2-style subgraph matching and repeated null-model randomizations can be costly on large trees (Sec. 2.2–2.3; Sec. 4.2).
    
    *Recommendation:* Report approximate runtime and hardware for (i) motif counting per tree, (ii) null-model generation and counting, and (iii) TT decomposition and training. Briefly discuss scaling limits and whether counting is exact or includes pruning/heuristics.

7.  Figures and captions often lack critical details (sample sizes, normalization, thresholds, error definitions) and some plots appear hard to read (small fonts/low resolution) (Figures 1–7; Sec. 4.2–4.5). Feature importance plots appear to be from a single fit without uncertainty.
    
    *Recommendation:* Export higher-resolution/vector figures; enlarge fonts. Expand captions to include: $N$ trees/cosmologies used in each plot, $Z$-thresholds, definition of error metrics, and whether values are averaged across splits/seeds. For feature importance, report variability across CV/repeats (error bars or distributions).

8.  Section structure/formatting issues: duplicate/empty “3 Results” before “4 Results and Discussion,” stray “#” symbols in headings, and broken table markup around Table 1 (Sec. 3–4; Sec. 4.2.3).
    
    *Recommendation:* Clean the LaTeX section hierarchy and fix Table 1 formatting. Ensure internal references (Sec. x.y, Figure/Table numbers) update correctly.

## Very minor issues

1.  Minor numerical consistency: total nodes across 1000 trees is inconsistent with mean nodes per tree by 2 nodes (Sec. 4.1).
    
    *Recommendation:* Recompute or clarify rounding so totals and means are consistent (or explicitly note rounding).

2.  Typesetting/notation inconsistencies: Z-score formula needs unambiguous parentheses; inconsistent notation for $\Omega_m$, $\sigma_8$, $X_t$, and $R^2$; minor typos (e.g., malformed “R² ff -0.26”) (Sec. 2.3.3; multiple sections).
    
    *Recommendation:* Standardize notation (optionally add a small notation table), fix Z-score parentheses, and run a final proofreading pass for LaTeX artifacts and typos.

3.  Figure/table callouts are sometimes not integrated into the narrative (e.g., “as shown in Figure 5” without specifying what to look for), and some axes/labels use inconsistent formatting.
    
    *Recommendation:* Revise cross-references to state the specific takeaway from each figure/table, and standardize axis/label formatting (including scientific notation).

4.  Keywords include topics not addressed (e.g., “Gravitational lensing”).
    
    *Recommendation:* Update keywords to reflect actual content (merger trees, motifs, TT decomposition, cosmological inference) unless lensing is added.


## Mathematical consistency audit

This section audits **symbolic/analytic** mathematical consistency (algebra, derivations, dimensional/unit checks, definition consistency).

**Maths relevance:** light

The paper contains a small number of central mathematical definitions: a Z-score for motif significance, a motif density definition, tensor shape specifications for padded motif features, TT/MPS core shape statements for a rank-[1,5,1] decomposition of a per-tree matrix, a pooling/flattening mapping from TT cores to a fixed-length feature vector, and a relative Frobenius reconstruction error. There are few explicit step-by-step derivations; most methodology is described procedurally, which limits strict symbolic verification when aggregation details are omitted.

### Checked items

1.  ✔ **Z-score definition for motif significance** (Sec. 2.3.3 (Significance Calculation), p. 3)
    
    - **Claim:** Motif significance is computed via $Z = \frac{{\rm Count}_{\rm observed} - {\rm MeanCount}_{\rm random}}{{\rm StdCount}_{\rm random}}$.
    - **Checks:** algebra, notation-consistency
    - **Verdict:** PASS; confidence: high; impact: moderate
    - **Assumptions/inputs:** ${\rm Count}_{\rm observed}$ refers to observed motif occurrences for a given motif type, ${\rm MeanCount}_{\rm random}$ and ${\rm StdCount}_{\rm random}$ refer to motif counts under the null model
    - **Notes:** The intended algebraic form is standard and consistent with how Table 1 is labeled, but the inline typesetting lacks parentheses (clarity issue noted separately).

2.  ✔ **Consistency of Table 1 Z-scores with stated Z formula (symbolic form)** (Table 1 (Motif Significance Results), p. 6)
    
    - **Claim:** Reported Z-scores correspond to $(\rm observed - \rm mean_{random})/\rm std_{random}$ for each motif type.
    - **Checks:** algebra, sanity-check
    - **Verdict:** PASS; confidence: medium; impact: moderate
    - **Assumptions/inputs:** Z-score is computed using the same aggregation level as the reported observed/mean/std totals
    - **Notes:** At the level of formula structure, the table entries are consistent with a Z-score constructed from the reported observed/mean/std columns. However, whether mean/std are defined for the same 'total' random variable is not specified (see separate UNCERTAIN item).

3.  ⚠ **Aggregation level for Z-score (totals across trees) is well-defined** (Sec. 4.2.2 (Statistical Filtering) and Sec. 4.2.3, p. 6)
    
    - **Claim:** The paper defines how to compute mean and standard deviation for 'total random counts' comparable to 'total observed count across all 1000 trees'.
    - **Checks:** definition-consistency, derivation-logic
    - **Verdict:** UNCERTAIN; confidence: high; impact: critical
    - **Assumptions/inputs:** Random graphs are generated per original tree, A 'total' across 1000 trees is formed for observed counts
    - **Notes:** Observed counts are explicitly described as totals across 1000 trees, while random counts come from per-tree ensembles. The text does not specify whether (i) totals are computed for each null-model draw and then mean/std are taken over those totals, or (ii) per-tree means/variances are combined (and if so, how). Without this, the Z-score denominator (${\rm StdCount}_{\rm random}$) for a 'total' is not verifiable.

4.  ⚠ **Motif density feature definition** (Sec. 2.4.2 (Compute Aggregated Motif-Instance Features), p. 4 and Sec. 4.3 item 10, p. 7)
    
    - **Claim:** Density is computed as ${\rm edges}_{\rm in\_instance}$ / ${\rm max\_possible\_edges}$ for that node count, and is constant per fixed motif definition.
    - **Checks:** definition-consistency, units-dimensions
    - **Verdict:** UNCERTAIN; confidence: high; impact: moderate
    - **Assumptions/inputs:** Motifs are connected directed subgraphs, Density uses the induced subgraph on motif nodes
    - **Notes:** Density is dimensionless and the 'constant per motif type' statement is logically correct if both numerator and denominator are fixed by motif definition. But 'maximum possible edges' is ambiguous for directed vs undirected graphs and whether self-loops are allowed; the paper does not specify which formula is used.

5.  ✔ **Padded per-tree matrix shape** (Sec. 2.5.2–2.5.3, p. 4)
    
    - **Claim:** Each tree $t$ is represented by $X_t$ with shape (max_motif_instances_per_tree, Ffeatures_per_instance) after padding with zero-vectors.
    - **Checks:** dimension, notation-consistency
    - **Verdict:** PASS; confidence: high; impact: minor
    - **Assumptions/inputs:** Each motif instance yields a fixed-length feature vector, Padding uses zero vectors of the same feature length
    - **Notes:** The padding procedure and resulting matrix dimensions are coherent.

6.  ✔ **Dataset tensor shape (num_trees, max_instances, features)** (Sec. 4.3.2 (Tensor Construction), p. 7)
    
    - **Claim:** Padding to max_motif_instances_per_tree = 26,722 yields a tensor of shape (1000, 26722, 10).
    - **Checks:** dimension
    - **Verdict:** PASS; confidence: high; impact: minor
    - **Assumptions/inputs:** There are 1000 trees, Each motif instance has 10 aggregated features
    - **Notes:** Dimensions match the earlier description of 10 features per instance and the stated maximum number of instances.

7.  ✔ **TT rank specification for a 2D matrix** (Sec. 4.4.1, p. 7)
    
    - **Claim:** A matrix $X_t$ is represented by TT rank [1, 5, 1], with internal rank $R=5$.
    - **Checks:** dimension, definition-consistency
    - **Verdict:** PASS; confidence: high; impact: moderate
    - **Assumptions/inputs:** TT/MPS representation is applied to a 2nd-order tensor (matrix)
    - **Notes:** For a 2nd-order tensor, TT ranks indeed take the form [1, R, 1], yielding two cores.

8.  ✔ **TT core shapes are consistent with Xt dimensions and ranks** (Sec. 4.4.2 (Compression and Feature Extraction), p. 7)
    
    - **Claim:** With $D_1=26722$, $D_2=10$, $R=5$, cores satisfy $G_0 \in \mathbb R^{1\times D_1 \times R}$ and $G_1 \in \mathbb R^{R\times D_2 \times 1}$.
    - **Checks:** dimension
    - **Verdict:** PASS; confidence: high; impact: moderate
    - **Assumptions/inputs:** TT decomposition of a matrix produces two 3rd-order cores
    - **Notes:** The stated core shapes match the stated ranks and original matrix dimensions.

9.  ✔ **TT-core-based feature vector length equals 55** (Sec. 4.4.2, p. 7)
    
    - **Claim:** Mean-pooling reshaped $G_0$ yields 5 features and flattening $G_1$ yields 50 features, totaling 55 per tree.
    - **Checks:** dimension, algebra
    - **Verdict:** PASS; confidence: high; impact: moderate
    - **Assumptions/inputs:** $G_0$ is reshaped from (1, $D_1$, $R$) to ($D_1$, $R$), Mean pooling is applied along the $D_1$ axis, $G_1$ is flattened from ($R$, $D_2$, 1) to length $R\cdot D_2$
    - **Notes:** The resulting feature dimensionalities are consistent: pooled $G_0$ $\rightarrow R=5$, flattened $G_1$ $\rightarrow R\cdot D_2=50$, concatenated $\rightarrow 55$.

10.  ✔ **Relative reconstruction error formula** (Sec. 4.4.3 (Reconstruction Fidelity), p. 8)
    
    - **Claim:** Relative error is computed as $\lVert X_t - X^{\rm reconstructed}_t \rVert_F / \lVert X_t \rVert_F$.
    - **Checks:** definition-consistency, units-dimensions
    - **Verdict:** PASS; confidence: high; impact: minor
    - **Assumptions/inputs:** Frobenius norm is used for matrices
    - **Notes:** Expression is mathematically valid and dimensionless.

11.  ⚠ **Reasoning about fan-out/FFL motif feasibility under scale-factor filtering** (Sec. 4.2.3 (Motif Significance Results), p. 6)
    
    - **Claim:** Zero counts for fan-out and feed-forward-loop motifs are 'unexpected' and attributed to possible matching/labeling issues; fan-out should be common under edges pointing to increasing scale factor.
    - **Checks:** definition-consistency, derivation-logic
    - **Verdict:** UNCERTAIN; confidence: medium; impact: moderate
    - **Assumptions/inputs:** Edges are filtered to satisfy ${\rm scale\_factor}[{\rm source}] < {\rm scale\_factor}[{\rm target}]$, Motifs are searched in a directed graph representation of 'merger trees'
    - **Notes:** The paper does not explicitly state structural constraints on allowed out-degree/in-degree after filtering (e.g., whether each node can have multiple descendants). Without that, the expectation that fan-out 'should be common' cannot be assessed from the PDF alone, and the explanation for zero counts remains logically underdetermined.

### Limitations

- The PDF provides few explicit symbolic derivations (most steps are procedural descriptions), limiting the ability to verify intermediate algebra beyond dimensional/shape checks and formula well-formedness.
- Key statistical definitions needed for verification (especially how random-ensemble totals and their standard deviations are computed for Z-scores) are omitted, forcing UNCERTAIN verdicts on central filtering logic.
- Some quantities referenced as constants (e.g., motif density) depend on implementation-level conventions (directed/undirected, self-loops), which are not formally specified in the text.


## Numerical results audit

This section audits **numerical/empirical** consistency: reported metrics, experimental design, baseline comparisons, statistical evidence, leakage risks, and reproducibility.

Out of 20 automated numeric/consistency checks, 19 passed and 1 failed. The only failure is an inconsistency between the reported total node count and the reported mean nodes per tree across 1000 trees (2-node mismatch). All other evaluated relationships (tree edge-node identities, split counts/percentages, motif Z-score recomputations for selected rows, TT-dimension arithmetic, and cross-section rounding of $R^2$) were internally consistent within stated tolerances.

### Checked items

1.  ✖ **C1_nodes_total_vs_mean** (Page 5, Sec. 4.1.1 (Initial Data Statistics))
    
    - **Claim:** “...across all 1,056,052 nodes in the 1000 trees...” and “Nodes per tree: ... Mean = 1056.05”
    - **Checks:** total_equals_n_times_mean
    - **Verdict:** FAIL
    - **Notes:** Computed $1000 \times 1056.05 = 1,056,050.0$ vs reported total 1,056,052.

2.  ✔ **C2_edges_total_vs_mean** (Page 5, Sec. 4.1.1 (Initial Data Statistics))
    
    - **Claim:** “Edges per tree: ... Mean = 1055.05” (with 1000 trees)
    - **Checks:** total_equals_n_times_mean
    - **Verdict:** PASS
    - **Notes:** Implied total edges $1000 \times 1055.05 = 1,055,050.0$; verified it is exactly an integer (nearest integer 1,055,050).

3.  ✔ **C3_tree_edge_node_relation_min** (Page 5, Sec. 4.1.1 (Tree Structural Properties))
    
    - **Claim:** “Nodes per tree: Min = 175” and “Edges per tree: Min = 174”
    - **Checks:** graph_tree_edge_node_relation
    - **Verdict:** PASS
    - **Notes:** Checked edges = nodes $-$ 1: $174 = 175 - 1$.

4.  ✔ **C4_tree_edge_node_relation_max** (Page 5, Sec. 4.1.1 (Tree Structural Properties))
    
    - **Claim:** “Nodes per tree: Max = 12032” and “Edges per tree: Max = 12031”
    - **Checks:** graph_tree_edge_node_relation
    - **Verdict:** PASS
    - **Notes:** Checked edges = nodes $-$ 1: $12031 = 12032 - 1$.

5.  ✔ **C5_tree_edge_node_relation_mean** (Page 5, Sec. 4.1.1 (Tree Structural Properties))
    
    - **Claim:** “Nodes per tree: Mean = 1056.05” and “Edges per tree: Mean = 1055.05”
    - **Checks:** graph_tree_edge_node_relation
    - **Verdict:** PASS
    - **Notes:** Checked mean_edges $\approx$ mean_nodes $-$ 1: $1055.05 = 1056.05 - 1$.

6.  ✔ **C6_tree_edge_node_relation_median** (Page 5, Sec. 4.1.1 (Tree Structural Properties))
    
    - **Claim:** “Nodes per tree: Median = 765.0” and “Edges per tree: Median = 764.0”
    - **Checks:** graph_tree_edge_node_relation
    - **Verdict:** PASS
    - **Notes:** Checked median_edges = median_nodes $-$ 1: $764.0 = 765.0 - 1$.

7.  ✔ **C7_unique_cosmologies_times_trees_each** (Page 4, Sec. 2.7.3 and Page 5, Sec. 4.1.1)
    
    - **Claim:** “25 trees per unique cosmology (40 unique cosmologies total)” and “dataset consists of 1000 merger trees”
    - **Checks:** product_equals_total
    - **Verdict:** PASS
    - **Notes:** $25 \times 40 = 1000$ matches stated total trees.

8.  ✔ **C8_split_counts_sum_to_total_samples** (Page 8, Sec. 4.5.1 (Data Splitting))
    
    - **Claim:** “700 training samples ... 150 validation samples ... 150 test samples” from total 1000 trees
    - **Checks:** parts_sum_to_total
    - **Verdict:** PASS
    - **Notes:** $700+150+150=1000$.

9.  ✔ **C9_split_cosmologies_sum_to_total_cosmologies** (Page 8, Sec. 4.5.1 (Data Splitting))
    
    - **Claim:** “28 cosmologies” train, “6 cosmologies” validation, “6 cosmologies” test out of “40 unique cosmologies total”
    - **Checks:** parts_sum_to_total
    - **Verdict:** PASS
    - **Notes:** $28+6+6=40$.

10.  ✔ **C10_split_percentages_to_counts** (Page 8, Sec. 4.5.1 (Data Splitting))
    
    - **Claim:** “70% / 15% / 15% split” with “1000 trees” yields “700 / 150 / 150”
    - **Checks:** percent_to_count_consistency
    - **Verdict:** PASS
    - **Notes:** $1000 \times 0.70=700$, $1000 \times 0.15=150$, $1000 \times 0.15=150$; percentages sum to 1.0.

11.  ✔ **C11_motif_table_zscore_M1** (Page 6, Table 1 (Motif Significance Results))
    
    - **Claim:** For M1_3_chain: Observed 1,053,560; Mean random 179,720.0; Std 349.37; Z-score 2501.16
    - **Checks:** zscore_recompute
    - **Verdict:** PASS
    - **Notes:** Recomputed $z = 2501.18785242007$ vs reported 2501.16.

12.  ✔ **C12_motif_table_zscore_M2** (Page 6, Table 1 (Motif Significance Results))
    
    - **Claim:** For M2_3_fan_in: Observed 148,576; Mean random 75,006.0; Std 235.59; Z-score 312.28
    - **Checks:** zscore_recompute
    - **Verdict:** PASS
    - **Notes:** Recomputed $z = 312.2798081412624$ vs reported 312.28.

13.  ✔ **C13_motif_table_zscore_M5** (Page 6, Table 1 (Motif Significance Results))
    
    - **Claim:** For M5_4_chain: Observed 1,051,781; Mean random 43,403.0; Std 210.65; Z-score 4786.9
    - **Checks:** zscore_recompute
    - **Verdict:** PASS
    - **Notes:** Recomputed $z = 4786.9831474009015$ vs reported 4786.9.

14.  ✔ **C14_tt_matrix_shape_consistency** (Page 7, Sec. 4.3.2 and Page 7, Sec. 4.4)
    
    - **Claim:** Tensor shape (1000, 26722, 10) implies per-tree matrix $X_t \in \mathbb R^{26722 \times 10}$
    - **Checks:** shape_consistency
    - **Verdict:** PASS
    - **Notes:** Per-tree slice dimensions (26722,10) match stated $X_t \in \mathbb R^{26722\times 10}$.

15.  ✔ **C15_tt_core_shapes_from_rank** (Page 7, Sec. 4.4.2 (Compression and Feature Extraction))
    
    - **Claim:** With TT rank [1,5,1], $D_1=26722$, $D_2=10$: cores $G_0 \in \mathbb R^{1\times 26722\times 5}$ and $G_1 \in \mathbb R^{5\times 10\times 1}$ with $R=5$
    - **Checks:** shape_arithmetic
    - **Verdict:** PASS
    - **Notes:** Deterministic implied core shapes: $G_0$ (1,26722,5) and $G_1$ (5,10,1).

16.  ✔ **C16_tt_feature_vector_length** (Page 7, Sec. 4.4.2 (Compression and Feature Extraction))
    
    - **Claim:** First-core pooled vector size $R=5$; second-core flattened size $R\times D_2=5\times 10=50$; concatenation length 55; features tensor (1000,55)
    - **Checks:** dimension_arithmetic
    - **Verdict:** PASS
    - **Notes:** Verified $5\times 10=50$ and $5+50=55$; consistent with features tensor second dimension 55.

17.  ✔ **C17_recon_error_stats_ordering** (Page 8, Sec. 4.4.3 (Reconstruction Fidelity))
    
    - **Claim:** Relative reconstruction error stats: mean $5.30\times 10^{-15}$, median $5.08\times 10^{-15}$, max $1.26\times 10^{-14}$, std $2.16\times 10^{-15}$
    - **Checks:** basic_stat_consistency
    - **Verdict:** PASS
    - **Notes:** Logical consistency only: max$\geq$mean, max$\geq$median, mean$>0$, median$>0$, std$\geq 0$ all satisfied.

18.  ✔ **C18_r2_to_percent_variance_omega_m** (Page 8, Sec. 4.5.2 and Page 8 text)
    
    - **Claim:** “R2 score: 0.3568 ... can explain approximately 35.7% of the variance in $\Omega_m$”
    - **Checks:** fraction_to_percent
    - **Verdict:** PASS
    - **Notes:** $100\times 0.3568 = 35.68\%$, consistent with reported 35.7% (rounding).

19.  ✔ **C19_abstract_r2_matches_results_omega_m** (Page 1 (Abstract) vs Page 8 (Sec. 4.5.2))
    
    - **Claim:** Abstract: “R² score of approximately 0.36” for $\Omega_m$; Results: “R2 score: 0.3568”
    - **Checks:** cross_section_rounding_consistency
    - **Verdict:** PASS
    - **Notes:** 0.3568 rounds to 0.36 at 2 decimals.

20.  ✔ **C20_abstract_r2_matches_results_sigma8** (Page 1 (Abstract) vs Page 8 (Sec. 4.5.3))
    
    - **Claim:** Abstract: “R² ... -0.26” (typo shown as “R² ff -0.26”); Results: “R2 score: -0.2648” for $\sigma_8$
    - **Checks:** cross_section_rounding_consistency
    - **Verdict:** PASS
    - **Notes:** $-0.2648$ rounds to $-0.26$ at 2 decimals.

### Limitations

- Audit performed using only provided PDF text; no access to underlying data files (.pt, .pkl) or code execution outputs.
- No plot digitization was used; numeric checks avoid extracting values from figures/images.
- Many claims (normalization properties, regression metrics, reconstruction errors) are not verifiable without raw arrays/predictions; they are listed as unverified rather than checked.
- Some numeric statements depend on underlying per-tree/per-graph data aggregations (e.g., null-model ensemble effects for motif Z-scores) that cannot be validated without those underlying counts.
- A detected internal inconsistency (total nodes vs mean nodes per tree) indicates at least one reported dataset statistic may be affected by rounding or transcription error.