# DICE — D0 estimand specification and prior-art audit

Date: 2026-12-12. Job D0. Companion files: `prior_art_matrix_DICE.csv`, `no_go_or_continue.json`.

**How the sources were checked.** Direct page fetches did not work in this session: arxiv.org, nature.com, api.crossref.org and pmc.ncbi.nlm.nih.gov did not resolve. Each reference was checked through search-engine excerpts of the abstract, listing or bibliographic record instead. No full text was read. Claims marked "per excerpt" should be re-checked against the PDF before anyone relies on them.

## 1. Estimand

Setup:
- Data: $(Y, X) \sim P$, with $X \in \mathbb{R}^p$ and $m(x) = E[Y \mid X = x]$.
- For a pair $(i,j)$, let $Z = X_{-ij}$. Write $\mu_i(\cdot\mid z) = P(X_i \in \cdot \mid Z = z)$ and $\mu_j(\cdot\mid z)$ in the same way.
- The reference measure is $\mu_i(\cdot\mid z)\otimes\mu_j(\cdot\mid z)$. This is the **product of the two conditionals**. It is not the joint law $P(X_i, X_j \mid z)$.

Local estimand (double centring of $g_z(a,b) = m(a,b,z)$ under that product):

$$\psi_{ij}(x_i,x_j,z)=m(x_i,x_j,z)-\!\int m(a,x_j,z)\,d\mu_i(a|z)-\!\int m(x_i,b,z)\,d\mu_j(b|z)+\!\iint m(a,b,z)\,d\mu_i\,d\mu_j .$$

Mixed-partial representation (useful identity, holds when $m$ is $C^2$ in $(x_i,x_j)$ on a rectangle containing the conditional supports):

$$\psi_{ij}(x_i,x_j,z)=\iint \partial^2_{ij} m(s,t,z)\,\big(F_i(s|z)-\mathbf 1\{s>x_i\}\big)\big(F_j(t|z)-\mathbf 1\{t>x_j\}\big)\,ds\,dt .$$

So $\psi_{ij}$ is the mixed partial of $m$ **at fixed $z$**, weighted by a kernel built from the conditional CDFs.

Scalar summaries. These are needed for testing and FDR, because the local $\psi$ is not pathwise differentiable:
- $\Psi^{(2)}_{ij} = E\big[w(Z)\,\psi_{ij}(X_i',X_j',Z)^2\big]$, with $X_i' \sim \mu_i(\cdot|Z)$ and $X_j' \sim \mu_j(\cdot|Z)$ drawn independently.
- A signed projection $\Psi^{(h)}_{ij} = E[w(Z)\,h(X_i,X_j,Z)\,\psi_{ij}(X_i,X_j,Z)]$ for a cross-fitted direction $h$.

Null hypothesis: $H_{ij}$ says $\psi_{ij} \equiv 0$ on the overlap region $\mathcal O_{ij} = \{(x_i,x_j,z) : (x_i,x_j) \in \operatorname{supp}\mu_i(\cdot|z) \times \operatorname{supp}\mu_j(\cdot|z) \text{ and } p(x_i,x_j|z) > 0\}$.

**Key equivalence (null level).** On $\mathcal O_{ij}$, with rectangular product support, $H_{ij}$ holds exactly when $m(x)=f(x_{-j})+g(x_{-i})$ there. That is, $m$ is additively separable in $(x_i,x_j)$ for every $z$. When $m$ is smooth and the supports are connected, this is the same as $\partial^2_{ij} m \equiv 0$. Any product reference measure gives this same null; only the support restriction depends on the measure. **The null hypothesis is therefore the classical "no (i,j) interaction holding the rest fixed" null. It is not new.**

## 2. Relation to the closest prior art

| Prior art | Same null? | Same estimand? | Notes |
|---|---|---|---|
| Friedman & Popescu (2008), H-statistic | The definition of interaction (separability of F) is the same. The H=0 condition (additive 2-D partial dependence) is weaker. | No. H uses marginal partial dependence and extrapolates off-support. | Correlation can produce spurious interactions (Inglis et al. 2022). There is no formal guarantee. |
| Hooker (2007), generalized fANOVA | Yes. All components with $u \supseteq \{i,j\}$ are zero exactly when $m$ is separable. | No. $f_{ij}$ uses the joint measure with hierarchical orthogonality and depends on $(x_i,x_j)$ only. | No inference. Needs the joint density. |
| Apley & Zhu (2020), second-order ALE | No. The ALE2=0 null is weaker. DICE's null implies it, but not the reverse. | No. ALE2 double-integrates $E[\partial^2_{ij}m \mid X_i=s,X_j=t]$, which averages over $Z$ given the pair. DICE keeps $z$ fixed. | Counterexample: $m=x_ix_jx_k$ with $E[X_k\mid x_i,x_j]=0$. Then ALE2 is 0, but $\psi_{ij}=(x_i-E[X_i|z])(x_j-E[X_j|z])x_k \ne 0$. ALE2 is **near-equivalent but not equivalent**. The two coincide when $\partial^2_{ij}m$ does not depend on $z$. ALE has no inferential guarantee. |
| Sobol / total interaction index (Fruth et al. 2014; superset importance, Hooker 2004, Liu & Owen 2006) | Yes. TII=0 exactly when there is no superset component. | **Under independent inputs, $E_z E[\psi^2]$ is exactly the TII "fixing method".** | DICE amounts to a "conditional TII": the marginals are replaced by $\mu_i(\cdot|z)\otimes\mu_j(\cdot|z)$. My searches found no published conditional TII, but I did not check the dependent-input sensitivity-analysis literature exhaustively (Chastaing–Gamboa–Prieur, Kucherenko, Mara–Tarantola). |
| SHAP interaction values / Shapley–Taylor / interventional fANOVA (Hiabu et al. 2023) | No formal null. | No. They use a baseline or interventional value function (product of marginals), or the tree-path conditional. | Descriptive only. Correlation dependence is documented (REPID/GADGET). |
| Vansteelandt, VanderWeele, Tchetgen Tchetgen & Robins (2008) | **Yes**, for discrete exposures. For binary $X_i,X_j$: $\psi=(x_i-p_i(z))(x_j-p_j(z))\,IC(z)$, where $IC$ is the double-difference interaction contrast. | Equivalent up to a weighting for discrete exposures. | Gives multiply robust, asymptotically valid inference that conditions on $Z$. It covers the discrete-exposure case of DICE's null, and its statistical sense of "direct". |
| Sperlich, Tjøstheim & Yang (2002) | Yes, inside an additive-plus-pairwise structural model. | Marginal-integration interaction component. | Bootstrap tests. Low dimension. |
| Williamson et al. (2023) VIM framework, and LOCO | A pair-LOCO tests joint importance, not interaction. An "interaction VIM" $V(m)-V(\Pi_{\text{add}(i,j)}m)$ has **the same null as DICE** (on the joint support). | Different weighting: a joint-measure projection, with no conditional densities. | This instantiation is not published in the work I found. Its inference plausibly follows from the general framework, with sample splitting to handle the degenerate null. **This is the strongest baseline, and the main threat to any claim that DICE's guarantee is distinct.** |
| Klyne & Shah (2023/25), DML average partial effect | — | The mixed-derivative analogue $E[w\,\partial^2_{ij}m]$ is a direct extension. | The DML technology for derivative functionals with conditional-score Riesz representers already exists. |
| Diamond (R2) | No. The FDR is operationalised through knockoff pairs plus a "non-additivity distillation"; it is not an additivity null with a guarantee. | Model-internal importance scores. | **The paper states the gap explicitly.** Per excerpt: "Diamond cannot distinguish between direct interactions and interactions caused by transitive effects" (TF1–TF2–TF3 example). This motivates DICE. |
| Gablenz et al. (R3), aLKF | No. Its local conditional-independence null is simple under model-X. | Context-specific associations (effect modification by covariates). | Valid FDR without splitting. Different problem class: one feature's association within contexts, not pairwise additivity of $m$. |
| PDC-MAKES (R4) | No. Feature-level conditional screening. | — | Low overlap. |
| CRT / model-X knockoffs / HRT / dCRT | No. These test conditional independence, $Y \perp X_j \mid X_{-j}$. | — | DICE's null is **composite** ($m=f+g$ with unknown $f,g$). Resampling $X_i\mid X_{-i}$ does not produce exchangeable null copies, so exact CRT validity does not carry over. |

## 3. What is plausibly new, and what is not

**Not new:**
- The null hypothesis: conditional pairwise additivity, or a mixed partial equal to zero with the rest held fixed.
- Conditioning on $Z$ to remove third-variable (transitive) interactions at the population level. This is already a property of every conditional/projection definition: Hooker's superset components, Vansteelandt et al., the interaction VIM. So "separating direct from transitive interactions" is **not unique to DICE's reference measure**. Any estimand evaluated on the true $m$ and on-support already does it. What DICE adds over Diamond is a well-defined null; it does not add a new concept of directness.
- Double centring under a product measure, which is Sobol/TII. Cross-fitting and orthogonal scores, as general tools.

**Plausibly distinct (narrowed claim):**
1. *Estimand.* The conditional-product total interaction functional $\Psi^{(2)}_{ij}$ (and its signed version), as a parameter of $P$ with dependent $X$. It differs as a functional from ALE2, the H-statistic, Hooker's $f_{ij}$, SHAP interactions, and the joint-projection interaction VIM. It reduces exactly to the TII under independence. It is evaluated only where the conditional product support has overlap, so it avoids extrapolation.
2. *Guarantee (to be proven, not yet shown).* The target theorem would combine:
   - (a) the efficient influence function of $\Psi^{(h)}_{ij}$ with nuisances $m$, $\mu_i(\cdot|z)$, $\mu_j(\cdot|z)$, and rate double robustness: the bias is a product of the error in $m$ and the error in the conditional laws;
   - (b) a non-degenerate test of $H_{ij}$, despite $\Psi^{(2)}=0$ being a boundary null, through a sample-split signed statistic;
   - (c) asymptotic FDR control over the $p(p-1)/2$ pairs under arbitrary dependence between the pair-statistics, for example via e-BH or BY;
   - (d) a characterisation result: under a structural model in which $Y$ depends on $X_k$ and $X_i$ is correlated with $X_k$, $\Psi_{ij}=0$, whereas marginal-measure indices (H, interventional SHAP, TII on marginals) are nonzero on the fitted function.

   Item (d) is close to a known fact, so it would be a lemma rather than a headline result.
3. Comparing a conditional-product measure against a joint-projection measure for interaction inference: power, overlap requirements, and efficiency bounds. I did not find this comparison in the verified prior art.

## 4. Strongest baselines (must be included in any evaluation)

1. **Interaction VIM via the Williamson et al. framework.** Compare $R^2(m)$ against the best $f(x_{-j})+g(x_{-i})$ fit, with cross-fitting and sample-split null tests and BH over pairs. This has the same null and needs no conditional densities.
2. **DML for the average mixed partial** $E[w\,\partial^2_{ij}m]$, using Klyne–Shah-style resmoothing and conditional scores.
3. **Diamond (R2)**, with Expected Hessian / SHAP-IV scores and knockoff FDR.
4. **Second-order ALE with a permutation or bootstrap test** (GADGET/PINT-style), and the Friedman H bootstrap.
5. Vansteelandt et al. (2008) multiply robust interaction tests, for discretised or binary pairs.
6. aLKF (R3), when the question is effect modification by a context covariate.

## 5. Open risks

- **R-equiv.** A reviewer could reasonably call DICE "the TII or interaction-VIM with a conditional measure, plus standard DML". The theorem content has to go beyond a corollary of Williamson et al. (2023) and Chernozhukov et al.
- **Overlap or collinearity.** In exactly the regime where transitive confusion arises ($X_i \approx X_k$), $\mu_i(\cdot|z)$ collapses. The overlap region shrinks and $\psi_{ij}$ becomes weakly identified. DICE then returns roughly 0 for *both* the direct and the transitive pair, which costs power rather than separating them. This is the same power loss known for the CRT and conditional permutation importance.
- **Conditional density estimation** for $\mu_i(\cdot|z)$ and $\mu_j(\cdot|z)$ in high dimension. The joint-projection baseline avoids this.
- **Degenerate null.** $\Psi^{(2)}$ has a zero influence function under $H_{ij}$. Splitting or a signed statistic is needed, and that loses power.
- **Mechanistic vs predictive transitivity.** If the mediator in Diamond's TF1–TF2–TF3 example is unobserved, $m$ genuinely contains the $(1,3)$ interaction and DICE will correctly flag it as predictive. So DICE cannot settle mechanistic "directness"; the claim has to be phrased as *conditional predictive* directness.
- **Completeness of the literature check.** No full text was read. The dependent-input sensitivity-analysis literature and recent arXiv work (2025–2026) on "conditional interaction indices" were not searched exhaustively. A conditional TII may already exist.

## 6. Gate D0 assessment

As a functional, the estimand is **not equivalent** to ALE2, Hooker's generalized fANOVA, the H-statistic, SHAP/Shapley–Taylor, or the joint-projection interaction VIM. It is the conditional-product generalisation of the total interaction index, and no published version of that was found. The **null hypothesis is not new**: it is shared with Hooker, TII, Vansteelandt et al. and the interaction VIM. The "direct vs transitive" property is also shared with any conditional or projection definition. So the gate passes **only on a narrowed claim**: an inferential guarantee (orthogonal score, valid boundary-null test, FDR over pairs) for the conditional-product interaction functional, together with a head-to-head comparison against the joint-projection interaction VIM. Decision: **CONTINUE, low confidence**. The kill criteria are in `no_go_or_continue.json`.
