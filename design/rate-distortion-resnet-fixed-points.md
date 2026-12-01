# Rate-Distortion Bias, Fixed-Point Bifurcations, and KL Accumulation in Pre-Norm ResNets

This note proves when an encoding/decoding operator $\mathcal{Q} = \mathcal{D} \circ \mathcal{E}$ causes **depth-invariant bounded error**, **boring (absorbing/contractive) fixed points**, or **divergent fixed points** across a depth-$L$ Pre-Norm ResNet recurrence, and derives the exact bridge to on-policy output KL divergence $D_{\mathrm{KL}}(p_T \,\|\, \tilde{p}_T)$ at sampling temperature $T > 0$.

The compiler uses this theorem to bound end-to-end KL from **local operator moments** (directional bias and unbiased variance) rather than running brute-force `FP32@FP32` reference sweeps.

---

## 1. Setup: Pre-Norm ResNet as a Coupled Radial–Spherical Recurrence

Consider an $L$-layer Pre-Norm residual recurrence on $\mathbb{R}^d$:
$$h_{\ell+1} = h_\ell + f_\ell(\hat{h}_\ell), \qquad \hat{h}_\ell = \mathcal{N}(h_\ell) := \sqrt{d}\,\frac{h_\ell}{\|h_\ell\|}, \qquad \ell = 0,\dots,L-1.$$
Write $h_\ell = r_\ell u_\ell$ with radius $r_\ell = \|h_\ell\| > 0$ and direction $u_\ell \in S^{d-1}$. The exact normalization Jacobian is purely tangential and inversely proportional to radius:
$$D\mathcal{N}(h) = \frac{\sqrt{d}}{r}\,\Pi_{u^\perp}, \qquad \Pi_{u^\perp} := I - u u^\top.$$

Replace the exact residual map $f_\ell$ by a rate-distortion coded map $\tilde{f}_\ell = \mathcal{D}_\ell \circ \mathcal{E}_\ell(f_\ell)$ (covering weight quantization, activation quantization, orthogonal transforms, and mixed-stratum outlier capture). Define the per-layer operator distortion on state $u$:
$$\delta_\ell(u) := \tilde{f}_\ell(\sqrt{d}\,u) - f_\ell(\sqrt{d}\,u) = \underbrace{b_\ell(u)}_{\text{systematic bias}} + \underbrace{\eta_\ell(u)}_{\text{zero-mean noise}},$$
where $b_\ell(u) := \mathbb{E}[\delta_\ell(u) \mid u]$ is the conditional bias (over quantization cell / dither / orthogonal sign randomization) and $\eta_\ell(u) := \delta_\ell(u) - b_\ell(u)$ satisfies:
$$\mathbb{E}[\eta_\ell(u) \mid u] = 0, \qquad \mathrm{Cov}(\eta_\ell(u) \mid u) = \Sigma_\ell(u), \qquad \mathbb{E}[\|\eta_\ell\|^2] = \sigma_\ell^2, \qquad \mathbb{E}[\langle b_\ell, \eta_\ell \rangle] = 0.$$

> **Key observation (why single-layer SNR is blind to depth):**
> Single-layer SNR measures only the isotropic sum $\|b_\ell\|^2 + \sigma_\ell^2$. Two codecs with identical single-layer SNR can lie on opposite sides of the depth-stability boundary below.

---

## 2. Linearized Perturbation Transport and Depth Scaling

Let $e_\ell := \tilde{h}_\ell - h_\ell$ be the residual-stream error with $e_0 = 0$, and let $J_\ell := D f_\ell(\hat{h}_\ell)\, D\mathcal{N}(h_\ell)$ be the exact layer Jacobian. To first order in $\|e_\ell\| / r_\ell$:
$$e_{\ell+1} = (I + J_\ell) e_\ell + b_\ell + \eta_\ell.$$
Defining the discrete state-transition operator $\Phi_{L,\ell} := \prod_{j=\ell+1}^{L-1}(I + J_j)$ (with $\Phi_{L,L} = I$):
$$e_L = \underbrace{\sum_{\ell=0}^{L-1} \Phi_{L,\ell}\, b_\ell}_{e_L^{\mathrm{bias}}} + \underbrace{\sum_{\ell=0}^{L-1} \Phi_{L,\ell}\, \eta_\ell}_{e_L^{\mathrm{var}}}.$$

Taking squared norm and expectation, cross-layer noise terms vanish by martingale orthogonality ($\mathbb{E}[\eta_m \mid \mathcal{F}_m] = 0$ for $m > \ell$):
$$\mathbb{E}\big[\|e_L\|^2\big] = \left\|\sum_{\ell=0}^{L-1} \Phi_{L,\ell} b_\ell\right\|^2 + \sum_{\ell=0}^{L-1} \mathbb{E}\big[\|\Phi_{L,\ell} \eta_\ell\|^2\big].$$

In a well-conditioned Pre-Norm ResNet, residual updates have bounded norm $\|f_\ell(\hat{h}_\ell)\| = \Theta(1)$ and add roughly orthogonally, so the residual radius grows diffusively:
$$r_\ell = \|h_\ell\| = \Theta(\sqrt{\ell}), \qquad \|D\mathcal{N}(h_\ell)\|_{\mathrm{op}} = \Theta(\ell^{-1/2}).$$
Now evaluate the **normalized angular error** $\theta_L := \|\mathcal{N}(\tilde{h}_L) - \mathcal{N}(h_L)\| \approx \frac{\sqrt{d}}{r_L}\|\Pi_{u_L^\perp} e_L\|$:

### Theorem 1 (Bias vs. Variance Depth Scaling)
Assume uniformly bounded transition norm $\|\Phi_{L,\ell}\|_{\mathrm{op}} \le G$ and $r_L = \Theta(\sqrt{L})$.
1. **Unbiased codec ($b_\ell \equiv 0$):**
   $$\mathbb{E}\big[\|e_L\|^2\big] \le G^2 \sum_{\ell=0}^{L-1} \sigma_\ell^2 = O(L\,\bar{\sigma}^2) \implies \sqrt{\mathbb{E}[\theta_L^2]} = \frac{\sqrt{d}\,\sqrt{\mathbb{E}[\|\Pi_{u_L^\perp} e_L\|^2]}}{r_L} = O\!\left(\frac{\sqrt{L}\,\bar{\sigma}}{\sqrt{L}}\right) = \mathbf{O(\bar{\sigma})}.$$
   The relative angular distortion is **depth-invariant ($O(1)$ in $L$)**! The growing residual radius $r_L = \Theta(\sqrt{L})$ exactly cancels the $\sqrt{L}$ random-walk diffusion of zero-mean quantization noise.
2. **Coherently biased codec ($\bar{\rho} := \frac{1}{L(L-1)}\sum_{\ell \neq m} \frac{\langle \Phi_{L,\ell} b_\ell,\, \Phi_{L,m} b_m \rangle}{\|\Phi_{L,\ell} b_\ell\|\,\|\Phi_{L,m} b_m\|} > 0$):**
   $$\left\|\sum_{\ell=0}^{L-1} \Phi_{L,\ell} b_\ell\right\|^2 = \Theta\big(\bar{\rho}\,L^2\,\bar{b}^2\big) \implies \theta_L = \Theta\!\left(\frac{\sqrt{\bar{\rho}}\,L\,\bar{b}}{\sqrt{L}}\right) = \mathbf{\Theta\!\left(\sqrt{\bar{\rho}\,L}\,\bar{b}\right)}.$$
   Even a tiny systematic bias $\bar{b}$ grows **unboundedly as $\sqrt{L}$** in angular space, inevitably leaving the linear regime once $\sqrt{\bar{\rho}\,L}\,\bar{b} = \Omega(1)$.

---

## 3. Fixed-Point Dichotomy: Boring vs. Divergent Attractors

Beyond linearized transport, consider the nonlinear autonomous map on $(r, u) \in \mathbb{R}_+ \times S^{d-1}$ induced by a depth-homogeneous or recurrent block (such as a looped transformer / deep ResNet):
$$r_{\ell+1} u_{\ell+1} = r_\ell u_\ell + f(\sqrt{d}\,u_\ell) + b(\sqrt{d}\,u_\ell) + \eta_\ell.$$
Projecting onto the tangent space $T_{u_\ell} S^{d-1}$ gives the directional flow:
$$u_{\ell+1} = \frac{u_\ell + r_\ell^{-1}\big(f + b + \eta_\ell\big)}{\|u_\ell + r_\ell^{-1}\big(f + b + \eta_\ell\big)\|} = u_\ell + \frac{1}{r_\ell}\,\Pi_{u_\ell^\perp}\big(f + b + \eta_\ell\big) + O(r_\ell^{-2}).$$

The local stability of an orbit $u_\ell^*$ is controlled by the tangential Jacobian of the coded map:
$$M_\ell := I_{T_{u_\ell}} + \frac{1}{r_\ell}\,\Pi_{u_\ell^\perp}\big(D f(\sqrt{d}\,u_\ell) + D b(\sqrt{d}\,u_\ell)\big)\Pi_{u_\ell^\perp}.$$
A biased rate-distortion operator $\mathcal{Q}$ alters the spectrum of $M_\ell$ in **two qualitatively opposite failure modes**:

### Failure Mode A — Boring (Absorbing / Contractive) Fixed Points
A codec creates a **boring fixed point** (loss of expressivity, trajectory collapse, or repetitive lock-in) via two mechanisms:

1. **Quantization dead-zone / ULP stagnation (exact absorbing fixed points):**
   In floating-point residual addition $\tilde{h}_{\ell+1} = \mathrm{fl}(h_\ell + \Delta_\ell)$ with machine epsilon $\epsilon_{\mathrm{mach}}$ (for BF16, $\epsilon_{\mathrm{BF16}} = 2^{-7} \approx 7.8\times 10^{-3}$), whenever a coordinate satisfies
   $$|\Delta_{\ell,i}| < \frac{1}{2}\,\epsilon_{\mathrm{mach}}\,|h_{\ell,i}|,$$
   round-to-nearest-even returns $\tilde{h}_{\ell+1,i} = h_{\ell,i}$ identically: the bias equals $b_{\ell,i} = -\Delta_{\ell,i}$ (100% cancellation of the update!). Because $r_\ell = \Theta(\sqrt{\ell})$ grows with depth while $|\Delta_\ell| = \Theta(1)$, a dense BF16 residual stream deterministically enters this **absorbing stagnation zone** at depth $\ell \gtrsim (2/\epsilon_{\mathrm{BF16}})^2 / d_{\mathrm{eff}}$ along every coordinate whose residual magnitude outpaces its update. The discrete map becomes locally constant ($M_\ell \to I$ with zero drift $f + b = 0$), trapping distinct inputs at identical states.
2. **Dissipative / shrinkage bias (over-contractive attractor):**
   Symmetric clipping or shrinkage toward zero on tail channels produces $b(x) = -\gamma \Pi_{\mathrm{tail}} x$ with $\gamma > 0$. On the compressed subspace, the tangential Jacobian shifts by $-\frac{\gamma}{r_\ell} I$, contracting singular values of $M_\ell$ strictly below $1$:
   $$\lambda_{\max}\big(M_\ell|_{\mathrm{tail}}\big) < 1 \implies \text{exponential collapse onto a low-rank boring attractor } \mathcal{A} \subset S^{d-1}.$$
   All trajectories in the basin of $\mathcal{A}$ lose fine feature separation, flattening downstream logit margins or locking into high-probability repetitive cycles.

### Failure Mode B — Divergent (Escaping / Runaway) Fixed Points
Conversely, a codec creates a **divergent fixed point** when bias injects positive feedback along an amplifying Jacobian eigendirection $v_1 \in T_u S^{d-1}$ (for example, uncaptured heavy-tailed outlier channels in block-floating-point formats like dense FP4/MXFP8 where block scale jumps $\Delta s$ overshoot when an outlier crosses a scale boundary, or asymmetric quantization offset aligned with the residual stream):
$$\mu_\perp := \frac{1}{r_\ell}\,\langle v_1,\, \Pi_{u^\perp} D b(\sqrt{d}\,u)\, v_1 \rangle > 0.$$
The top tangential Lyapunov exponent shifts from $\lambda_1$ to
$$\tilde{\lambda}_1 = \lim_{L\to\infty}\frac{1}{L}\sum_{\ell=0}^{L-1} \log\big|1 + r_\ell^{-1}(\lambda(J_{\perp,\ell}) + \mu_{\perp,\ell})\big| > \lambda_1.$$
Whenever $\tilde{\lambda}_1 > 0$ across a depth window where exact dynamics are neutral ($\lambda_1 \le 0$), perturbations amplify exponentially:
$$\|\Pi_{u_L^\perp} e_L\| \gtrsim \exp(\tilde{\lambda}_1 L)\,\|e_0\|$$
until the trajectory is ejected from the exact basin into a **different nonlinear saturation basin** (wrong Softmax / GeGLU / attention routing mode), causing catastrophic KL blow-up.

### Stable Regime — Unbiased Orthogonal + Exact Outlier Preservation
Suppose the codec decomposes every tensor recursively via `CodecExpr` (`BlockSplitSum` / `SparseOutlierSplit` + `OrthoWrap(FWHT)`):
1. **Exact outlier stratum** (`ATOM_FP32` on top-$k$ high-energy columns / per-block top-$2$ outliers):
   Sets $b_\ell|_{\mathcal{O}} = 0$ and $D b_\ell|_{\mathcal{O}} = 0$ on the high-curvature outlier subspace $\mathcal{O}$ where $D f_\ell$ and $W_{\mathrm{lm}}$ concentrate their largest singular values $\implies \mu_\perp \approx 0$ (no divergent bifurcation).
2. **Orthogonal spreading** (`OrthoWrap(RAD_FWHT64)` on bulk/mid strata) with symmetric integer bins and **FP32 accumulation**:
   - Eliminates ULP stagnation ($\epsilon_{\mathrm{FP32}} = 2^{-23} \ll 2^{-7}$, pushing the dead-zone threshold $65{,}536\times$ further out in radius).
   - Maps structured heavy-tailed channels into sub-Gaussian coordinates where symmetric rounding has conditional bias $b_\ell(u) = O(\exp(-c/\Delta^2)) \approx 0$, leaving purely zero-mean isotropic noise $\eta_\ell$.
   - By Theorem 1(1), $\theta_L = O(\bar{\sigma})$ stays **strictly bounded and depth-invariant** — neither collapsing into a boring absorbing state nor escaping into a divergent basin.

---

## 4. Exact Bridge to On-Policy Output KL Divergence at $T > 0$

Let the exact and coded logits at sampling temperature $T > 0$ be
$$z = \frac{1}{T}\,W_{\mathrm{lm}}\mathcal{N}(h_L), \qquad \tilde{z} = z + \delta z, \qquad \delta z = \frac{1}{T}\,W_{\mathrm{lm}} D\mathcal{N}(h_L) e_L + O(\|e_L\|^2),$$
with on-policy target distribution $p_T = \mathrm{softmax}(z)$ and coded distribution $\tilde{p}_T = \mathrm{softmax}(\tilde{z})$.

Because the Hessian of $D_{\mathrm{KL}}(p_T \,\|\, \mathrm{softmax}(\cdot))$ at $z$ is the exact **Fisher information matrix** $F(p_T) = \mathrm{diag}(p_T) - p_T p_T^\top$, Taylor's theorem gives:
$$D_{\mathrm{KL}}(p_T \,\|\, \tilde{p}_T) = \frac{1}{2}\,\delta z^\top F(p_T)\,\delta z + O(\|\delta z\|^3) = \frac{1}{2 T^2}\,\mathrm{Var}_{y \sim p_T}\!\big(\langle w_y,\, D\mathcal{N}(h_L) e_L \rangle\big) + O(\|e_L\|^3).$$

Substituting $e_L = e_L^{\mathrm{bias}} + e_L^{\mathrm{var}}$ and defining the layer-to-logit transport matrix $A_\ell := W_{\mathrm{lm}} D\mathcal{N}(h_L) \Phi_{L,\ell}$ yields the **Depth-Accumulated On-Policy KL Theorem**:

### Theorem 2 (Closed-Form On-Policy KL Decomposition)
In the perturbative regime ($\theta_L \ll 1$),
$$\mathbb{E}\big[D_{\mathrm{KL}}(p_T \,\|\, \tilde{p}_T)\big] = \frac{1}{2 T^2}\Bigg[\underbrace{\mathrm{Var}_{y \sim p_T}\!\Big(\Big\langle w_y,\, D\mathcal{N}(h_L)\!\sum_{\ell=0}^{L-1}\Phi_{L,\ell} b_\ell\Big\rangle\Big)}_{\text{Coherent Bias Term: }\Theta\!\left(\frac{\bar{\rho}\,L\,\bar{b}_{\mathrm{F}}^2}{T^2}\right)} \;+\; \underbrace{\sum_{\ell=0}^{L-1} \mathrm{Tr}\!\big(F(p_T)\, A_\ell \Sigma_\ell A_\ell^\top\big)}_{\text{Diffusive Variance Term: }\Theta\!\left(\frac{\bar{\sigma}_{\mathrm{F}}^2}{T^2}\right)\text{ (depth-invariant!)}}\Bigg] + O(\theta_L^3),$$
where $\bar{b}_{\mathrm{F}}$ and $\bar{\sigma}_{\mathrm{F}}$ denote bias and noise projected onto the Fisher metric $F(p_T)$ (not the isotropic Euclidean metric of SNR!).

### Immediate Consequences for `mesh_compiler`
1. **Why $T = 0$ (argmax) is degenerate and non-informative:**
   As $T \to 0^+$, $p_T$ collapses to a Dirac delta on $\arg\max z$, so $F(p_T) \to 0$ everywhere except on measure-zero logit ties where $D_{\mathrm{KL}}$ jumps discontinuously from $0$ to $+\infty$. Evaluating at $T = 0$ measures neither the Fisher metric nor on-policy KL; only $T > 0$ (on-policy stochastic trajectories) probes $F(p_T)$.
2. **Why `KL(T=0.7)` explodes on biased codecs while staying flat on outlier-captured codecs:**
   Temperature scaling multiplies the quadratic form by $1/T^2$ ($\approx 2.04\times$ at $T = 0.7$) AND sharpens $p_T$ onto high-norm outlier directions of $W_{\mathrm{lm}}$. A codec that leaves outlier-aligned bias $b_\ell \neq 0$ pays both $1/T^2$ and $\bar{\rho} L$; a codec that zeroes outlier bias via `SparseOutlierSplit` / `BlockSplitSum(hp=FP32)` pays only the depth-invariant $O(\bar{\sigma}^2)$ floor.
3. **Closed-form compiler selection without brute-force `FP32@FP32` sweeps:**
   For any candidate `CodecExpr` $c$ on a weight matrix $W_\ell$, the compiler computes two local $O(NK)$ moments directly from $W_\ell$ and $\tilde{W}_\ell = \mathcal{Q}_c(W_\ell)$:
   - Directional / outlier-subspace bias $\beta_\ell(c) := \|\mathbb{E}[\Delta W_\ell]\,V_{\mathrm{out}}\|_F / \|W_\ell\|_F$,
   - Unbiased residual variance $\sigma_\ell^2(c) := (\|\Delta W_\ell\|_F^2 - \|\mathbb{E}[\Delta W_\ell]\|_F^2) / \|W_\ell\|_F^2$,
   and evaluates the depth-$L$, temperature-$T$ analytical bound:
   $$\widehat{D}_{\mathrm{KL}}(c; L, T) = \frac{1}{2 T^2}\Big(\kappa_b\, L\, \beta(c)^2 + \kappa_v\, \sigma^2(c)\Big), \qquad \text{subject to } \beta_{\mathrm{out}}(c) < \beta_{\mathrm{crit}} \text{ (Lyapunov gate)}.$$
   No full-model `FP32@FP32` sweep is required to rank or certify codecs.

---

## 5. Contracting Drift via Composable Recurrent Residual Codes (ResNets & minGRU Unified)

The $O(\sqrt{L})$ angular drift (and minGRU dead-zone gate stagnation) is contracted *without* dense `FP32`/`FP64` storage by typing any gated affine recurrence uniformly:
$$h_{t+1} = a_t \odot h_t + u_t, \qquad t = 0,\dots,T-1,$$
which subsumes:
- **Pre-Norm ResNets / MTP drafters:** $a_t \equiv 1$, $u_t = f_t(\mathcal{N}(h_t))$ (indexed over depth $t = \ell$),
- **minGRU filtering probes:** $a_t = 1 - z_t \in (0, 1)$, $u_t = z_t \odot \tilde{h}_t$ (indexed over time $t$),
- **Diagonal SSM / EMA filters:** $a_t = \exp(-\Delta_t \alpha)$, $u_t = B_t x_t$.

### Theorem 3 (Exact Decay-Aware $\Sigma\Delta$ Telescoping)
Type the recurrent state as a low-bit product codec $H_t = (c_t, \xi_t) \in \mathcal{C}_{\mathrm{base}}(d) \times \mathcal{C}_{\mathrm{carry}}(d)$, where $\xi_t$ stores only the renormalized quantization remainder bounded by $\|\xi_t\|_\infty \le \frac{1}{2}\Delta_{\mathcal{Q}}$ (so $\mathcal{C}_{\mathrm{carry}}$ needs only compact block-scaled low-bit storage, never dense `FP32`). Define the **decay-aware $\Sigma\Delta$ step** (`MG_OP_RECURRENT_CARRY_STEP`):
$$\begin{aligned}
s_{t+1} &= a_t \odot (\tilde{h}_t + \xi_t) + u_t, \\
\tilde{h}_{t+1} &= \mathcal{Q}_{\mathrm{base}}(s_{t+1}), \\
\xi_{t+1} &= \mathcal{Q}_{\mathrm{carry}}\!\big(s_{t+1} - \tilde{h}_{t+1}\big).
\end{aligned}$$
Let $\epsilon_{\mathrm{carry},t} := \xi_{t+1} - (s_{t+1} - \tilde{h}_{t+1})$ be the *second-order* carry quantization error (bounded by $O(\Delta_{\mathrm{base}}\,\Delta_{\mathrm{carry}})$, i.e. multiplicative precision $2^{-(b_{\mathrm{base}} + b_{\mathrm{carry}})}$!). Then:
1. **Exact carry invariant (when $\epsilon_{\mathrm{carry}} = 0$):**
   $$\tilde{h}_{t+1} + \xi_{t+1} = a_t \odot (\tilde{h}_t + \xi_t) + u_t \implies \tilde{h}_T - h_T = -\xi_T \qquad \forall\,\{a_t\}_{t=0}^{T-1}.$$
   The per-step quantization defects **telescope identically** regardless of gate schedule $\{a_t\}$ or bias of $\mathcal{Q}_{\mathrm{base}}$:
   - On a **Pre-Norm ResNet** ($a_t \equiv 1$, $r_L = \Theta(\sqrt{L})$): $\theta_L = O(\Delta_{\mathrm{base}} / \sqrt{L}) \to 0$ (and with non-commuting $J_\ell = O(\ell^{-1/2})$, Abel summation by parts gives $e_L = -\xi_L - \sum_{\ell=1}^{L-1}\Phi_{L,\ell}J_\ell\xi_\ell$, contracting $O(\sqrt{L})$ to $O(1)$ worst-case and $O(\sqrt{\log L / L}) \to 0$ when $\xi_\ell$ decorrelates).
   - On a **minGRU filtering probe** ($a_t = 1 - z_t$, $z_t \ll 1$): sub-ULP gate updates $z_t(\tilde{h}_t - h_{t-1})$ that would vanish identically in dense `BF16` (boring stagnation fixed point) accumulate losslessly inside $\xi_t$ and fire into $\tilde{h}_t$ whenever $|\xi_{t,i}| \ge \frac{1}{2}\Delta_{\mathrm{base}}$.
2. **Low-bit carry precision ($b_{\mathrm{base}} + b_{\mathrm{carry}}$ additive mantissa bits):**
   When $\mathcal{C}_{\mathrm{carry}}$ is a block-scaled 8-bit residual code (`int8` scaled to block max of $s_{t+1} - \tilde{h}_{t+1} \le \frac{1}{2}\Delta_{\mathrm{base}}$), $|\epsilon_{\mathrm{carry},t}| \le 2^{-8}\cdot\frac{1}{2}\Delta_{\mathrm{base}}$ — giving **`7 + 8 = 15` bits of effective mantissa precision** (over $256\times$ finer than `BF16`) using only `2 + 1 = 3` bytes/elem (or `1 + 1 = 2` bytes/elem with an `INT8` base), with zero dense `FP32` state tensors.

### Companion Static & Cross-Layer Contraction Combinators
1. **`ResidualCode(base, residual, mmse_gauge=True)`:** Recursive multi-stage static operator coding $W \approx g\cdot(\mathcal{Q}_{\mathrm{base}}(W) + \mathcal{Q}_{\mathrm{res}}(W - \mathcal{Q}_{\mathrm{base}}(W)))$ where `residual` is any `CodecExpr` (`SubspaceSplitSum` low-rank residual, `SparseOutlierSplit`, or `BlockSplitSum`). Folding the exact Hilbert-projection gauge $g = \langle W, \tilde{W}\rangle / \|\tilde{W}\|^2$ enforces $\langle W - g\tilde{W},\, g\tilde{W}\rangle = 0$ (eliminating both contractive shrinkage and radial overshoot at `+0.00 bpe`).
2. **`AntitheticOrthoBasis(depth_idx)`:** Assigns mutually orthogonal Walsh-row Rademacher sign masks $s_\ell \in \{\pm 1\}^{64}$ across sequential recurrence stages $\ell = 0,\dots,L-1$ ($\sum_\ell s_\ell = 0$), forcing cross-layer bias correlation $\bar{\rho} \le 0$ at `+0.00 bpe` and `0` extra FLOPs.

