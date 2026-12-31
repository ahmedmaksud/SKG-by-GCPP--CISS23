# Secret Key Generation from a MIMO Channel With or Without Reciprocity

Code for the paper:

> **Y. Hua and A. Maksud**, "Secret Key Generation from MIMO Channel With or Without Reciprocity," in *Proc. IEEE 57th Annual Conference on Information Sciences and Systems (CISS)*, Baltimore, MD, 2023, pp. 1-6. [[IEEE Xplore]](https://ieeexplore.ieee.org/document/10089738)

<p align="center">
  <img src="lib/skg_framework.png" alt="Enhanced framework for secret key generation" width="340"><br>
  <sub><b>The secret-key-generation pipeline.</b> This paper widens the first two frontend steps, channel probing and pre-processing (generalized to GCP and GPP); the dashed lines are public messages that also reach Eve. The later quantization, reconciliation, and privacy-amplification stages then draw on the enlarged degree of freedom.</sub>
</p>

**Key result:** The paper defines **generalized channel probing (GCP)** and **generalized pre-processing (GPP)** as two frontend steps for secret-key generation over a MIMO channel.
GCP lets Alice and Bob each transmit a sequence of random vectors; its secret-key-capacity degree-of-freedom (SKC-DoF) grows with the number of transmissions as long as Eve has fewer antennas than at least one legitimate node, and this holds whether or not the channel is reciprocal.
GPP then lets Bob publicly superimpose a random matrix $\mathbf U=[\mathbf U_0,\mathbf U_1,\mathbf U_2]$ onto his transmissions so that Alice and Bob obtain the correlated secret vectors $\mathrm{vec}(\hat{\mathbf U})$ and $\mathrm{vec}(\mathbf U)$ with no loss of SKC-DoF.
The simulation evaluates how well Alice recovers $\mathbf U$.

At the paper's operating point ($`n_A=8`$, $`n_B=2`$, $`m_A=128`$, $`m_B=4`$, 10000 realizations per SNR), the reproduced median squared error of Alice's estimate falls by roughly two decades over the 20 dB to 40 dB sweep; for $`\hat{\mathbf U}_1`$ the median $`\log_{10}|\hat u_1-u_1|^2`$ goes from $`-0.5`$ to $`-2.4`$ before refinement and from $`-0.9`$ to $`-2.9`$ after it, so the refinement buys about half a decade at every SNR.
For the non-reciprocal channel Alice's closed-form $\hat{\mathbf U}_\tau$ reaches a median of $-3.1$ at 40 dB.
The detection statistic $\lambda=\tfrac1{n_U}\lVert\hat{\mathbf U}\rVert_F^2$ passes the $\lambda<1.5$ acceptance test in 47% of realizations at 20 dB, rising to 88% at 40 dB (the paper reports a similar trend, reaching about 97% at the top of the sweep).

---

## Overview

Alice, Bob, and an eavesdropper Eve have $n_A$, $n_B$, and $n_E$ antennas.
Alice transmits a random matrix $\mathbf X_A\in\mathbb C^{n_A\times m_A}$ and Bob a random matrix $\mathbf X_B\in\mathbb C^{n_B\times m_B}$, with $m_A\ge n_A$ and $m_B\ge n_B$.
All entries of $\mathbf X_A,\mathbf X_B$ are i.i.d. $\mathcal{CN}(0,P)$.
The received signals are

$$
\mathbf Y_A = \mathbf H_{A,B}\mathbf X_B + \mathbf W_A,
\qquad
\mathbf Y_B = \mathbf H_{B,A}\mathbf X_A + \mathbf W_B,
$$

where $\mathbf W_A,\mathbf W_B$ are i.i.d. $\mathcal{CN}(0,1)$ noise.
The channels satisfy $\mathrm{vec}(\mathbf H_{A,B})$ and $\mathrm{vec}(\mathbf H_{B,A}^T)$ jointly Gaussian with correlation $\rho\mathbf I$: the channel is reciprocal when $|\rho|=1$ (so $\mathbf H_{B,A}=\mathbf H_{A,B}^T$) and non-reciprocal when $|\rho|<1$.
Eve observes her own faded copies of $\mathbf X_A$ and $\mathbf X_B$.

In **generalized pre-processing** Bob draws $\mathbf U=[\mathbf U_0,\mathbf U_1,\mathbf U_2]$ with $n_B$, $m_A-n_B$, and $m_B-n_B$ columns and sends, over a public channel,

$$
\mathbf X_B' = \mathbf X_B + [\mathbf U_0,\mathbf U_2],
\qquad
\mathbf Y_B' = \mathbf Y_B + [\mathbf U_0,\mathbf U_1].
$$

Eve receives $\mathbf X_B',\mathbf Y_B'$ as well, but not $\mathbf U$.
Bob knows $\mathbf U$; Alice, from her data $\{\mathbf X_A,\mathbf Y_A,\mathbf X_B',\mathbf Y_B'\}$, must estimate it.
The paper proves (Theorem 2 for $|\rho|=1$, Corollary 1 for $|\rho|<1$) that this public side information does not reduce the SKC-DoF.

---

## Method

Alice estimates $\mathbf U$ from the reciprocal-channel relations, writing $\mathbf Y_A=[\mathbf Y_{A,\alpha},\mathbf Y_{A,\beta}]$ where $\alpha$ is the first $n_B$ columns:

<p align="center">
  <img src="lib/estimation_flowchart.png" alt="Flow chart of Alice's estimation of U for the reciprocal channel" width="640"><br>
  <sub><b>Estimation of</b> $\mathbf U$ <b>at Alice for</b> $|\rho|=1$ <b>(from the paper slides).</b> An initial $\hat{\mathbf U}_0$ comes from the bisection search on the alpha-block equation (3); the whole $\mathbf U$ is then reconstructed from $\hat{\mathbf U}_0$ and refined.</sub>
</p>

Reading the chart left to right: the alpha-block quadratic (3) is written as the fixed point $\mathbf T_1^T\mathbf T_2=\mathbf Z,\ \mathbf T_1-\mathbf T_2=\mathbf Y$ and iterated through the two update rules (4) and (5); the right-hand loop runs one iteration, $\mathbf T_1^{(i)}\to(\mathbf T_2^{(i)\prime},\mathbf T_2^{(i)\prime\prime})\to\mathbf T_2^{(i+1)}$, until $\lVert\mathbf T_2^{(i)\prime}-\mathbf T_2^{(i)\prime\prime}\rVert$ is small.
The resulting $\hat{\mathbf U}_0$ gives $\hat{\mathbf H}$ and then the full $\mathbf U=[\mathbf U_0,\mathbf U_1,\mathbf U_2]$ in closed form, which is finally refined by gradient descent, least squares, or MMSE.
The same steps in detail:

1. **Initial $`\hat{\mathbf U}_0`$.** The alpha blocks give the quadratic matrix equation $`(\mathbf X_{B,\alpha}'-\hat{\mathbf U}_0)^T(\mathbf Y_{B,\alpha}'-\hat{\mathbf U}_0)=\mathbf Y_{A,\alpha}^T\mathbf X_{A,\alpha}`$. With $`\mathbf T_1=\mathbf X_{B,\alpha}'-\hat{\mathbf U}_0`$ and $`\mathbf T_2=\mathbf Y_{B,\alpha}'-\hat{\mathbf U}_0`$ this becomes $`\mathbf T_1^T\mathbf T_2=\mathbf Z,\ \mathbf T_1-\mathbf T_2=\mathbf Y`$, solved by the fixed-point iteration of eq. (28) from several random starts.
2. **Closed form.** For each $`\hat{\mathbf U}_0`$, $`\hat{\mathbf H}=\mathbf Y_{A,\alpha}(\mathbf X_{B,\alpha}'-\hat{\mathbf U}_0)^{-1}`$, then $`\hat{\mathbf U}_1,\hat{\mathbf U}_2`$ from eqs. (21)-(22). The candidate with the smallest $`\lVert\hat{\mathbf U}\rVert_F^2`$ is the estimate before refinement.
3. **Refinement.** Minimize $J=\lVert\mathbf Y_A-\mathbf H(\mathbf X_B'-[\mathbf U_0,\mathbf U_2])\rVert_F^2+\lVert\mathbf Y_B'-\mathbf H^T\mathbf X_A-[\mathbf U_0,\mathbf U_1]\rVert_F^2$ by gradient descent on $\mathbf H$ (eqs. 30-31) with the LS estimates of $\mathbf U_0,\mathbf U_1,\mathbf U_2$ (eqs. 20-22) recomputed each step.
4. **Non-reciprocal channel.** When $|\rho|<1$, $\mathbf U_0$ and the first $n_A-n_B$ columns of $\mathbf U_1$ are public; Alice estimates the remaining part $\mathbf U_\tau$ in closed form from the least-squares solution to the $\mathbf B\to\mathbf A$ relations (eq. 35).

The estimation core in `lib/find_sol_grad.py` (the fixed-point solver, the closed forms, and the cost gradient) is the original numerical module and is left unchanged.
The driver adds the measurement noise, the refinement loop, the $\mathbf U_\tau$ estimator, and the plotting following the equations above.

---

## Results

All figures are produced by `reproduce_paper.py` at the paper's setting $n_A=8,\ n_B=2,\ m_A=128,\ m_B=4$ with 10000 realizations per SNR point (ten times the paper's 1000, for smoother distributions).

<table>
<tr>
<td align="center"><img src="results/fig_U0_errors.jpg" width="400"><br><sub>Squared error in the elements of <b>U<sub>0</sub></b>, before/after refinement (paper Fig. 2).</sub></td>
<td align="center"><img src="results/fig_U1_errors.jpg" width="400"><br><sub>Squared error in the elements of <b>U<sub>1</sub></b> (paper Fig. 3).</sub></td>
</tr>
<tr>
<td align="center"><img src="results/fig_U2_errors.jpg" width="400"><br><sub>Squared error in the elements of <b>U<sub>2</sub></b> (paper Fig. 4).</sub></td>
<td align="center"><img src="results/fig_accept_pct.jpg" width="400"><br><sub>Percentage of realizations accepted by the <b>&lambda; &lt; 1.5</b> test (paper Fig. 5).</sub></td>
</tr>
<tr>
<td align="center"><img src="results/fig_U1_errors_thresholded.jpg" width="400"><br><sub>Squared error in <b>U<sub>1</sub></b> after &lambda;-thresholding (paper Fig. 6).</sub></td>
<td align="center"><img src="results/fig_Utau_errors.jpg" width="400"><br><sub>Non-reciprocal channel: squared error in <b>U<sub>&tau;</sub></b> (paper Fig. 7).</sub></td>
</tr>
</table>

---

## Repository structure

```
.
├── lib/
│   ├── __init__.py
│   ├── find_sol_grad.py        # GPP estimation core: bisection solver, closed-form H/U1/U2, cost gradient
│   ├── estimation_flowchart.png  # figure: Alice's estimation flow, |rho|=1 (from the paper slides)
│   └── skg_framework.png         # figure: the SKG pipeline (from the paper slides)
├── results/                 # generated figures + small arrays (accept_pct.npy, snr_db.npy)
├── reproduce_paper.py       # parallel driver: SNR sweep, noise, refinement, U_tau, plotting
├── requirements.txt
└── README.md
```

---

## Reproducing

```bash
pip install -r requirements.txt
python reproduce_paper.py
```

| preset  | realizations / SNR point | refinement iters | approx. runtime (20 cores) |
|---------|--------------------------|------------------|----------------------------|
| `full`  | 10000                    | 200              | ~2.5 min                   |
| `quick` | 120                      | 150              | a few seconds              |
| `smoke` | 12                       | 40               | ~4 s                       |

Use `--R N` to override the realizations per point (e.g. `--R 1000` for the paper's count).

Useful flags:

```bash
python reproduce_paper.py --preset quick        # coarser, quick check
python reproduce_paper.py --only recip          # reciprocal-channel figures only
python reproduce_paper.py --only nonrecip       # non-reciprocal U_tau figure only
python reproduce_paper.py --workers 8           # cap the process pool
```

The SNR sweep is fixed to the paper's seven points ($20$ to $40$ dB).
Each realization is seeded from `BASE_SEED` plus a per-point, per-realization offset, so the figures are identical regardless of `--workers`.

---

## Citation

```bibtex
@INPROCEEDINGS{10089738,
  author={Hua, Yingbo and Maksud, Ahmed},
  booktitle={2023 57th Annual Conference on Information Sciences and Systems (CISS)}, 
  title={Secret Key Generation from MIMO Channel With or Without Reciprocity}, 
  year={2023},
  volume={},
  number={},
  pages={1-6},
  keywords={Computational modeling;Coherence;Antennas;MIMO communication;Secret key generation;secret key capacity;degree of freedom;channel probing;pre-processing},
  doi={10.1109/CISS56502.2023.10089738}}
```
