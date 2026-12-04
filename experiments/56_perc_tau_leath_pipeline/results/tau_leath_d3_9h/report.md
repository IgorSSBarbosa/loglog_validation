# gamma for `percolation_tau_leath`

## -0.1894 ± 0.0011

95% **[-0.19041, -0.18829]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [-0.18993, -0.18877] (-0.18935 ± 0.00021, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.000248 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.695 averaged over its ranges, a1 = -0.24 refitted at it |
| B_good | 1.77e-06 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000808 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (13 scales) and the long run fitted together, 15 scales, gamma free, on 55 ranges weighted by AIC with data cuts: omega1 = +0.6945 ± 0.1784, their weighted average (profiles ± 0.15 ⊕ range ± 0.1), and a1 = -0.2399, refitted at it on the highest-weight range 16..262144 (weight 0.24), whose own fit has chi2 = 11 on 11 dof, p = 0.446. The joint fit's own gamma, averaged over the ranges, is -0.18949 ± 0.00055, for comparison only. The pilot refit with gamma pinned had omega1 = 0.7302; the plan's gamma-free pilot fit, 0.6576.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.178) swings B_fs across [4.18e-05, 0.00157] -- a factor of 37.6. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.00015 against a replicate se of 0.000208 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [8192, 16384, 32768, 65536, 131072, 262144] |
| n per scale | 5,714,618 |
| m0, m, rho | 12, 6, 2.0 |
| replicates | 5 |
| wall clock | 520.0 min |

Cross-checks: the all-points OLS slope gives -0.18935; the eq. (232) fit gives -0.18926.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.000412**, against **0.000465** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
