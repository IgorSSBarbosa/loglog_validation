# gamma for `percolation_tau_leath`

## -0.05487 ± 0.00027

95% **[-0.05514, -0.05460]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [-0.05492, -0.05482] (-0.054872 ± 0.000018, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 5.85e-05 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.896 averaged over its ranges, a1 = -0.122 refitted at it |
| B_good | 1.21e-07 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000212 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (13 scales) and the long run fitted together, 13 scales, gamma free, on 36 ranges weighted by AIC with data cuts: omega1 = +0.8961 ± 0.4233, their weighted average (profiles ± 0.37 ⊕ range ± 0.21), and a1 = -0.1219, refitted at it on the highest-weight range 16..65536 (weight 0.16), whose own fit has chi2 = 6.78 on 9 dof, p = 0.66. The joint fit's own gamma, averaged over the ranges, is -0.05495 ± 0.00026, for comparison only. The pilot refit with gamma pinned had omega1 = 0.9092; the plan's gamma-free pilot fit, 0.7357.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.423) swings B_fs across [1.79e-06, 0.00244] -- a factor of 1.36e+03. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 7.85e-05 against a replicate se of 1.85e-05 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [2048, 4096, 8192, 16384, 32768, 65536] |
| n per scale | 7,542,414 |
| m0, m, rho | 10, 6, 2.0 |
| replicates | 5 |
| wall clock | 438.1 min |

Cross-checks: the all-points OLS slope gives -0.05487; the eq. (232) fit gives -0.05421.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.000108**, against **4.13e-05** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
