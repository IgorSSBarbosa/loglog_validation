# gamma for `percolation_susceptibility_hybrid`

## +1.1792 ± 0.4432

95% **[0.73605, 1.62236]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [1.17437, 1.18405] (+1.1792 ± 0.0017, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.435 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.206 averaged over its ranges, a1 = -0.761 refitted at it |
| B_good | 0.000182 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.00821 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (8 scales) and the long run fitted together, 11 scales, gamma free, on 21 ranges weighted by AIC with data cuts: omega1 = +0.2058 ± 0.1394, their weighted average (profiles ± 0.11 ⊕ range ± 0.09), and a1 = -0.7613, refitted at it on the highest-weight range 8..4096 (weight 0.37), whose own fit has chi2 = 0.988 on 6 dof, p = 0.986. The joint fit's own gamma, averaged over the ranges, is +1.1333 ± 0.0434, for comparison only. The pilot refit with gamma pinned had omega1 = 0.4903; the plan's gamma-free pilot fit, 0.5144.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.139) swings B_fs across [0.138, 2.53] -- a factor of 18.3. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.00757 against a replicate se of 0.00174 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [128, 256, 512, 1024, 2048, 4096] |
| n per scale | 112,644 |
| m0, m, rho | 6, 6, 2.0 |
| replicates | 5 |
| wall clock | 418.4 min |

Cross-checks: the all-points OLS slope gives +1.17921; the eq. (232) fit gives +1.04132.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.00419**, against **0.0039** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
