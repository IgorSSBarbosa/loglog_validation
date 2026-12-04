# gamma for `percolation_c1_gpu`

## +1.89590 ± 0.00020

95% **[1.89571, 1.89610]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [1.89585, 1.89596] (+1.895905 ± 0.000020, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 7.56e-05 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 1.56 averaged over its ranges, a1 = -0.161 refitted at it |
| B_good | 4.17e-08 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000124 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (6 scales) and the long run fitted together, 9 scales, gamma free, on 10 ranges weighted by AIC with data cuts: omega1 = +1.5625 ± 0.4038, their weighted average (profiles ± 0.31 ⊕ range ± 0.25), and a1 = -0.1611, refitted at it on the highest-weight range 8..256 (weight 0.27), whose own fit has chi2 = 0.542 on 2 dof, p = 0.762. The joint fit's own gamma, averaged over the ranges, is +1.895823 ± 0.000054, for comparison only. The pilot refit with gamma pinned had omega1 = 1.655; the plan's gamma-free pilot fit, 1.423.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.404) swings B_fs across [1.25e-05, 0.000486] -- a factor of 38.8. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 8.62e-05 against a replicate se of 1.98e-05 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [64, 128, 256, 512, 1024, 2048] |
| n per scale | 1,242,215 |
| m0, m, rho | 5, 6, 2.0 |
| replicates | 5 |
| wall clock | 126.2 min |

Cross-checks: the all-points OLS slope gives +1.89590; the eq. (232) fit gives +1.89216.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **6.31e-05**, against **4.43e-05** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
