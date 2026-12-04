# gamma for `erw_urn_gpu`

## +0.5105 ± 0.0196

95% **[0.49090, 0.53005]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [0.50990, 0.51105] (+0.51047 ± 0.00013, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.0191 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.252 averaged over its ranges, a1 = -0.69 refitted at it |
| B_good | 4.88e-07 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000424 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +0.2516 ± 0.1093, their weighted average (profiles ± 0.058 ⊕ range ± 0.092), and a1 = -0.6896, refitted at it on the highest-weight range 32..8388608 (weight 0.11), whose own fit has chi2 = 2.44 on 6 dof, p = 0.875. The joint fit's own gamma, averaged over the ranges, is +0.5111 ± 0.0110, for comparison only. The pilot refit with gamma pinned had omega1 = 0.2511; the plan's gamma-free pilot fit, 0.4105.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.109) swings B_fs across [0.00261, 0.173] -- a factor of 66.1. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 0.000243 against a replicate se of 0.000133 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [4194304, 8388608, 16777216, 33554432, 67108864, 134217728] |
| n per scale | 1,445,696 |
| m0, m, rho | 21, 6, 2.0 |
| replicates | 3 |
| wall clock | 43.6 min |

Cross-checks: the all-points OLS slope gives +0.51047; the eq. (232) fit gives +0.50787.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.000217**, against **0.000231** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
