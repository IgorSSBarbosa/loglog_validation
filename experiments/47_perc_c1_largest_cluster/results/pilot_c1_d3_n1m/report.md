# gamma for `percolation_c1_gpu`

## +2.5235 ± 0.0013

95% **[2.52227, 2.52483]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [2.52328, 2.52382] (+2.523549 ± 0.000097, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.00051 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 2.35 averaged over its ranges, a1 = -1.34 refitted at it |
| B_good | 1.59e-06 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000766 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (6 scales) and the long run fitted together, 8 scales, gamma free, on 6 ranges weighted by AIC with data cuts: omega1 = +2.3483 ± 0.1612, their weighted average (profiles ± 0.14 ⊕ range ± 0.072), and a1 = -1.337, refitted at it on the highest-weight range 4..256 (weight 0.41), whose own fit has chi2 = 0.468 on 3 dof, p = 0.926. The joint fit's own gamma, averaged over the ranges, is +2.52274 ± 0.00019, for comparison only. The pilot refit with gamma pinned had omega1 = 2.757; the plan's gamma-free pilot fit, 2.354.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.000456 against a replicate se of 9.73e-05 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [16, 32, 64, 128, 256, 512] |
| n per scale | 121,026 |
| m0, m, rho | 3, 6, 2.0 |
| replicates | 5 |
| wall clock | 361.6 min |

Cross-checks: the all-points OLS slope gives +2.52355; the eq. (232) fit gives +2.52308.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.000391**, against **0.000218** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
