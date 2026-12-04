# gamma for `percolation_susceptibility_layers`

## +2.4003 ± 0.0719

95% **[2.32842, 2.47228]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [2.36356, 2.43714] (+2.4003 ± 0.0133, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.042 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.608 averaged over its ranges, a1 = +0.878 refitted at it |
| B_good | 0.0022 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.0277 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (7 scales) and the long run fitted together, 10 scales, gamma free, on 15 ranges weighted by AIC with data cuts: omega1 = +0.6078 ± 0.1733, their weighted average (profiles ± 0.16 ⊕ range ± 0.061), and a1 = +0.8776, refitted at it on the highest-weight range 4..2048 (weight 0.35), whose own fit has chi2 = 3.43 on 6 dof, p = 0.754. The joint fit's own gamma, averaged over the ranges, is +2.4093 ± 0.0126, for comparison only. The pilot refit with gamma pinned had omega1 = 0.6572; the plan's gamma-free pilot fit, 0.6354.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.0153 against a replicate se of 0.0133 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [64, 128, 256, 512, 1024, 2048] |
| n per scale | 108 |
| m0, m, rho | 5, 6, 2.0 |
| replicates | 5 |
| wall clock | 380.1 min |

Cross-checks: the all-points OLS slope gives +2.40035; the eq. (232) fit gives +2.56227.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.0141**, against **0.0296** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
