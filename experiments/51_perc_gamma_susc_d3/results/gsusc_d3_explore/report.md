# gamma for `percolation_susceptibility_explore`

## +1.7867 ± 0.0389

95% **[1.74785, 1.82558]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [1.78049, 1.79294] (+1.7867 ± 0.0022, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.0176 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.541 averaged over its ranges, a1 = +0.255 refitted at it |
| B_good | 0.0011 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.0201 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (6 scales) and the long run fitted together, 10 scales, gamma free, on 15 ranges weighted by AIC with data cuts: omega1 = +0.5414 ± 0.3224, their weighted average (profiles ± 0.28 ⊕ range ± 0.15), and a1 = +0.2545, refitted at it on the highest-weight range 4..2048 (weight 0.29), whose own fit has chi2 = 3.02 on 6 dof, p = 0.807. The joint fit's own gamma, averaged over the ranges, is +1.8007 ± 0.0150, for comparison only. The pilot refit with gamma pinned had omega1 = 0.812; the plan's gamma-free pilot fit, 0.4254.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.322) swings B_fs across [0.0032, 0.15] -- a factor of 46.7. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.0112 against a replicate se of 0.00224 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [64, 128, 256, 512, 1024, 2048] |
| n per scale | 213,343 |
| m0, m, rho | 5, 6, 2.0 |
| replicates | 5 |
| wall clock | 602.7 min |

Cross-checks: the all-points OLS slope gives +1.78672; the eq. (232) fit gives +1.68724.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.0103**, against **0.00502** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
