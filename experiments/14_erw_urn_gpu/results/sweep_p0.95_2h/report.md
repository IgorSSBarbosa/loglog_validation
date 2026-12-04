# gamma for `erw_urn_gpu`

## +0.900004 ± 0.000022

95% **[0.89998, 0.90003]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [0.89999, 0.90002] (+0.9000040 ± 0.0000026, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 6.9e-06 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.819 averaged over its ranges, a1 = -0.128 refitted at it |
| B_good | 6.1e-10 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 1.5e-05 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +0.8191 ± 0.2243, their weighted average (profiles ± 0.16 ⊕ range ± 0.16), and a1 = -0.1279, refitted at it on the highest-weight range 4..2097152 (weight 0.09), whose own fit has chi2 = 17.5 on 13 dof, p = 0.176. The joint fit's own gamma, averaged over the ranges, is +0.89993 ± 0.00078, for comparison only. The pilot refit with gamma pinned had omega1 = 0.8916; the plan's gamma-free pilot fit, 0.7744.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.224) swings B_fs across [4.82e-07, 0.000106] -- a factor of 221. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 5.94e-06 against a replicate se of 2.57e-06 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [65536, 131072, 262144, 524288, 1048576, 2097152] |
| n per scale | 259,598,830 |
| m0, m, rho | 15, 6, 2.0 |
| replicates | 3 |
| wall clock | 125.9 min |

Cross-checks: the all-points OLS slope gives +0.90000; the eq. (232) fit gives +0.90000.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **7.66e-06**, against **4.46e-06** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
