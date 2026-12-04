# gamma for `erw_urn_gpu`

## +0.5602 ± 0.0097

95% **[0.55047, 0.56990]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [0.55957, 0.56080] (+0.56018 ± 0.00014, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.00931 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.33 averaged over its ranges, a1 = -1.42 refitted at it |
| B_good | 4.45e-07 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000406 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +0.3301 ± 0.2710, their weighted average (profiles ± 0.19 ⊕ range ± 0.19), and a1 = -1.419, refitted at it on the highest-weight range 2048..134217728 (weight 0.11), whose own fit has chi2 = 3.48 on 4 dof, p = 0.48. The joint fit's own gamma, averaged over the ranges, is +0.5669 ± 0.0172, for comparison only. The pilot refit with gamma pinned had omega1 = 0.2832; the plan's gamma-free pilot fit, 0.4071.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.271) swings B_fs across [8.96e-05, 2.96] -- a factor of 3.3e+04. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 0.000258 against a replicate se of 0.000144 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [4194304, 8388608, 16777216, 33554432, 67108864, 134217728] |
| n per scale | 1,523,686 |
| m0, m, rho | 21, 6, 2.0 |
| replicates | 3 |
| wall clock | 44.9 min |

Cross-checks: the all-points OLS slope gives +0.56018; the eq. (232) fit gives +0.55901.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.000207**, against **0.000249** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
