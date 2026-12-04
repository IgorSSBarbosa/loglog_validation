# gamma for `erw_urn_gpu`

## +0.70020 ± 0.00082

95% **[0.69938, 0.70102]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [0.70006, 0.70034] (+0.700201 ± 0.000032, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.000667 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.425 averaged over its ranges, a1 = -0.398 refitted at it |
| B_good | 6.46e-08 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.000155 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +0.4245 ± 0.1191, their weighted average (profiles ± 0.088 ⊕ range ± 0.08), and a1 = -0.3983, refitted at it on the highest-weight range 1024..67108864 (weight 0.10), whose own fit has chi2 = 3.84 on 5 dof, p = 0.573. The joint fit's own gamma, averaged over the ranges, is +0.6997 ± 0.0049, for comparison only. The pilot refit with gamma pinned had omega1 = 0.4535; the plan's gamma-free pilot fit, 0.5035.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.119) swings B_fs across [9.57e-05, 0.00504] -- a factor of 52.7. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 6.03e-05 against a replicate se of 3.22e-05 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [2097152, 4194304, 8388608, 16777216, 33554432, 67108864] |
| n per scale | 7,633,510 |
| m0, m, rho | 20, 6, 2.0 |
| replicates | 3 |
| wall clock | 120.8 min |

Cross-checks: the all-points OLS slope gives +0.70020; the eq. (232) fit gives +0.70012.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **7.88e-05**, against **5.58e-05** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
