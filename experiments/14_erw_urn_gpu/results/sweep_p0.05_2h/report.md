# gamma for `erw_urn_gpu`

## +0.500028 ± 0.000050

95% **[0.49998, 0.50008]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `B_fs`.

For comparison, the Student-t replicate interval is [0.50001, 0.50005] (+0.5000276 ± 0.0000043, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 3.8e-05 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 1.03 averaged over its ranges, a1 = -1.01 refitted at it |
| B_good | 3.63e-10 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 1.16e-05 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +1.0299 ± 0.1511, their weighted average (profiles ± 0.12 ⊕ range ± 0.092), and a1 = -1.009, refitted at it on the highest-weight range 16..262144 (weight 0.13), whose own fit has chi2 = 9.59 on 11 dof, p = 0.568. The joint fit's own gamma, averaged over the ranges, is +0.50004 ± 0.00023, for comparison only. The pilot refit with gamma pinned had omega1 = 1.062; the plan's gamma-free pilot fit, 1.304.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **B_fs is not determined by the data.** omega1 sits in an exponent, so moving it by its own +/- 1 se (0.151) swings B_fs across [8.89e-06, 0.000166] -- a factor of 18.7. The bound above uses the central value and can be far too narrow; on this repo's own test of a loose pilot it excluded the truth while printing a tight interval. Deepen the pilot (more replicates, and a ladder reaching down to scales where the correction is still visible) before quoting it.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 3.57e-06 against a replicate se of 4.25e-06 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [8192, 16384, 32768, 65536, 131072, 262144] |
| n per scale | 1,943,205,696 |
| m0, m, rho | 12, 6, 2.0 |
| replicates | 3 |
| wall clock | 134.6 min |

Cross-checks: the all-points OLS slope gives +0.50003; the eq. (232) fit gives +0.49999.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **5.91e-06**, against **7.36e-06** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
