# gamma for `erw_urn_gpu`

## +0.500007 ± 0.000030

95% **[0.49998, 0.50004]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [0.50000, 0.50002] (+0.5000073 ± 0.0000018, t(2) on 3 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 5.71e-06 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 1.01 averaged over its ranges, a1 = -0.246 refitted at it |
| B_good | 1.6e-09 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 2.43e-05 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (11 scales) and the long run fitted together, 17 scales, gamma free, on 78 ranges weighted by AIC with data cuts: omega1 = +1.0078 ± 0.1101, their weighted average (profiles ± 0.097 ⊕ range ± 0.052), and a1 = -0.2463, refitted at it on the highest-weight range 4..262144 (weight 0.13), whose own fit has chi2 = 9.02 on 12 dof, p = 0.701. The joint fit's own gamma, averaged over the ranges, is +0.49999 ± 0.00013, for comparison only. The pilot refit with gamma pinned had omega1 = 0.9775; the plan's gamma-free pilot fit, 0.9241.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **The interval above has no bias term.** It is the scatter of 3 replicates around their own mean, and the plan predicted a finite-size bias of 7.32e-06 against a replicate se of 1.82e-06 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [16384, 32768, 65536, 131072, 262144, 524288] |
| n per scale | 440,251,670 |
| m0, m, rho | 13, 6, 2.0 |
| replicates | 3 |
| wall clock | 53.6 min |

Cross-checks: the all-points OLS slope gives +0.50001; the eq. (232) fit gives +0.50019.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **1.24e-05**, against **3.15e-06** measured as the spread of 3 replicates. A spread from 3 replicates carries ~50% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
