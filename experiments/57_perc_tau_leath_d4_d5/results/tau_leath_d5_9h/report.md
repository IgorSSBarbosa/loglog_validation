# gamma for `percolation_tau_leath`

## -0.4150 ± 0.0255

95% **[-0.44046, -0.38948]** -- article eq. (720), Theorem thm:wilson. A **bound** on |gamma_hat - gamma|, so it overcovers, and unlike the replicate interval below it carries the finite-size bias. Dominated by `se_term`.

For comparison, the Student-t replicate interval is [-0.42081, -0.40914] (-0.4150 ± 0.0021, t(4) on 5 replicates). It is **scatter only**: a finite-size bias shifts every replicate the same way, so no number of them reveals it, and that interval can exclude the truth while looking tight. This repo has measured it doing exactly that.

| term | value | what it is |
|---|---|---|
| B_fs | 0.0112 | finite-size bias, from the pilot and the long run in one AIC range fit, omega1 = 0.3 averaged over its ranges, a1 = -0.525 refitted at it |
| B_good | 0.000515 | Taylor remainder of the log on the good event (lem:Q-prob b) |
| 1.96·sigma_se | 0.0138 | the only random term; sigma_se is a closed form, so no t widening |

Both intervals are correct; they answer different questions. This one BOUNDS scatter and bias together and therefore overcovers. The replicate interval measures SCATTER alone and has no bias term, so it is the tighter of the two whenever the bias is real. Disagreement between them is informative, not alarming -- it is the size of the bias.

B_fs comes from the pilot (13 scales) and the long run fitted together, 19 scales, gamma free, on 105 ranges weighted by AIC with data cuts: omega1 = +0.2995 ± 0.0467, their weighted average (profiles ± 0.039 ⊕ range ± 0.026), and a1 = -0.5251, refitted at it on the highest-weight range 16..16777216 (weight 0.34), whose own fit has chi2 = 8.48 on 15 dof, p = 0.903. The joint fit's own gamma, averaged over the ranges, is -0.4165 ± 0.0026, for comparison only. The pilot refit with gamma pinned had omega1 = 0.3185; the plan's gamma-free pilot fit, 0.3153.

> Incomplete bound: the omega2 piece of B_fs (needs phi_plus). A bound missing a term is not a bound -- the half-width above is a LOWER estimate of the true one.

> **The interval above has no bias term.** It is the scatter of 5 replicates around their own mean, and the plan predicted a finite-size bias of 0.00154 against a replicate se of 0.0021 -- comparable or larger. A bias shifts every replicate the same way, so no number of them reveals it, and the interval can exclude the truth while looking tight. Deepen `m0` (raise the budget, or re-plan on a better pilot) if this matters.

![log-log](plot.png)

The eq. (232) fit behind `omega1` and `a1`, drawn in the rung index. The line above is the eq. (526) estimate; this is the four-parameter curve the finite-size bias is read from:

![eq. (232) fit](fit.png)

## How it was measured

| | |
|---|---|
| estimator | article eq. (523)-(526), closed-form weights |
| scales | [524288, 1048576, 2097152, 4194304, 8388608, 16777216] |
| n per scale | 1,551,466 |
| m0, m, rho | 18, 6, 2.0 |
| replicates | 5 |
| wall clock | 474.6 min |

Cross-checks: the all-points OLS slope gives -0.41497; the eq. (232) fit gives -0.41604.

The closed-form sd of a single estimate (thm:CLT / eq:wilson, `sqrt(12*sigma_inf2/(n*m(m^2-1)))/log(rho)`, no replicates involved) is **0.00704**, against **0.0047** measured as the spread of 5 replicates. A spread from 5 replicates carries ~35% relative sd of its own, so treat a factor-of-two disagreement as uninformative and only a persistent one as real.

Full constants and their provenance: `details.md`.
