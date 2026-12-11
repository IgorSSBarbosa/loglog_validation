"""Family of truncated expansions of E|S_n| for the simple random walk.

Deterministic, no simulation, no estimator: this only draws the closed form of the
article's Theorem thm:srw_expansion (Supplementary section appendix-SimpleRandomWalk,
main.tex ~l.4180),

    E|S_n| = a_0 n^{1/2} exp( sum_{j>=1} a_j n^{-omega_j} ),
    a_0 = sqrt(2/pi),  omega_j = 2j-1,  a_j = (1-4^j) B_{2j} / (2j(2j-1)),

and the partial products

    f_J(n) = a_0 sqrt(n) exp( sum_{j=1}^{J} a_j n^{-omega_j} ),   J = 0, 1, 2, ...

against the exact value E|S_{2L}| = 2^{1-2L} L binom(2L, L) (Lemma lem:srw_exact),
evaluated on even n only (E|S_{2L-1}| = E|S_{2L}|, Remark rmk:srw_odd).

Numeric checks, run before anything is drawn (script exits non-zero on failure):
  C1  a_1..a_4 reproduce the article's listed -1/4, 1/24, -1/20, 17/112 exactly.
  C2  For each J, (f_J(n)/E|S_n| - 1) * n^{omega_{J+1}} -> a_{J+1}: at n = 2^12 the
      ratio agrees with a_{J+1} to relative tolerance 1e-3.

Usage:  python3 experiments/01_srw/plot_expansion_family.py [--jmax 5] [--nmax-exp 12]
Output (overwritten on rerun), in experiments/01_srw/images/:
  expansion_family_factor.png  f_J(n)/(a_0 sqrt n) vs n, with exact points
  expansion_family_error.png   |f_J/E|S_n| - 1| vs n, with predicted |a_{J+1}| n^{-omega_{J+1}}
  expansion_family_slope.png   log2(f(2n)/f(n)) vs n (the rho=2 log-log slope)
"""
import argparse
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

getcontext().prec = 80
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
HERE = Path(__file__).resolve().parent


def bernoulli(nmax):
    """B_0..B_nmax as exact Fractions (B_1 = -1/2 convention; only even ones used)."""
    B = [Fraction(0)] * (nmax + 1)
    B[0] = Fraction(1)
    for m in range(1, nmax + 1):
        B[m] = -sum(comb(m + 1, k) * B[k] for k in range(m)) / (m + 1)
    return B


def coefficients(jmax):
    B = bernoulli(2 * jmax)
    return [None] + [(1 - 4**j) * B[2 * j] / (2 * j * (2 * j - 1)) for j in range(1, jmax + 1)]


def exact_log_correction(n):
    """log( E|S_n| / (a_0 sqrt n) ) for even n, to ~70 digits."""
    L = n // 2
    mean = Decimal(L * comb(2 * L, L)) / Decimal(2 ** (2 * L - 1))
    a0 = (Decimal(2) / PI).sqrt()
    return (mean / (a0 * Decimal(n).sqrt())).ln()


def partial_log_correction(n, a, J):
    """sum_{j=1}^{J} a_j n^{-(2j-1)} in Decimal."""
    n = Decimal(n)
    return sum((Decimal(a[j].numerator) / Decimal(a[j].denominator)) * n ** (-(2 * j - 1))
               for j in range(1, J + 1)) if J else Decimal(0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jmax", type=int, default=5, help="largest J drawn (f_0..f_J)")
    p.add_argument("--nmax-exp", type=int, default=12, help="largest n is 2^this")
    args = p.parse_args()
    J_MAX, NMAX = args.jmax, 2**args.nmax_exp

    a = coefficients(J_MAX + 1)

    # ---- C1: coefficients agree with the article's printed expansion -------------
    listed = [Fraction(-1, 4), Fraction(1, 24), Fraction(-1, 20), Fraction(17, 112)]
    ok1 = all(a[j] == listed[j - 1] for j in range(1, 5))
    print("C1 coefficients a_j:", ", ".join(f"a_{j}={a[j]}" for j in range(1, J_MAX + 2)),
          "->", "PASS" if ok1 else "FAIL")

    # ---- exact reference on even n ----------------------------------------------
    n_even = np.arange(2, NMAX + 1, 2)
    c_exact = {int(n): exact_log_correction(int(n)) for n in n_even}

    # rel_err[J][n] = f_J(n)/E|S_n| - 1 = expm1(partial - exact), computed in Decimal
    rel_err = {}
    for J in range(J_MAX + 1):
        rel_err[J] = np.array([float((partial_log_correction(int(n), a, J) - c_exact[int(n)]).exp() - 1)
                               for n in n_even])

    # ---- C2: leading error term is a_{J+1} n^{-omega_{J+1}} -------------------------
    ok2 = True
    for J in range(J_MAX + 1):
        w = 2 * (J + 1) - 1
        ratio = -rel_err[J][-1] * NMAX**w   # f_J/E - 1 ~ -(a_{J+1} n^{-w})
        target = float(a[J + 1])
        good = abs(ratio / target - 1) < 1e-3
        ok2 &= good
        print(f"C2 J={J}: -(f_J/E-1)*n^{w} at n={NMAX}: {ratio:+.6g}  vs a_{J+1}={target:+.6g}"
              f"  -> {'PASS' if good else 'FAIL'}")
    if not (ok1 and ok2):
        sys.exit("numeric checks failed; not plotting")

    # ---- figure ----------------------------------------------------------------
    a0 = float((Decimal(2) / PI).sqrt())
    af = [None] + [float(x) for x in a[1:]]
    n_cont = np.geomspace(1, NMAX, 2000)

    def f(n, J):
        s = sum(af[j] * n ** (-(2 * j - 1)) for j in range(1, J + 1)) if J else 0.0
        return a0 * np.sqrt(n) * np.exp(s)

    exact = np.array([a0 * np.sqrt(n) * float(c_exact[int(n)].exp()) for n in n_even])
    colors = plt.cm.viridis(np.linspace(0, 0.9, J_MAX + 1))

    def label(J):
        if J == 0:
            return r"$f_0=a_0\sqrt{n}$"
        return rf"$f_{J}$: $+\,a_{J}n^{{-{2*J-1}}}$" if J > 1 else r"$f_1=a_0\sqrt{n}\,e^{a_1 n^{-1}}$"

    outs = []

    def new_axes():
        fig, ax = plt.subplots(figsize=(7, 5.2))
        return fig, ax

    def save(fig, name):
        fig.tight_layout()
        out = HERE / "images" / name
        fig.savefig(out, dpi=150)
        plt.close(fig)
        outs.append(out)

    fig, ax0 = new_axes()

    # (a) the finite-size factor f_J(n) / (a_0 sqrt n)
    for J in range(J_MAX + 1):
        ax0.plot(n_cont, f(n_cont, J) / (a0 * np.sqrt(n_cont)), color=colors[J], label=label(J))
    ax0.plot(n_even[:40], exact[:40] / (a0 * np.sqrt(n_even[:40])), "o", ms=4, color="crimson",
               mfc="none", label=r"exact $\mathbb{E}|S_n|$ (even $n$)")
    ax0.set(xscale="log", xlim=(1, 100), ylim=(0.6, 1.05), xlabel="$n$",
              ylabel=r"$f_J(n)\,/\,(a_0\sqrt{n})$",
              title="finite-size factor of each truncation $f_J$")
    ax0.axhline(1, color="gray", lw=0.6)
    ax0.legend(fontsize=8, loc="lower right")
    save(fig, "expansion_family_factor.png")

    fig, ax1 = new_axes()
    # (b) relative error vs exact, with the predicted |a_{J+1}| n^{-omega_{J+1}}
    for J in range(J_MAX + 1):
        e = np.abs(rel_err[J])
        ax1.plot(n_even, np.where(e > 0, e, np.nan), color=colors[J], label=f"$J={J}$")
        ax1.plot(n_even, abs(af[J + 1]) * n_even ** (-(2 * J + 1.0)), ":", color=colors[J], lw=1)
    ax1.set(xscale="log", yscale="log", xlabel="$n$ (even)", ylim=(1e-40, 1),
              ylabel=r"$|f_J(n)/\mathbb{E}|S_n| - 1|$",
              title=r"error of $f_J$; dotted: $|a_{J+1}|\,n^{-\omega_{J+1}}$")
    ax1.legend(fontsize=8, loc="lower left", ncol=2)
    save(fig, "expansion_family_error.png")

    fig, ax2 = new_axes()
    # (c) two-point slope with rho = 2: what the log-log plot sees, -> gamma = 1/2
    n2 = 2 ** np.arange(1, args.nmax_exp)
    for J in range(J_MAX + 1):
        ax2.plot(n2, np.log2(f(2.0 * n2, J) / f(1.0 * n2, J)), "-", marker=".", color=colors[J],
                   label=f"$J={J}$")
    ex = {int(n): v for n, v in zip(n_even, exact)}
    ax2.plot(n2, [np.log2(ex[2 * int(n)] / ex[int(n)]) for n in n2], "o", ms=6, mfc="none",
               color="crimson", label="exact")
    ax2.axhline(0.5, color="gray", lw=0.6)
    ax2.set(xscale="log", xlabel="$n$", ylim=(0.49, 0.62),
              ylabel=r"$\log_2(f(2n)/f(n))$",
              title=r"local slope between $n$ and $2n$ ($\to\gamma=1/2$)")
    ax2.legend(fontsize=8)
    save(fig, "expansion_family_slope.png")
    for out in outs:
        print("wrote", out)

if __name__ == "__main__":
    main()
