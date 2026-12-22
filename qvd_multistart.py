"""Symmetric pure-strategy Nash equilibria in the noisy QVD.

Noise is identical, independent, local, and acts between J and the strategies.
Run with: python qvd_multistart.py
Dependencies: numpy, scipy
Edit the configuration in main() to choose structured and/or multistart searches.
All reported equilibria are numerical checks of unrestricted unilateral deviations.
"""

import csv
from fractions import Fraction
from itertools import product
from math import comb, gcd
from pathlib import Path

import numpy as np
from scipy.optimize import root

# Basis from the paper: I, iZ, iY.
B = np.array([[[1, 0], [0, 1]],
              [[1j, 0], [0, -1j]],
              [[0, 1], [-1, 0]]], dtype=complex)


def U(v):
    return np.einsum("i,ijk->jk", v, B)


def resource_coefficients(n, gamma, channel, strength):
    """d[w] is per basis string, not the total mass of weight w."""
    if n < 2 or not 0 <= gamma <= np.pi / 2 or not 0 <= strength <= 1:
        raise ValueError("Require n >= 2, 0 <= gamma <= pi/2, strength in [0,1].")

    w = np.arange(n + 1)
    c2, s2 = np.cos(gamma / 2)**2, np.sin(gamma / 2)**2
    zeta0 = -(-1j)**(n + 1) * np.sin(gamma) / 2

    if channel == "dephasing":           # strength = eta (retained coherence)
        d = np.zeros(n + 1)
        d[0], d[n] = c2, s2
        zeta = zeta0 * strength**n
    elif channel == "amplitude_damping": # strength = lambda (decay probability)
        d = s2 * strength**(n - w) * (1 - strength)**w
        d[0] += c2
        zeta = zeta0 * (1 - strength)**(n / 2)
    elif channel == "depolarizing":      # strength = delta (depolarization)
        q, r = strength / 2, 1 - strength / 2
        d = c2 * q**w * r**(n - w) + s2 * q**(n - w) * r**w
        zeta = zeta0 * (1 - strength)**n
    else:
        raise ValueError("Unknown channel.")

    assert np.isclose(sum(comb(n, k) * d[k] for k in range(n + 1)), 1)
    assert abs(zeta)**2 <= d[0] * d[n] + 1e-12
    return d, zeta


def classical_payoff(n, ya, t):
    # ya = measured bit of player a; t = total measured Hamming weight.
    # Measured 0 means volunteer; number of volunteers is n - t.
    k = n - t
    return 0.0 if k == 0 else (2 - 1 / k if ya == 0 else 2.0)


class QVD:
    """One fixed (n, gamma, channel, strength) symmetric game."""

    def __init__(self, n, gamma, channel, strength):
        self.n = n
        self.gamma = gamma
        self.d, self.zeta = resource_coefficients(n, gamma, channel, strength)
        self.c, self.s = np.cos(gamma / 2), np.sin(gamma / 2)

        # Group identical trace terms by input and output bit counts.
        # xa, ya: input and output bit of the representative player.
        # k: number of opponent input 1s.
        # l: output 1s among opponent input 0s.
        # m: output 1s among opponent input 1s.
        rows, weights = [], []
        for xa in (0, 1):
            for k in range(n):
                if self.d[xa + k] == 0:
                    continue
                for ya in (0, 1):
                    for l in range(n - k):
                        for m in range(k + 1):
                            p = classical_payoff(n, ya, ya + l + m)
                            rows.append((xa, k, ya, l, m))
                            weights.append(self.d[xa + k] * comb(n - 1, k)
                                           * comb(n - 1 - k, l) * comb(k, m) * p)
        self.rows = np.asarray(rows, dtype=int).T
        self.weights = np.asarray(weights)

        # Coherence terms: inputs 0^n and 1^n, same measured output.
        self.coh0 = np.array([(0, 0, ya, t, 0)
                              for ya in (0, 1) for t in range(n)]).T
        self.coh1 = np.array([(1, n - 1, ya, 0, t)
                              for ya in (0, 1) for t in range(n)]).T
        self.coh_weights = np.array([comb(n - 1, t)
                                     * classical_payoff(n, ya, ya + t)
                                     for ya in (0, 1) for t in range(n)])

    def amplitudes(self, v, rows):
        """Columns i = <y| J^dagger G_(a,i) |x>, grouped by bit counts."""
        xa, k, ya, l, m = rows
        u = U(v)
        z = self.n - 1 - k

        # <y|G_(a,i)|x> and <bar(y)|G_(a,i)|x>.
        g = (u[0, 0]**(z-l) * u[1, 0]**l
             * u[0, 1]**(k-m) * u[1, 1]**m)
        gbar = (u[0, 0]**l * u[1, 0]**(z-l)
                * u[0, 1]**m * u[1, 1]**(k-m))
        g = g[:, None] * B[:, ya, xa].T
        gbar = gbar[:, None] * B[:, 1-ya, xa].T

        # J^dagger = cos(gamma/2) I + i sin(gamma/2) Y^(tensor n).
        # <y|Y^(tensor n)|bar(y)> = i^n (-1)^(n-wt(y)).
        phase = (1j)**(self.n + 1) * (-1.0)**(self.n - ya - l - m)
        return self.c * g + self.s * phase[:, None] * gbar

    def payoff_matrix(self, v):
        """M_ij(v) = Re Tr[rho_E G_i^dagger J Pi J^dagger G_j]."""
        a = self.amplitudes(v, self.rows)
        h = a.conj().T @ (self.weights[:, None] * a)

        if self.zeta != 0:
            a0 = self.amplitudes(v, self.coh0)
            a1 = self.amplitudes(v, self.coh1)
            cross = self.zeta * (a1.conj().T @ (self.coh_weights[:, None] * a0))
            h += cross + cross.conj().T

        M = h.real
        return (M + M.T) / 2  # Suppress floating-point asymmetry only.

    def residual(self, unknowns):
        """Four equations in (v1, v2, v3, mu); do not normalize v here."""
        v, mu = unknowns[:3], unknowns[3]
        M = self.payoff_matrix(v)
        return np.r_[M @ v - mu * v, v @ v - 1]


def canonical_vector(v):
    """Identify v and -v, which differ by an irrelevant global phase."""
    v = v / np.linalg.norm(v)
    return v if v[np.argmax(np.abs(v))] >= 0 else -v


def strategy_angles(v):
    # Returns angles within the domains used in the paper.
    r = np.hypot(v[0], v[1])
    theta = (2 * np.arctan2(v[2], r)) % (4 * np.pi)
    phi = np.arctan2(v[1], v[0]) % (2 * np.pi) if r > 1e-12 else 0.0
    # Round away numerical artifacts at the periodic endpoints.
    if abs(theta - 4 * np.pi) < 1e-12:
        theta = 0.0
    if abs(phi - 2 * np.pi) < 1e-12:
        phi = 0.0
    return theta, phi


def equilibrium_metrics(game, v, tol=1e-8):
    """Check the full unilateral Nash criterion, not only stationarity."""
    v = canonical_vector(v)
    M = game.payoff_matrix(v)
    if not np.all(np.isfinite(M)):
        return None
    eigenvalues = np.linalg.eigvalsh(M)
    payoff = float(v @ M @ v)
    gain = float(eigenvalues[-1] - payoff)
    residual = float(np.linalg.norm(M @ v - payoff * v))
    if gain > tol or residual > tol or not np.isfinite(gain + residual):
        return None
    theta, phi = strategy_angles(v)
    return dict(v=v, theta=theta, phi=phi, payoff=payoff,
                gain=max(0.0, gain), residual=residual,
                gap=float(eigenvalues[-1]-eigenvalues[-2]))


def same_strategy(v, w, tol=1e-5):
    """Compare physical strategies modulo global sign."""
    return min(np.linalg.norm(v-w), np.linalg.norm(v+w)) < tol


def find_equilibria(game, n_random=200, seed=42, tol=1e-8, merge_tol=1e-5):
    rng = np.random.default_rng(seed)
    # Deterministic phase candidates (including Q and A for even n) and axes.
    starts = [np.array([np.cos(k*np.pi/game.n), np.sin(k*np.pi/game.n), 0.0])
              for k in range(game.n)]
    starts.extend(np.eye(3))
    starts.extend(rng.normal(size=(n_random, 3)))

    equilibria, stationary = [], 0
    for start in starts:
        v0 = canonical_vector(start)
        mu0 = float(v0 @ game.payoff_matrix(v0) @ v0)
        with np.errstate(over="ignore", invalid="ignore"):
            sol = root(game.residual, np.r_[v0, mu0], method="hybr",
                       options={"xtol": 1e-10, "maxfev": 500})
            raw_residual = game.residual(sol.x)

        # Test the equations themselves, not merely the solver's status.
        if not np.all(np.isfinite(sol.x)) or not np.all(np.isfinite(raw_residual)):
            continue
        if np.linalg.norm(raw_residual, np.inf) > tol:
            continue
        if np.linalg.norm(sol.x[:3]) < 1e-12:
            continue
        stationary += 1

        result = equilibrium_metrics(game, sol.x[:3], tol)
        if result is None:
            continue
        if any(same_strategy(result["v"], e["v"], merge_tol) for e in equilibria):
            continue
        equilibria.append(result)

    return sorted(equilibria, key=lambda e: -e["payoff"]), stationary


# ------------------------------------------------------------------
# Structured strategies and exact-candidate rechecking
# ------------------------------------------------------------------


def vector_from_angles(theta, phi):
    """Paper's strategy vector; angles expressed in radians."""
    return np.array([np.cos(theta/2)*np.cos(phi),
                     np.cos(theta/2)*np.sin(phi),
                     np.sin(theta/2)])


def rational_multiples(max_denominator, high):
    """Reduced fractions in [0, high], sorted and deduplicated."""
    return sorted({Fraction(p, q) for q in range(1, max_denominator+1)
                   for p in range(high*q+1)})


def structured_candidates(n, max_denominator=8, max_ratio=2, max_radical=2):
    """Finite catalogue of simple strategies, deduplicated modulo global sign.

    Angles are exact rational multiples of pi (evaluated in float64), with
    theta/pi in [0,1] and phi/pi in [0,2). This subset represents all physical
    angle strategies modulo global sign; restricting denominators is deliberate.
    Q, A and every k*pi/n phase are included even for n > max_denominator.
    Also include normalized integer ratios and signed square-root ratios.
    """
    if max_denominator < 1 or max_ratio < 0 or max_radical < 0:
        raise ValueError("Require max_denominator >= 1 and nonnegative ratio limits.")

    catalogue = {}

    def add(v, label):
        v = canonical_vector(np.asarray(v, dtype=float))
        # Sign-invariant hash; rounding only deduplicates representations.
        a = tuple(np.round(v, 12))
        b = tuple(np.round(-v, 12))
        key = min(a, b)
        if key not in catalogue:
            catalogue[key] = {"v": v, "labels": []}
        if label not in catalogue[key]["labels"]:
            catalogue[key]["labels"].append(label)

    def add_angles(t, p):
        add(vector_from_angles(float(t)*np.pi, float(p)*np.pi),
            f"theta={t}*pi; phi={p}*pi")

    # Explicitly include the player-dependent phase family.
    for k in range(n):
        add_angles(Fraction(0), Fraction(k, n))
    add_angles(Fraction(0), Fraction(1, 2))  # A

    theta_values = rational_multiples(max_denominator, 1)
    phi_values = rational_multiples(max_denominator, 2)
    for t in theta_values:
        # At theta=0, phases differing by pi are globally equivalent.
        # At theta=pi, phi is immaterial.
        phases = [Fraction(0)] if t == 1 else [
            p for p in phi_values if p < (1 if t == 0 else 2)]
        for p in phases:
            add_angles(t, p)

    for a, b, c in product(range(-max_ratio, max_ratio+1), repeat=3):
        if (a, b, c) == (0, 0, 0) or gcd(gcd(abs(a), abs(b)), abs(c)) != 1:
            continue
        # Choose a sign convention for readable ratio labels.
        if next(x for x in (a, b, c) if x != 0) < 0:
            continue
        add([a, b, c], f"({a},{b},{c})/sqrt({a*a+b*b+c*c})")

    for a, b, c in product(range(-max_radical, max_radical+1), repeat=3):
        if (a, b, c) == (0, 0, 0) or gcd(gcd(abs(a), abs(b)), abs(c)) != 1:
            continue
        if next(x for x in (a, b, c) if x != 0) < 0:
            continue
        v = np.sign([a,b,c]) * np.sqrt(np.abs([a,b,c]))
        add(v, f"signed_sqrt({a},{b},{c})/sqrt({abs(a)+abs(b)+abs(c)})")

    return list(catalogue.values())


def label_result(result, candidate, source):
    result = dict(result)
    result.update(clean=candidate is not None, source=source,
                  label=candidate["labels"][0] if candidate else "",
                  aliases=" | ".join(candidate["labels"]) if candidate else "")
    return result


def find_structured_equilibria(game, candidates, tol=1e-8):
    """Test prescribed vectors directly; the nonlinear solver cannot move them."""
    found = []
    for candidate in candidates:
        metrics = equilibrium_metrics(game, candidate["v"], tol)
        if metrics is not None:
            found.append(label_result(metrics, candidate, "structured"))
    return sorted(found, key=lambda e: -e["payoff"])


def recognize_clean_root(game, root_v, candidates, tol=1e-8, snap_tol=1e-6):
    """Recognize a nearby catalogue vector and recheck the prescribed vector.

    Proximity alone is NOT acceptance. This evaluates the original Nash
    criterion at the prescribed vector, even when the root is accurate.
    """
    if not candidates:
        return None
    vectors = np.array([c["v"] for c in candidates])
    root_v = canonical_vector(root_v)
    distances = np.minimum(np.linalg.norm(vectors-root_v, axis=1),
                           np.linalg.norm(vectors+root_v, axis=1))
    for idx in np.argsort(distances):
        if distances[idx] > snap_tol:
            break
        candidate = candidates[idx]
        metrics = equilibrium_metrics(game, candidate["v"], tol)
        if metrics is not None:
            return label_result(metrics, candidate, "root+verified_snap")
    return None


def search_equilibria(game, candidates, search_mode="both", n_random=100,
                     seed=42, tol=1e-8, merge_tol=1e-5, snap_tol=1e-6):
    """Combine direct structured search and/or unrestricted multistart."""
    if search_mode not in ("structured", "multistart", "both"):
        raise ValueError("search_mode must be structured, multistart, or both.")

    found = (find_structured_equilibria(game, candidates, tol)
             if search_mode in ("structured", "both") else [])
    structured_hits = len(found)
    stationary = 0
    if search_mode in ("multistart", "both"):
        roots, stationary = find_equilibria(game, n_random, seed, tol, merge_tol)
        for eq in roots:
            snap = recognize_clean_root(game, eq["v"], candidates, tol, snap_tol)
            result = snap if snap is not None else label_result(eq, None, "multistart")
            duplicate_index = next((i for i, e in enumerate(found)
                                    if same_strategy(result["v"], e["v"], merge_tol)), None)
            if duplicate_index is None:
                found.append(result)
            elif snap is not None and found[duplicate_index]["source"] == "structured":
                found[duplicate_index]["source"] = "structured+multistart"
            elif snap is not None and not found[duplicate_index]["clean"]:
                found[duplicate_index] = snap

    return sorted(found, key=lambda e: (not e["clean"], -e["payoff"])), {
        "catalogue_size": len(candidates),
        "structured_tested": len(candidates) if search_mode in ("structured", "both") else 0,
        "structured_hits": structured_hits,
        "stationary_root_hits": stationary,
        "clean_equilibria": sum(e["clean"] for e in found),
        "total_equilibria": len(found),
    }


# ------------------------------------------------------------------
# Parameter sweep and CSV output
# ------------------------------------------------------------------


def run_sweep(n_values, gamma_over_pi, channels, strengths, search_mode="both",
              max_denominator=8, max_ratio=2, max_radical=2, n_random=100,
              seed=42, tol=1e-8, snap_tol=1e-6, merge_tol=1e-5,
              output_dir="qvd_sweep"):
    """Write one row per equilibrium and one summary row per parameter point.

    Dephasing strength = eta (retention); AD = lambda; DP = delta.
    gamma_over_pi contains fractions of pi, not angles in radians.
    Counts are detected distinct representatives modulo global sign,
    not a claim that every equilibrium has been found.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eq_path = output_dir / "equilibria.csv"
    summary_path = output_dir / "summary.csv"
    fields = ["n","gamma_over_pi","channel","strength","search_mode","clean",
              "source","label","aliases","v1","v2","v3","theta_over_pi","phi_over_pi",
              "payoff","max_unilateral_gain","eigenvector_residual","spectral_gap"]
    summary_fields = ["n","gamma_over_pi","channel","strength","search_mode",
                      "catalogue_size","structured_tested","structured_hits",
                      "stationary_root_hits","clean_equilibria","total_equilibria"]
    total = (len(n_values)*len(gamma_over_pi)*len(channels)*len(strengths))
    i = 0

    with eq_path.open("w", newline="", encoding="utf-8") as ef, \
            summary_path.open("w", newline="", encoding="utf-8") as sf:
        ew, sw = csv.DictWriter(ef, fieldnames=fields), csv.DictWriter(sf, fieldnames=summary_fields)
        ew.writeheader()
        sw.writeheader()
        for n in n_values:
            candidates = structured_candidates(n, max_denominator, max_ratio, max_radical)
            for gamma_pi, channel, strength in product(gamma_over_pi, channels, strengths):
                i += 1
                game = QVD(n, float(gamma_pi)*np.pi, channel, float(strength))
                equilibria, stats = search_equilibria(
                    game, candidates, search_mode, n_random, seed, tol, merge_tol, snap_tol)
                params = dict(n=n, gamma_over_pi=gamma_pi, channel=channel,
                              strength=strength, search_mode=search_mode)
                sw.writerow({**params, **stats})
                for e in equilibria:
                    v = e["v"]
                    ew.writerow({**params, "clean": e["clean"], "source": e["source"],
                                 "label": e["label"], "aliases": e["aliases"],
                                 "v1": v[0], "v2": v[1], "v3": v[2],
                                 "theta_over_pi": e["theta"]/np.pi,
                                 "phi_over_pi": e["phi"]/np.pi, "payoff": e["payoff"],
                                 "max_unilateral_gain": e["gain"],
                                 "eigenvector_residual": e["residual"],
                                 "spectral_gap": e["gap"]})
                ef.flush()
                sf.flush()
                print(f"[{i}/{total}] n={n} gamma/pi={gamma_pi:.4g} {channel} "
                      f"strength={strength:.4g}: {stats['clean_equilibria']} clean, "
                      f"{stats['total_equilibria']} total", flush=True)
    print(f"Results: {eq_path} and {summary_path}")
    return eq_path, summary_path

def main():
    # ---------------- Parameters to change ----------------
    n_values = [5]
    gamma_over_pi = [0.5]           # gamma = pi/2
    channels = ["dephasing"]
    strengths = np.linspace(0, 1, 21)  # eta = 0, 0.05, ..., 1

    search_mode = "structured"      # "structured", "multistart", or "both"
    max_denominator = 8             # rational multiples of pi
    max_ratio = 2                   # normalized integer ratios
    max_radical = 2                 # normalized signed square-root ratios
    n_random = 100                  # used for multistart or both
    seed = 42
    tol = 1e-8                     # full Nash and eigenvector residual tolerance
    snap_tol = 1e-6                 # recognition distance on the unit sphere
    merge_tol = 1e-5                # root deduplication distance modulo sign
    output_dir = "qvd_sweep"        # use a new folder to preserve earlier runs
    # ------------------------------------------------------

    run_sweep(n_values, gamma_over_pi, channels, strengths, search_mode,
              max_denominator, max_ratio, max_radical, n_random, seed,
              tol, snap_tol, merge_tol, output_dir)
    print("Finite searches do not certify completeness or exact symbolic equilibria.")
    print("At degenerate parameters the equilibrium set may be continuous.")


if __name__ == "__main__":
    main()
