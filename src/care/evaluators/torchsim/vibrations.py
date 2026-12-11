"""Batched adsorbate-only finite-difference vibrations and reaction thermodynamics.

Computes mass-weighted Hessians for surface adsorbates (``atom_tags == 1``, or
unconstrained atoms when tags are absent) via central force finite differences
evaluated in a single GPU batch, then derives harmonic / quasi-harmonic ZPE,
vibrational enthalpy, vibrational entropy, Gibbs free energies (G_IS, G_FS,
G_TS), reaction/activation free energies (dG, dG_act, dG_act_rev), equilibrium
constants (K_eq), and transition-state-theory rate constants (k_fwd, k_rev).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from ase import Atoms, units

# Conversion: sqrt(eV / (A^2 * amu)) -> cm^-1 (exact match to ASE Vibrations)
HESSIAN_EIGVAL_TO_CM1: float = (
    math.sqrt(units._e / (units._amu * 1e-20)) / (2.0 * math.pi * units._c * 100.0)
)
CM1_TO_EV: float = float(units.invcm)
KB_EV: float = float(units.kB)
H_EV_S: float = float(units._hplanck / units._e)
EV_TO_J_MOL: float = float(units._e * units._Nav)


def get_adsorbate_vib_indices(atoms: Atoms) -> list[int]:
    """Return atomic indices to displace for adsorbate-only vibrational analysis.

    Uses ``atom_tags == 1`` when present (standard CARE surface slabs), falling
    back to all unconstrained atoms if ``atom_tags`` is absent or has no tag-1
    atoms.
    """
    if "atom_tags" in atoms.arrays:
        tags = np.asarray(atoms.get_array("atom_tags"))
        idx = [int(i) for i, t in enumerate(tags) if int(t) == 1]
        if idx:
            return idx
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if hasattr(constraint, "index"):
            fixed.update(int(i) for i in constraint.index)
    return [i for i in range(len(atoms)) if i not in fixed]


def build_fd_displacements(
    structures: Sequence[Atoms],
    *,
    delta: float = 0.005,
    indices_list: Optional[Sequence[Sequence[int]]] = None,
) -> tuple[list[Atoms], list[dict[str, Any]]]:
    """Build central finite-difference displaced structures for a batch of slabs.

    For each input structure with ``n_sel`` selected adsorbate atoms, creates
    ``6 * n_sel`` displaced copies (``+delta`` and ``-delta`` along x, y, z for
    each selected atom).

    Returns:
        ``(displaced_atoms, metadata)`` where ``displaced_atoms`` is a flat list
        ready for batched single-point evaluation and ``metadata`` records slice
        offsets and selected atom indices per input structure.
    """
    if not (math.isfinite(delta) and delta > 0.0):
        raise ValueError(f"delta must be finite and positive, got {delta}.")

    displaced: list[Atoms] = []
    meta: list[dict[str, Any]] = []

    for s_idx, at in enumerate(structures):
        if indices_list is not None:
            sel = [int(i) for i in indices_list[s_idx]]
        else:
            sel = get_adsorbate_vib_indices(at)
        n_dof = 3 * len(sel)
        start = len(displaced)
        base_pos = at.get_positions()
        for atom_i in sel:
            for axis in range(3):
                for sign in (+1.0, -1.0):
                    cand = at.copy()
                    pos = base_pos.copy()
                    pos[atom_i, axis] += sign * float(delta)
                    cand.set_positions(pos)
                    displaced.append(cand)
        meta.append(
            {
                "struct_idx": s_idx,
                "indices": sel,
                "start": start,
                "n_dof": n_dof,
                "delta": float(delta),
            }
        )

    return displaced, meta


def hessian_from_fd_forces(
    structures: Sequence[Atoms],
    sp_results: Sequence[dict[str, Any]],
    meta: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assemble and diagonalize mass-weighted Hessians from batched FD forces.

    Each entry in ``sp_results`` must contain ``"forces"`` with shape
    ``(N_atoms, 3)`` in eV/A (unconstrained raw forces).
    """
    outputs: list[dict[str, Any]] = []
    for entry in meta:
        s_idx = int(entry["struct_idx"])
        sel = list(entry["indices"])
        start = int(entry["start"])
        n_dof = int(entry["n_dof"])
        delta = float(entry["delta"])

        if n_dof == 0:
            outputs.append(
                {
                    "n_ads": 0,
                    "n_dof": 0,
                    "delta_A": delta,
                    "indices": [],
                    "hessian_asym_rel": 0.0,
                    "eigvals_eV_A2_amu": [],
                    "freqs_cm1": [],
                    "imag_modes_cart": [],
                }
            )
            continue

        at = structures[s_idx]
        masses = np.asarray(at.get_masses(), dtype=np.float64)[sel]
        if np.any(masses <= 0.0):
            raise ValueError(f"Non-positive atomic masses encountered for structure {s_idx}.")
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)

        H = np.zeros((n_dof, n_dof), dtype=np.float64)
        for dof in range(n_dof):
            f_plus = np.asarray(
                sp_results[start + 2 * dof]["forces"], dtype=np.float64
            )[sel].reshape(-1)
            f_minus = np.asarray(
                sp_results[start + 2 * dof + 1]["forces"], dtype=np.float64
            )[sel].reshape(-1)
            # H[i, j] = d^2E / (dx_i dx_j) = - dF_j / dx_i
            H[dof, :] = -(f_plus - f_minus) / (2.0 * delta)

        h_norm = float(np.linalg.norm(H))
        asym_abs = float(np.linalg.norm(H - H.T))
        asym_rel = asym_abs / h_norm if h_norm > 1e-12 else 0.0

        H_sym = 0.5 * (H + H.T)
        D = H_sym * np.outer(inv_sqrt_m, inv_sqrt_m)
        eigvals, eigvecs = np.linalg.eigh(D)
        freqs_cm1 = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * HESSIAN_EIGVAL_TO_CM1

        # Mass-unweighted normalized Cartesian mode vectors for imaginary modes (most negative first)
        imag_modes_cart: list[np.ndarray] = []
        for k in range(len(eigvals)):
            if eigvals[k] >= 0.0 or len(imag_modes_cart) >= 3:
                break
            cart_vec = eigvecs[:, k] * inv_sqrt_m
            norm = float(np.linalg.norm(cart_vec))
            if norm > 1e-12:
                cart_vec = cart_vec / norm
            imag_modes_cart.append(cart_vec.reshape(len(sel), 3))

        outputs.append(
            {
                "n_ads": len(sel),
                "n_dof": n_dof,
                "delta_A": delta,
                "indices": sel,
                "hessian_asym_rel": round(asym_rel, 6),
                "eigvals_eV_A2_amu": [float(v) for v in eigvals],
                "freqs_cm1": [round(float(f), 3) for f in freqs_cm1],
                "imag_modes_cart": imag_modes_cart,
            }
        )

    return outputs


def compute_state_thermo(
    freqs_cm1: Sequence[float],
    E_elec: float,
    *,
    T: float = 298.15,
    is_ts: bool = False,
    low_freq_cutoff_cm1: Optional[float] = 50.0,
    imag_tol_cm1: float = 50.0,
    hessian_asym_rel: Optional[float] = None,
) -> dict[str, Any]:
    """Compute harmonic / quasi-harmonic thermodynamics for an adsorbed state.

    Signed frequencies in ``cm^-1`` are expected, where negative values denote
    imaginary modes (``-|nu|``).

    Degree-of-freedom policy:
      * Transition state (``is_ts=True``): drops the single primary reaction
        mode (most negative frequency) so ``3*N_ads - 1`` modes enter the
        vibrational partition function. If a second imaginary mode has
        ``|nu| > imag_tol_cm1``, ``is_higher_order_saddle=True`` is flagged.
      * Minimum / endpoint (``is_ts=False``): retains all ``3*N_ads`` modes.
      * Quasi-harmonic floor (``low_freq_cutoff_cm1 > 0``): clamps all retained
        modes (including tiny numerical noise modes below ``imag_tol_cm1``) to
        at least ``low_freq_cutoff_cm1`` to prevent low-frequency entropy
        divergence and discontinuities near 0 cm^-1.
      * Pure harmonic (``low_freq_cutoff_cm1 is None`` or ``<= 0``): uses
        strictly positive retained frequencies (matching ASE ``HarmonicThermo``).
    """
    if T < 0.0 or not math.isfinite(T):
        raise ValueError(f"Temperature T must be finite and >= 0 K, got {T}.")

    freqs = np.sort(np.asarray(freqs_cm1, dtype=np.float64))
    imag = freqs[freqs < 0.0]
    real = freqs[freqs > 0.0]
    sig_imag = freqs[freqs < -abs(float(imag_tol_cm1))]

    if is_ts and len(freqs) >= 1 and freqs[0] < 0.0:
        retained = freqs[1:]
    else:
        retained = freqs

    if low_freq_cutoff_cm1 is not None and float(low_freq_cutoff_cm1) > 0.0:
        eff_freqs = np.maximum(retained, float(low_freq_cutoff_cm1))
    else:
        eff_freqs = retained[retained > 0.0]

    eps_eV = eff_freqs * CM1_TO_EV
    zpe = float(0.5 * np.sum(eps_eV)) if len(eps_eV) else 0.0

    if T > 0.0 and len(eps_eV):
        kT = KB_EV * float(T)
        x = eps_eV / kT
        # Numerically safe Bose-Einstein occupation & entropy
        x_clipped = np.minimum(x, 700.0)
        exp_x = np.exp(x_clipped)
        expm1_x = np.expm1(x_clipped)
        h_vib = float(np.sum(np.where(x > 700.0, 0.0, eps_eV / expm1_x)))
        # S_vib / k_B = x / (e^x - 1) - ln(1 - e^-x)
        term1 = np.where(x > 700.0, 0.0, x / expm1_x)
        term2 = np.where(x > 700.0, 0.0, np.log1p(-np.exp(-x_clipped)))
        s_vib = float(KB_EV * np.sum(term1 - term2))
        ts_vib = float(T) * s_vib
    else:
        h_vib = 0.0
        s_vib = 0.0
        ts_vib = 0.0

    u_vib = zpe + h_vib
    g_corr = u_vib - ts_vib
    E_val = float(E_elec)
    H_val = E_val + u_vib
    G_val = E_val + g_corr

    imag1 = float(imag[0]) if len(imag) >= 1 else 0.0
    imag2 = float(imag[1]) if len(imag) >= 2 else 0.0

    is_first_order = bool(
        is_ts and len(imag) >= 1 and imag1 < -abs(float(imag_tol_cm1)) and len(sig_imag) == 1
    )
    is_higher_order = bool(is_ts and len(sig_imag) >= 2)
    endpoint_imag_warning = bool((not is_ts) and len(sig_imag) >= 1)

    return {
        "E_elec": E_val,
        "ZPE": zpe,
        "H_vib": h_vib,
        "U_vib": u_vib,
        "S_vib": s_vib,
        "S_vib_J_mol_K": s_vib * EV_TO_J_MOL,
        "TS_vib": ts_vib,
        "G_corr": g_corr,
        "H": H_val,
        "G": G_val,
        "T": float(T),
        "low_freq_cutoff_cm1": (
            float(low_freq_cutoff_cm1)
            if (low_freq_cutoff_cm1 is not None and float(low_freq_cutoff_cm1) > 0.0)
            else None
        ),
        "imag_tol_cm1": float(imag_tol_cm1),
        "n_modes_total": int(len(freqs)),
        "n_modes_used": int(len(eff_freqs)),
        "n_imag": int(len(imag)),
        "n_significant_imag": int(len(sig_imag)),
        "imag1_cm1": round(imag1, 3),
        "imag2_cm1": round(imag2, 3),
        "min_real_cm1": round(float(real[0]), 3) if len(real) else 0.0,
        "max_real_cm1": round(float(real[-1]), 3) if len(real) else 0.0,
        "is_first_order_saddle": is_first_order,
        "is_higher_order_saddle": is_higher_order,
        "endpoint_imag_warning": endpoint_imag_warning,
        "hessian_asym_rel": hessian_asym_rel,
        "freqs_cm1": [round(float(f), 3) for f in freqs],
    }


def _safe_exp(arg: float) -> float:
    """Overflow-safe exp for equilibrium / TST rate constants."""
    if not math.isfinite(arg):
        return float("nan")
    if arg > 700.0:
        return float("inf")
    if arg < -700.0:
        return 0.0
    return math.exp(arg)


def compute_reaction_thermo(
    E_is: float,
    E_fs: float,
    E_ts: float,
    *,
    freqs_is: Optional[Sequence[float]] = None,
    freqs_fs: Optional[Sequence[float]] = None,
    freqs_ts: Optional[Sequence[float]] = None,
    T: float = 298.15,
    low_freq_cutoff_cm1: Optional[float] = 50.0,
    imag_tol_cm1: float = 50.0,
    is_barrierless: bool = False,
    vib_delta_A: Optional[float] = None,
    hessian_asym_rel: Optional[dict[str, Optional[float]]] = None,
) -> dict[str, Any]:
    """Assemble full local-slab electronic and Gibbs free-energy reaction data.

    Records:
      * ``dE = E_fs - E_is`` (reaction energy)
      * ``dE_act = E_ts - E_is`` (forward activation barrier)
      * ``dE_act_rev = E_ts - E_fs`` (reverse activation barrier)
      * ``dG = G_fs - G_is`` (reaction Gibbs free energy -> ``K_eq``)
      * ``dG_act = G_ts - G_is`` (forward activation free energy -> ``k_fwd``)
      * ``dG_act_rev = G_ts - G_fs`` (reverse activation free energy -> ``k_rev``)

    Thermodynamic consistency ``k_fwd / k_rev == K_eq`` holds identically when
    all three states have free energies evaluated at the same ``T``.
    """
    e_is = float(E_is)
    e_fs = float(E_fs)
    e_ts = max(e_is, e_fs) if is_barrierless else float(E_ts)

    dE = e_fs - e_is
    dE_act = e_ts - e_is
    dE_act_rev = e_ts - e_fs

    asym = hessian_asym_rel or {}
    states: dict[str, Optional[dict[str, Any]]] = {"is": None, "fs": None, "ts": None}
    if freqs_is is not None:
        states["is"] = compute_state_thermo(
            freqs_is,
            e_is,
            T=T,
            is_ts=False,
            low_freq_cutoff_cm1=low_freq_cutoff_cm1,
            imag_tol_cm1=imag_tol_cm1,
            hessian_asym_rel=asym.get("is"),
        )
    if freqs_fs is not None:
        states["fs"] = compute_state_thermo(
            freqs_fs,
            e_fs,
            T=T,
            is_ts=False,
            low_freq_cutoff_cm1=low_freq_cutoff_cm1,
            imag_tol_cm1=imag_tol_cm1,
            hessian_asym_rel=asym.get("fs"),
        )
    if (not is_barrierless) and freqs_ts is not None:
        states["ts"] = compute_state_thermo(
            freqs_ts,
            e_ts,
            T=T,
            is_ts=True,
            low_freq_cutoff_cm1=low_freq_cutoff_cm1,
            imag_tol_cm1=imag_tol_cm1,
            hessian_asym_rel=asym.get("ts"),
        )

    out: dict[str, Any] = {
        "reference": "local_neb_slab",
        "T": float(T),
        "low_freq_cutoff_cm1": (
            float(low_freq_cutoff_cm1)
            if (low_freq_cutoff_cm1 is not None and float(low_freq_cutoff_cm1) > 0.0)
            else None
        ),
        "imag_tol_cm1": float(imag_tol_cm1),
        "vib_delta_A": float(vib_delta_A) if vib_delta_A is not None else None,
        "is_barrierless": bool(is_barrierless),
        # Electronic energies (eV)
        "E_is": e_is,
        "E_fs": e_fs,
        "E_ts": e_ts,
        "dE": dE,
        "dE_act": dE_act,
        "dE_act_rev": dE_act_rev,
        # Vibrational / free-energy quantities (populated when vibrations available)
        "ZPE_is": states["is"]["ZPE"] if states["is"] else None,
        "ZPE_fs": states["fs"]["ZPE"] if states["fs"] else None,
        "ZPE_ts": states["ts"]["ZPE"] if states["ts"] else None,
        "dZPE": None,
        "dZPE_act": None,
        "dZPE_act_rev": None,
        "H_is": states["is"]["H"] if states["is"] else None,
        "H_fs": states["fs"]["H"] if states["fs"] else None,
        "H_ts": states["ts"]["H"] if states["ts"] else None,
        "dH": None,
        "dH_act": None,
        "dH_act_rev": None,
        "S_is": states["is"]["S_vib"] if states["is"] else None,
        "S_fs": states["fs"]["S_vib"] if states["fs"] else None,
        "S_ts": states["ts"]["S_vib"] if states["ts"] else None,
        "dS": None,
        "dS_act": None,
        "dS_act_rev": None,
        "G_is": states["is"]["G"] if states["is"] else None,
        "G_fs": states["fs"]["G"] if states["fs"] else None,
        "G_ts": states["ts"]["G"] if states["ts"] else None,
        "dG": None,
        "dG_act": None,
        "dG_act_rev": None,
        "K_eq": None,
        "k_fwd": None,
        "k_rev": None,
        "states": states,
    }

    st_is, st_fs, st_ts = states["is"], states["fs"], states["ts"]
    if st_is is not None and st_fs is not None:
        out["dZPE"] = st_fs["ZPE"] - st_is["ZPE"]
        out["dH"] = st_fs["H"] - st_is["H"]
        out["dS"] = st_fs["S_vib"] - st_is["S_vib"]
        out["dG"] = st_fs["G"] - st_is["G"]

        if is_barrierless:
            # Barrierless convention: TS thermodynamic envelope equals higher endpoint
            if st_fs["G"] >= st_is["G"]:
                out["ZPE_ts"] = st_fs["ZPE"]
                out["H_ts"] = st_fs["H"]
                out["S_ts"] = st_fs["S_vib"]
                out["G_ts"] = st_fs["G"]
            else:
                out["ZPE_ts"] = st_is["ZPE"]
                out["H_ts"] = st_is["H"]
                out["S_ts"] = st_is["S_vib"]
                out["G_ts"] = st_is["G"]
            out["dZPE_act"] = out["ZPE_ts"] - st_is["ZPE"]
            out["dZPE_act_rev"] = out["ZPE_ts"] - st_fs["ZPE"]
            out["dH_act"] = out["H_ts"] - st_is["H"]
            out["dH_act_rev"] = out["H_ts"] - st_fs["H"]
            out["dS_act"] = out["S_ts"] - st_is["S_vib"]
            out["dS_act_rev"] = out["S_ts"] - st_fs["S_vib"]
            out["dG_act"] = out["G_ts"] - st_is["G"]
            out["dG_act_rev"] = out["G_ts"] - st_fs["G"]
        elif st_ts is not None:
            out["dZPE_act"] = st_ts["ZPE"] - st_is["ZPE"]
            out["dZPE_act_rev"] = st_ts["ZPE"] - st_fs["ZPE"]
            out["dH_act"] = st_ts["H"] - st_is["H"]
            out["dH_act_rev"] = st_ts["H"] - st_fs["H"]
            out["dS_act"] = st_ts["S_vib"] - st_is["S_vib"]
            out["dS_act_rev"] = st_ts["S_vib"] - st_fs["S_vib"]
            out["dG_act"] = st_ts["G"] - st_is["G"]
            out["dG_act_rev"] = st_ts["G"] - st_fs["G"]

        if T > 0.0:
            kT = KB_EV * float(T)
            prefactor = kT / H_EV_S
            out["K_eq"] = _safe_exp(-out["dG"] / kT)
            if out["dG_act"] is not None:
                out["k_fwd"] = prefactor * _safe_exp(-out["dG_act"] / kT)
            if out["dG_act_rev"] is not None:
                out["k_rev"] = prefactor * _safe_exp(-out["dG_act_rev"] / kT)

    return out


def reevaluate_reaction_thermo(
    thermo: dict[str, Any],
    T: float,
    *,
    low_freq_cutoff_cm1: Optional[float] = None,
    use_stored_cutoff_if_none: bool = True,
) -> dict[str, Any]:
    """Re-evaluate Gibbs free energies and TST constants at a new temperature ``T``.

    Uses the stored electronic energies and vibrational frequency lists inside
    ``thermo`` without re-running the MLIP.
    """
    states = thermo.get("states") or {}
    st_is = states.get("is")
    st_fs = states.get("fs")
    st_ts = states.get("ts")

    if low_freq_cutoff_cm1 is None and use_stored_cutoff_if_none:
        cutoff = thermo.get("low_freq_cutoff_cm1", 50.0)
    else:
        cutoff = low_freq_cutoff_cm1

    asym = {
        "is": st_is.get("hessian_asym_rel") if isinstance(st_is, dict) else None,
        "fs": st_fs.get("hessian_asym_rel") if isinstance(st_fs, dict) else None,
        "ts": st_ts.get("hessian_asym_rel") if isinstance(st_ts, dict) else None,
    }

    return compute_reaction_thermo(
        E_is=float(thermo["E_is"]),
        E_fs=float(thermo["E_fs"]),
        E_ts=float(thermo["E_ts"]),
        freqs_is=st_is.get("freqs_cm1") if isinstance(st_is, dict) else None,
        freqs_fs=st_fs.get("freqs_cm1") if isinstance(st_fs, dict) else None,
        freqs_ts=st_ts.get("freqs_cm1") if isinstance(st_ts, dict) else None,
        T=float(T),
        low_freq_cutoff_cm1=cutoff,
        imag_tol_cm1=float(thermo.get("imag_tol_cm1", 50.0)),
        is_barrierless=bool(thermo.get("is_barrierless", False)),
        vib_delta_A=thermo.get("vib_delta_A"),
        hessian_asym_rel=asym,
    )


def reverse_reaction_thermo(thermo: dict[str, Any]) -> dict[str, Any]:
    """Return a reversed copy of a reaction ``thermo`` dictionary (IS <-> FS)."""
    states = thermo.get("states") or {}
    st_is = states.get("is")
    st_fs = states.get("fs")
    st_ts = states.get("ts")
    asym = {
        "is": st_fs.get("hessian_asym_rel") if isinstance(st_fs, dict) else None,
        "fs": st_is.get("hessian_asym_rel") if isinstance(st_is, dict) else None,
        "ts": st_ts.get("hessian_asym_rel") if isinstance(st_ts, dict) else None,
    }
    return compute_reaction_thermo(
        E_is=float(thermo["E_fs"]),
        E_fs=float(thermo["E_is"]),
        E_ts=float(thermo["E_ts"]),
        freqs_is=st_fs.get("freqs_cm1") if isinstance(st_fs, dict) else None,
        freqs_fs=st_is.get("freqs_cm1") if isinstance(st_is, dict) else None,
        freqs_ts=st_ts.get("freqs_cm1") if isinstance(st_ts, dict) else None,
        T=float(thermo.get("T", 298.15)),
        low_freq_cutoff_cm1=thermo.get("low_freq_cutoff_cm1", 50.0),
        imag_tol_cm1=float(thermo.get("imag_tol_cm1", 50.0)),
        is_barrierless=bool(thermo.get("is_barrierless", False)),
        vib_delta_A=thermo.get("vib_delta_A"),
        hessian_asym_rel=asym,
    )
