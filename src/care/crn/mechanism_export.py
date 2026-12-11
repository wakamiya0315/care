"""Export an evaluated CARE network as a Cantera-compatible *catalyst mechanism* (YAML).

The output is meant to be combined with a separate *main mechanism* that owns the
gas phase (species thermochemistry, transport, gas reactions), as done by
``pycatalyticfoam.catalysts.compose_mechanism(main, catalyst)``. Therefore this
module writes only:

* the gas species that take part in surface reactions (thermo copied verbatim from
  the main mechanism, so molecular weights and references match exactly),
* one ``ideal-surface`` phase whose species carry NASA7 polynomials built from the
  MLIP energies and the finite-difference vibrations of the isolated species,
* surface reactions: ``rate-constant`` (Arrhenius fit of harmonic TST) for the NEB
  steps, ``sticking-coefficient`` for adsorption steps. All reactions are written
  reversible; the reverse rate then follows from the species NASA7 (detailed
  balance), so every closed loop of the network is thermodynamically consistent.

Energy referencing
------------------
MLIP total energies are put on the main mechanism's gas-phase enthalpy scale with
one chemical potential per element, mu_e, solved from reference gas molecules
(default H2, H2O, CH4) at ``T_ref``::

    H_NASA(g, T_ref) = E_MLIP(g) + [H(T_ref) - E_pot]_ideal-gas(g) + sum_e n_ge mu_e

Surface species (energies relative to the clean slab, as stored by CARE)::

    H_i(T) = E_i + U_vib,i(T) + sum_e n_ie mu_e,   S_i(T) = S_vib,i(T)

Entropies are absolute (harmonic adsorbate, slab frozen), consistent with the
absolute NASA7 entropies of the gas phase. The empty site has H = S = 0.

Transition states use the absolute TS energy relative to the same clean slab
(CARE's ``E_TS - E_slab``) plus the TS vibrations without the reaction mode::

    dG_fwd(T) = max(G_TS(T) - sum G_reactants(T), 0, sum G_products - sum G_reactants)

Units in the written YAML: m, kmol, s, activation energy in K (E/R).
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from ase import Atoms, units as ase_units
from ase.data import atomic_masses, atomic_numbers
from ase.thermochemistry import IdealGasThermo
import numpy as np
import yaml

from care.crn.intermediate import AdsorbedSpecies, GasSpecies, SurfaceSite

KB_EV: float = float(ase_units.kB)  # eV/K
H_EV_S: float = float(ase_units._hplanck / ase_units._e)  # eV s
CM1_TO_EV: float = float(ase_units.invcm)
N_AVOGADRO: float = float(ase_units._Nav)

DEFAULT_REFERENCE_MOLECULES: tuple[str, ...] = ("H2", "H2O", "CH4")


# ---------------------------------------------------------------------------
# Thermochemistry helpers
# ---------------------------------------------------------------------------


def harmonic_terms(
    freqs_cm1: Sequence[float], T: np.ndarray, *, floor_cm1: Optional[float] = 50.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harmonic oscillator U_vib (incl. ZPE) [eV], S_vib [eV/K], Cp_vib [eV/K] at T [K].

    Modes below ``floor_cm1`` (including small imaginary noise) are raised to the
    floor (quasi-harmonic treatment, same as ``rxn.thermo`` in CARE v5-v7).
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))
    f = np.asarray(freqs_cm1, dtype=float)
    if floor_cm1 is not None and floor_cm1 > 0:
        f = np.maximum(f, float(floor_cm1))
    else:
        f = f[f > 0.0]
    eps = f * CM1_TO_EV  # (n_modes,)
    zpe = 0.5 * eps.sum()
    if eps.size == 0:
        z = np.zeros_like(T)
        return z, z, z
    x = eps[None, :] / (KB_EV * T[:, None])
    x = np.minimum(x, 700.0)
    em1 = np.expm1(x)
    u = zpe + np.sum(eps[None, :] / em1, axis=1)
    s = KB_EV * np.sum(x / em1 - np.log1p(-np.exp(-x)), axis=1)
    cp = KB_EV * np.sum(x**2 * np.exp(x) / em1**2, axis=1)
    return u, s, cp


def _is_linear(atoms: Atoms, tol_deg: float = 2.0) -> bool:
    if len(atoms) <= 2:
        return True
    pos = atoms.get_positions()
    v0 = pos[1] - pos[0]
    for p in pos[2:]:
        v = p - pos[0]
        c = abs(np.dot(v0, v)) / (np.linalg.norm(v0) * np.linalg.norm(v) + 1e-12)
        if math.degrees(math.acos(min(1.0, c))) > tol_deg:
            return False
    return True


def ideal_gas_enthalpy_correction(atoms: Atoms, freqs_cm1: Sequence[float], T: float) -> float:
    """H(T) - E_pot of an ideal-gas molecule [eV]: ZPE + integral of Cp from 0 K (incl. pV = kT).

    The 3N-6 (3N-5 for linear) highest frequencies are taken as vibrations; the
    remaining near-zero modes are translations/rotations, treated classically by
    ``ase.thermochemistry.IdealGasThermo``.
    """
    n = len(atoms)
    if n == 1:
        geometry, n_vib = "monatomic", 0
    elif _is_linear(atoms):
        geometry, n_vib = "linear", 3 * n - 5
    else:
        geometry, n_vib = "nonlinear", 3 * n - 6
    f = np.sort(np.asarray(freqs_cm1, dtype=float))[::-1][:n_vib]
    if n_vib and np.any(f <= 0.0):
        raise ValueError(
            f"{atoms.get_chemical_formula()}: imaginary/zero vibrational mode among the "
            f"top {n_vib} modes ({f.tolist()}); the gas molecule is not at a minimum."
        )
    thermo = IdealGasThermo(
        vib_energies=f * CM1_TO_EV,
        geometry=geometry,
        potentialenergy=0.0,
        atoms=atoms,
        symmetrynumber=1,
        spin=0,
        ignore_imag_modes=True,
    )
    return float(thermo.get_enthalpy(T, verbose=False))


def nasa7_eval(coeffs: Sequence[float], T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cp/R, H/R [K], S/R for one NASA7 interval."""
    a = np.asarray(coeffs, dtype=float)
    T = np.atleast_1d(np.asarray(T, dtype=float))
    cp = a[0] + a[1] * T + a[2] * T**2 + a[3] * T**3 + a[4] * T**4
    h = (a[0] * T + a[1] * T**2 / 2 + a[2] * T**3 / 3 + a[3] * T**4 / 4 + a[4] * T**5 / 5 + a[5])
    s = (a[0] * np.log(T) + a[1] * T + a[2] * T**2 / 2 + a[3] * T**3 / 3 + a[4] * T**4 / 4 + a[6])
    return cp, h, s


def nasa7_eval_piecewise(entry: dict, T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a Cantera NASA7 thermo entry (``temperature-ranges`` + ``data``)."""
    t_lo, t_mid, t_hi = entry["temperature-ranges"]
    T = np.atleast_1d(np.asarray(T, dtype=float))
    lo = nasa7_eval(entry["data"][0], T)
    hi = nasa7_eval(entry["data"][1], T)
    use_hi = T > t_mid
    return tuple(np.where(use_hi, h, l) for l, h in zip(lo, hi))


def fit_nasa7(
    T_ranges: Sequence[float],
    thermo_fn,
    *,
    n_points: int = 60,
) -> tuple[list[list[float]], dict[str, float]]:
    """Fit two-interval NASA7 coefficients to ``thermo_fn(T) -> (Cp/R, H/R [K], S/R)``.

    Cp is fitted by least squares in each interval; a6/a7 of the low interval
    minimise the H and S residuals over that interval, and those of the high
    interval make H and S continuous at T_mid. Returns the coefficients and the
    largest absolute errors (Cp/R, H/R in K, S/R) over both intervals.
    """
    t_lo, t_mid, t_hi = (float(x) for x in T_ranges)
    out: list[list[float]] = []
    errs = {"cp_R": 0.0, "h_R_K": 0.0, "s_R": 0.0}
    for k, (a, b) in enumerate(((t_lo, t_mid), (t_mid, t_hi))):
        T = np.linspace(a, b, n_points)
        cp, h, s = thermo_fn(T)
        X = np.vstack([np.ones_like(T), T, T**2, T**3, T**4]).T
        scale = np.array([1.0, b, b**2, b**3, b**4])
        coef, *_ = np.linalg.lstsq(X / scale, cp, rcond=None)
        coef = coef / scale
        a7 = list(coef) + [0.0, 0.0]
        _, h0, s0 = nasa7_eval(a7, T)
        if k == 0:
            a7[5] = float(np.mean(h - h0))
            a7[6] = float(np.mean(s - s0))
        else:
            _, h_lo_mid, s_lo_mid = nasa7_eval(out[0], np.array([t_mid]))
            _, h0_mid, s0_mid = nasa7_eval(a7, np.array([t_mid]))
            a7[5] = float(h_lo_mid[0] - h0_mid[0])
            a7[6] = float(s_lo_mid[0] - s0_mid[0])
        cpf, hf, sf = nasa7_eval(a7, T)
        errs["cp_R"] = max(errs["cp_R"], float(np.max(np.abs(cpf - cp))))
        errs["h_R_K"] = max(errs["h_R_K"], float(np.max(np.abs(hf - h))))
        errs["s_R"] = max(errs["s_R"], float(np.max(np.abs(sf - s))))
        out.append([float(v) for v in a7])
    return out, errs


def fit_arrhenius(T: np.ndarray, k: np.ndarray) -> tuple[float, float, float, float]:
    """Fit ln k = ln A + b ln T - Ea_K / T. Returns (A, b, Ea_K, max relative error)."""
    T = np.asarray(T, dtype=float)
    lnk = np.log(np.asarray(k, dtype=float))
    X = np.vstack([np.ones_like(T), np.log(T), -1.0 / T]).T
    coef, *_ = np.linalg.lstsq(X, lnk, rcond=None)
    fit = X @ coef
    rel = float(np.max(np.abs(np.expm1(fit - lnk))))
    return float(math.exp(coef[0])), float(coef[1]), float(coef[2]), rel


# ---------------------------------------------------------------------------
# Main mechanism (gas phase) reading and element references
# ---------------------------------------------------------------------------


def _composition(atoms: Atoms) -> dict[str, int]:
    comp: dict[str, int] = defaultdict(int)
    for sym in atoms.get_chemical_symbols():
        comp[sym] += 1
    return dict(comp)


def _comp_key(comp: dict[str, float]) -> tuple:
    return tuple(sorted((k.upper(), int(round(v))) for k, v in comp.items() if abs(v) > 1e-9))


def read_main_gas_phase(path: Union[str, Path]) -> dict[str, Any]:
    """Read gas species (composition, NASA7) and element weights of a main mechanism YAML."""
    doc = yaml.safe_load(Path(path).read_text())
    gas_phase = next(ph for ph in doc["phases"] if ph.get("thermo") == "ideal-gas")
    names = list(gas_phase["species"])
    by_name = {s["name"]: s for s in doc["species"]}
    species = {}
    for n in names:
        s = by_name[n]
        if s["thermo"]["model"] != "NASA7" or len(s["thermo"]["temperature-ranges"]) != 3:
            raise NotImplementedError(f"main mechanism species {n}: only two-interval NASA7 supported")
        species[n] = {"composition": dict(s["composition"]), "thermo": s["thermo"], "entry": s}
    weights = {e["symbol"]: float(e["atomic-weight"]) for e in doc.get("opensmoke-elements", [])}
    return {
        "phase_name": gas_phase["name"],
        "species": species,
        "element_weights": weights,
        "units": doc.get("units"),
    }


def solve_element_potentials(
    references: Sequence[tuple[str, dict[str, int], float, float]],
) -> dict[str, float]:
    """Solve sum_e n_ge mu_e = H_NASA(g) - E_MLIP(g) - H_corr(g) for mu_e [eV].

    ``references``: (name, composition, H_NASA_eV, E_MLIP_eV + H_corr_eV).
    The system must be square and non-singular (one molecule per element).
    """
    elements = sorted({e for _, comp, _, _ in references for e in comp})
    if len(elements) != len(references):
        raise ValueError(
            f"need exactly one reference molecule per element: elements {elements}, "
            f"references {[r[0] for r in references]}"
        )
    A = np.array([[comp.get(e, 0) for e in elements] for _, comp, _, _ in references], float)
    rhs = np.array([h_nasa - h_mlip for _, _, h_nasa, h_mlip in references], float)
    mu = np.linalg.solve(A, rhs)
    return dict(zip(elements, (float(m) for m in mu)))


# ---------------------------------------------------------------------------
# Network export
# ---------------------------------------------------------------------------


def _site_density_kmol_m2(slab: Atoms, metal: str, tol_A: float = 0.6) -> float:
    """Top-layer metal atoms per surface area of the slab cell, in kmol/m^2."""
    mask = np.array([s == metal for s in slab.get_chemical_symbols()])
    z = slab.get_positions()[mask, 2]
    n_top = int(np.sum(z > z.max() - tol_A))
    a, b = slab.cell[0], slab.cell[1]
    area_m2 = float(np.linalg.norm(np.cross(a, b))) * 1e-20
    return n_top / area_m2 / N_AVOGADRO / 1000.0


def _slab_metal(slab: Atoms) -> str:
    syms = slab.get_chemical_symbols()
    return max(set(syms), key=syms.count)


def _ts_freqs(rxn) -> Optional[list[float]]:
    th = getattr(rxn, "thermo", None)
    if not isinstance(th, dict):
        return None
    st = (th.get("states") or {}).get("ts")
    if not isinstance(st, dict) or st.get("freqs_cm1") is None:
        return None
    f = sorted(float(x) for x in st["freqs_cm1"])
    # drop the reaction mode (most negative); remaining modes are floored later
    return f[1:] if f and f[0] < 0.0 else f


def export_mechanism_yaml(
    crn,
    path: Union[str, Path],
    *,
    main_mechanism_yaml: Union[str, Path],
    gas_name_map: Optional[dict[str, str]] = None,
    reference_molecules: Sequence[str] = DEFAULT_REFERENCE_MOLECULES,
    T_ref: float = 298.15,
    nasa7_T_ranges: Sequence[float] = (300.0, 1000.0, 3000.0),
    T_fit_range: tuple[float, float] = (300.0, 1000.0),
    T_select: float = 573.15,
    sticking_coefficient: float = 1.0,
    floor_cm1: Optional[float] = 50.0,
    site_density_kmol_m2: Optional[float] = None,
    surface_phase_name: Optional[str] = None,
    site_name: Optional[str] = None,
    require_verified_ts: bool = True,
) -> dict[str, Any]:
    """Write ``crn`` as a catalyst mechanism YAML and return an export report.

    Args:
        crn: evaluated ``ReactionNetwork`` (TorchSimEvaluator with
            ``species_vibrations=True``: every used species needs ``species.vib``).
        path: output YAML path.
        main_mechanism_yaml: Cantera-compatible YAML of the main mechanism whose gas
            phase will be used in the CFD (e.g. written by ``pyopensmoke``'s
            ``Mechanism.to_yaml``). Gas species of CARE are matched to it by
            elemental composition unless ``gas_name_map`` (CARE formula -> name)
            is given. CARE gas species absent from it are dropped together with
            their adsorption steps (listed in the report).
        reference_molecules: main-mechanism names of the element reference gases.
        T_ref: temperature [K] at which the element potentials are fixed.
        nasa7_T_ranges: (T_low, T_mid, T_high) [K] of the written NASA7 polynomials.
        T_fit_range: temperature range [K] of the Arrhenius fit.
        T_select: temperature [K] used to choose among duplicate candidates.
        sticking_coefficient: initial sticking probability S0 of adsorption steps.
        floor_cm1: quasi-harmonic frequency floor [cm^-1] for adsorbates and TSs.
        site_density_kmol_m2: override of the site density (default: top-layer
            atoms of the slab cell).
        require_verified_ts: keep only NEB steps with ``rxn.is_ts_verified``.
    """
    main = read_main_gas_phase(main_mechanism_yaml)
    main_species = main["species"]
    surface = crn.surface
    slab = surface.slab
    metal = _slab_metal(slab)
    site_element = next(
        (e for e in main["element_weights"] if e.upper() == metal.upper()), metal.upper()
    )
    site_name = site_name or f"{metal}(s)"
    surface_phase_name = surface_phase_name or f"CARE-{metal}{getattr(surface, 'facet', '')}"
    gamma = (
        float(site_density_kmol_m2)
        if site_density_kmol_m2 is not None
        else _site_density_kmol_m2(slab, metal)
    )

    report: dict[str, Any] = {
        "site_density_kmol_m2": gamma,
        "metal": metal,
        "dropped_gas_species": [],
        "dropped_reactions": [],
        "duplicates_merged": [],
        "warnings": [],
    }

    # --- map CARE gas species to main names -------------------------------
    by_comp: dict[tuple, list[str]] = defaultdict(list)
    for n, s in main_species.items():
        by_comp[_comp_key(s["composition"])].append(n)
    gas_map: dict[str, str] = {}  # CARE code -> main name
    gas_objs = {i.code: i for i in crn.intermediates.values() if isinstance(i, GasSpecies)}
    for code, g in gas_objs.items():
        formula = g.molecule.get_chemical_formula()
        if gas_name_map and formula in gas_name_map:
            gas_map[code] = gas_name_map[formula]
            continue
        cands = by_comp.get(_comp_key(_composition(g.molecule)), [])
        if len(cands) == 1:
            gas_map[code] = cands[0]
        elif len(cands) > 1:
            raise ValueError(
                f"CARE gas {formula} matches several main-mechanism species {cands}; "
                "pass gas_name_map"
            )
        else:
            report["dropped_gas_species"].append(formula)

    # --- element potentials ------------------------------------------------
    T_ref_arr = np.array([T_ref])
    refs = []
    name_to_gas = {v: gas_objs[k] for k, v in gas_map.items()}
    for ref in reference_molecules:
        g = name_to_gas.get(ref)
        if g is None or g.vib is None or g.E is None:
            raise ValueError(f"reference gas {ref} missing in the CARE network or lacks vib/E")
        h_corr = ideal_gas_enthalpy_correction(g.molecule, g.vib["freqs_cm1"], T_ref)
        _, h_R, _ = nasa7_eval_piecewise(main_species[ref]["thermo"], T_ref_arr)
        refs.append((ref, _composition(g.molecule), float(h_R[0]) * KB_EV, float(g.E) + h_corr))
    mu = solve_element_potentials(refs)
    report["element_potentials_eV"] = mu
    gas_check = {}
    for code, name in gas_map.items():
        g = gas_objs[code]
        if g.vib is None:
            continue
        h_mlip = float(g.E) + ideal_gas_enthalpy_correction(g.molecule, g.vib["freqs_cm1"], T_ref)
        h_mlip += sum(n * mu[e] for e, n in _composition(g.molecule).items())
        _, h_R, _ = nasa7_eval_piecewise(main_species[name]["thermo"], T_ref_arr)
        gas_check[name] = h_mlip - float(h_R[0]) * KB_EV
    report["gas_enthalpy_error_eV_at_Tref"] = gas_check  # MLIP minus main NASA7

    # --- surface species thermo -------------------------------------------
    def ads_thermo_fn(sp: AdsorbedSpecies):
        comp = _composition(sp.molecule)
        h_ref = float(sp.E) + sum(n * mu[e] for e, n in comp.items())
        freqs = sp.vib["freqs_cm1"]

        def fn(T):
            u, s, cp = harmonic_terms(freqs, T, floor_cm1=floor_cm1)
            return cp / KB_EV, (h_ref + u) / KB_EV, s / KB_EV

        return fn

    def species_G(sp, T: np.ndarray) -> np.ndarray:
        if isinstance(sp, SurfaceSite):
            return np.zeros_like(T)
        if isinstance(sp, GasSpecies):
            _, h, s = nasa7_eval_piecewise(main_species[gas_map[sp.code]]["thermo"], T)
            return (h - T * s) * KB_EV
        _, h, s = ads_thermo_fn(sp)(T)
        return (h - T * s) * KB_EV

    # --- reactions ----------------------------------------------------------
    T_fit = np.geomspace(T_fit_range[0], T_fit_range[1], 40)
    candidates: dict[tuple, list[dict]] = defaultdict(list)
    for idx, rxn in enumerate(crn.reactions):
        label = rxn.repr_hr
        species = list(rxn.reactants) + list(rxn.products)
        bad = [
            s for s in species
            if isinstance(s, GasSpecies) and s.code not in gas_map
        ]
        if bad:
            report["dropped_reactions"].append(
                {"index": idx, "reaction": label, "reason": "gas species not in main mechanism"}
            )
            continue
        no_vib = [
            s for s in species
            if isinstance(s, AdsorbedSpecies) and (s.vib is None or s.E is None)
        ]
        if no_vib:
            report["dropped_reactions"].append(
                {"index": idx, "reaction": label, "reason": "adsorbate without vib/E"}
            )
            continue
        broken = [s for s in species if isinstance(s, AdsorbedSpecies) and not s.vib.get("intact", True)]
        if broken:
            report["dropped_reactions"].append(
                {"index": idx, "reaction": label, "reason": "adsorbate without intact configuration"}
            )
            continue
        stoic = rxn.stoic
        react = [(s, -stoic[s.code]) for s in species if stoic[s.code] < 0]
        prod = [(s, stoic[s.code]) for s in species if stoic[s.code] > 0]
        g_is = sum(n * species_G(s, T_fit) for s, n in react)
        g_fs = sum(n * species_G(s, T_fit) for s, n in prod)
        entry: dict[str, Any] = {"index": idx, "reaction": label, "react": react, "prod": prod}
        if rxn.requires_neb:
            val = rxn.ts_validation if isinstance(rxn.ts_validation, dict) else {}
            if require_verified_ts and not rxn.is_ts_verified:
                report["dropped_reactions"].append(
                    {"index": idx, "reaction": label, "reason": f"TS not verified ({val.get('status')})"}
                )
                continue
            if val.get("status") == "barrierless_candidate":
                g_ts = np.maximum(g_is, g_fs)
                entry["ts_kind"] = "barrierless"
            else:
                freqs = _ts_freqs(rxn)
                e_ts_raw = getattr(rxn, "_e_ts", None)
                if freqs is None or e_ts_raw is None:
                    report["dropped_reactions"].append(
                        {"index": idx, "reaction": label, "reason": "TS without energy/frequencies"}
                    )
                    continue
                comp_ts: dict[str, int] = defaultdict(int)
                for s, n in react:
                    if isinstance(s, AdsorbedSpecies):
                        for e, c in _composition(s.molecule).items():
                            comp_ts[e] += n * c
                u, s_vib, _ = harmonic_terms(freqs, T_fit, floor_cm1=floor_cm1)
                g_ts_raw = float(e_ts_raw) + sum(n * mu[e] for e, n in comp_ts.items()) + u - T_fit * s_vib
                g_ts = np.maximum(g_ts_raw, np.maximum(g_is, g_fs))
                entry["ts_kind"] = "quasi_first_order" if val.get("is_quasi_first_order_saddle") else "first_order"
                entry["ts_clipped"] = bool(np.any(g_ts_raw < np.maximum(g_is, g_fs)))
                entry["ts_below_endpoint_flag"] = bool(val.get("ts_below_endpoint", False))
            dg_act = g_ts - g_is
            n_surf = sum(n for s, n in react if not isinstance(s, GasSpecies))
            k_tst = KB_EV * T_fit / H_EV_S * np.exp(-dg_act / (KB_EV * T_fit))  # 1/s per site
            k_c = k_tst * gamma ** (1 - n_surf)  # Cantera units (m, kmol, s)
            A, b, Ea_K, rel = fit_arrhenius(T_fit, k_c)
            entry.update({"kind": "rate", "A": A, "b": b, "Ea_K": Ea_K, "fit_max_rel_err": rel})
            i_sel = int(np.argmin(np.abs(T_fit - T_select)))
            entry["dG_act_eV_at_T_select"] = float(dg_act[i_sel])
            entry["dG_rxn_eV_at_T_select"] = float((g_fs - g_is)[i_sel])
        elif rxn.r_type == "adsorption":
            gas = [s for s, _ in react if isinstance(s, GasSpecies)]
            if len(gas) != 1:
                report["dropped_reactions"].append(
                    {"index": idx, "reaction": label, "reason": "adsorption without a single gas reactant"}
                )
                continue
            entry.update({"kind": "sticking", "sticking_species": gas_map[gas[0].code]})
            i_sel = int(np.argmin(np.abs(T_fit - T_select)))
            entry["dG_act_eV_at_T_select"] = 0.0
            entry["dG_rxn_eV_at_T_select"] = float((g_fs - g_is)[i_sel])
        else:
            report["dropped_reactions"].append(
                {"index": idx, "reaction": label, "reason": f"unsupported r_type {rxn.r_type}"}
            )
            continue
        key = (
            frozenset((s.code, n) for s, n in react),
            frozenset((s.code, n) for s, n in prod),
        )
        candidates[key].append(entry)

    kept: list[dict] = []
    for key, cands in candidates.items():
        cands.sort(key=lambda e: e["dG_act_eV_at_T_select"])
        kept.append(cands[0])
        if len(cands) > 1:
            report["duplicates_merged"].append(
                {"kept": cands[0]["index"], "dropped": [c["index"] for c in cands[1:]],
                 "reaction": cands[0]["reaction"]}
            )

    # --- species naming -----------------------------------------------------
    used: dict[str, Any] = {}
    for e in kept:
        for s, _ in e["react"] + e["prod"]:
            used[s.code] = s
    ads_used = sorted(
        (s for s in used.values() if isinstance(s, AdsorbedSpecies)),
        key=lambda s: (s.molecule.get_chemical_formula(), float(s.E)),
    )
    names: dict[str, str] = {}
    count: dict[str, int] = defaultdict(int)
    for s in ads_used:
        f = s.molecule.get_chemical_formula()
        count[f] += 1
        names[s.code] = f"{f}(s)" if count[f] == 1 else f"{f}_{count[f]}(s)"
    for code, s in used.items():
        if isinstance(s, SurfaceSite):
            names[code] = site_name
        elif isinstance(s, GasSpecies):
            names[code] = gas_map[code]

    # --- assemble YAML -------------------------------------------------------
    gas_used = [names[c] for c, s in used.items() if isinstance(s, GasSpecies)]
    gas_used = sorted(set(gas_used), key=list(main_species).index)
    elements_upper = {e.upper() for n in gas_used for e in main_species[n]["composition"]}
    for s in ads_used:
        elements_upper.update(e.upper() for e in _composition(s.molecule))
    weights = main["element_weights"]
    el_entries = []
    for e in sorted(elements_upper) + [site_element.upper()]:
        # Reuse the main mechanism's symbol spelling and atomic weight when present, so
        # that composing the two mechanisms does not create two entries for one element.
        sym = next((k for k in weights if k.upper() == e), None)
        if sym is not None:
            w = weights[sym]
        else:
            sym = site_element if e == site_element.upper() else e.capitalize()
            w = float(atomic_masses[atomic_numbers[e.capitalize()]])
        el_entries.append({"symbol": sym, "atomic-weight": float(w)})
    el_syms = [x["symbol"] for x in el_entries]
    sym_of = {s.upper(): s for s in el_syms}

    species_yaml = [main_species[n]["entry"] for n in gas_used]
    nasa_errors = {}
    surf_names = [site_name]
    species_yaml.append(
        {
            "name": site_name,
            "composition": {sym_of[site_element.upper()]: 1.0},
            "thermo": {
                "model": "NASA7",
                "temperature-ranges": [float(x) for x in nasa7_T_ranges],
                "data": [[0.0] * 7, [0.0] * 7],
            },
        }
    )
    for s in ads_used:
        coeffs, errs = fit_nasa7(nasa7_T_ranges, ads_thermo_fn(s))
        nasa_errors[names[s.code]] = errs
        comp = {sym_of[e.upper()]: float(n) for e, n in _composition(s.molecule).items()}
        comp[sym_of[site_element.upper()]] = 1.0
        species_yaml.append(
            {
                "name": names[s.code],
                "composition": comp,
                "thermo": {
                    "model": "NASA7",
                    "temperature-ranges": [float(x) for x in nasa7_T_ranges],
                    "data": coeffs,
                },
            }
        )
        surf_names.append(names[s.code])
    report["nasa7_max_fit_errors"] = nasa_errors

    def side(terms):
        # gas species first, then adsorbates by name, empty site last (deterministic text)
        def order(t):
            s = t[0]
            rank = 0 if isinstance(s, GasSpecies) else (2 if isinstance(s, SurfaceSite) else 1)
            return (rank, names[s.code])

        parts = []
        for s, n in sorted(terms, key=order):
            parts.append(names[s.code] if n == 1 else f"{n} {names[s.code]}")
        return " + ".join(parts)

    # A gas molecule hitting the surface can stick only once: when one gas species has
    # several adsorption channels (e.g. O2 -> O2* and O2 -> 2 O*), S0 is shared equally
    # so that the total sticking probability stays sticking_coefficient (<= 1).
    n_channels: dict[str, int] = defaultdict(int)
    for e in kept:
        if e["kind"] == "sticking":
            n_channels[e["sticking_species"]] += 1
    report["sticking_channels"] = dict(n_channels)

    rxn_yaml = []
    rxn_report = []
    for e in sorted(kept, key=lambda e: e["index"]):
        eq = f"{side(e['react'])} <=> {side(e['prod'])}"
        if e["kind"] == "rate":
            item = {"equation": eq, "rate-constant": {"A": e["A"], "b": e["b"], "Ea": e["Ea_K"]}}
        else:
            item = {
                "equation": eq,
                "sticking-coefficient": {
                    "A": float(sticking_coefficient) / n_channels[e["sticking_species"]],
                    "b": 0.0,
                    "Ea": 0.0,
                },
                "sticking-species": e["sticking_species"],
            }
        rxn_yaml.append(item)
        rxn_report.append(
            {
                "equation": eq,
                "care_index": e["index"],
                "kind": e["kind"],
                "ts_kind": e.get("ts_kind"),
                "ts_clipped": e.get("ts_clipped"),
                "ts_below_endpoint_flag": e.get("ts_below_endpoint_flag"),
                "dG_act_eV_at_T_select": e["dG_act_eV_at_T_select"],
                "dG_rxn_eV_at_T_select": e["dG_rxn_eV_at_T_select"],
                "arrhenius_fit_max_rel_err": e.get("fit_max_rel_err"),
                "sticking_coefficient": (
                    float(sticking_coefficient) / n_channels[e["sticking_species"]]
                    if e["kind"] == "sticking"
                    else None
                ),
            }
        )
    report["reactions"] = rxn_report
    report["T_select_K"] = float(T_select)

    doc = {
        "description": (
            f"CARE catalyst mechanism ({metal} {getattr(surface, 'facet', '')}); surface phase only, "
            "to be composed with a main mechanism that owns the gas phase"
        ),
        "generator": "care.crn.mechanism_export",
        "units": {"length": "m", "quantity": "kmol", "activation-energy": "K"},
        "opensmoke-elements": el_entries,
        "phases": [
            {
                "name": main["phase_name"],
                "thermo": "ideal-gas",
                "elements": [{"opensmoke-elements": [x for x in el_syms if x.upper() != site_element.upper()]}],
                "species": gas_used,
                "kinetics": "gas",
                "reactions": "none",
                "state": {"T": 300.0, "P": 101325.0},
            },
            {
                "name": surface_phase_name,
                "thermo": "ideal-surface",
                "adjacent-phases": [main["phase_name"]],
                "elements": [{"opensmoke-elements": el_syms}],
                "species": surf_names,
                "kinetics": "surface",
                "site-density": gamma,
                "reactions": ["surface-reactions"],
            },
        ],
        "species": species_yaml,
        "surface-reactions": rxn_yaml,
        "care-species-map": {
            names[c]: {
                "care_code": c,
                "smiles": getattr(s, "smiles", None),
                "E_eV": float(s.E) if getattr(s, "E", None) is not None else None,
            }
            for c, s in used.items()
            if not isinstance(s, SurfaceSite)
        },
    }
    Path(path).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    report["n_reactions"] = len(rxn_yaml)
    report["n_surface_species"] = len(surf_names)
    report["gas_species"] = gas_used
    return report
