"""Tests for care.crn.mechanism_export (CPU only, synthetic energies and frequencies)."""

import math

from ase.build import fcc111
from ase.constraints import FixAtoms
import numpy as np
import pytest
import yaml

from care import ReactionNetwork, Surface
from care.crn.elementary_reaction import ElementaryReaction
from care.crn.intermediate import AdsorbedSpecies, GasSpecies, SurfaceSite
from care.crn.mechanism_export import (
    KB_EV,
    export_mechanism_yaml,
    fit_arrhenius,
    fit_nasa7,
    harmonic_terms,
    nasa7_eval_piecewise,
)
from care.crn.templates.dissociation import BondBreaking


def _nasa_const_cp(cp_R: float, h298_R_K: float, s298_R: float) -> dict:
    """NASA7 entry with constant Cp, matching H and S at 298.15 K (synthetic gas thermo)."""
    T0 = 298.15
    a1 = cp_R
    a6 = h298_R_K - a1 * T0
    a7 = s298_R - a1 * math.log(T0)
    row = [a1, 0.0, 0.0, 0.0, 0.0, a6, a7]
    return {"model": "NASA7", "temperature-ranges": [300.0, 1000.0, 3000.0], "data": [row, list(row)]}


def _write_main(path):
    kcal = 503.2195  # K per kcal/mol (1 kcal/mol / R)
    species = {
        "H2": ({"H": 2}, _nasa_const_cp(3.5, 0.0, 15.7)),
        "H2O": ({"H": 2, "O": 1}, _nasa_const_cp(4.0, -57.8 * kcal, 22.7)),
        "CH4": ({"C": 1, "H": 4}, _nasa_const_cp(4.3, -17.9 * kcal, 22.4)),
        "CO": ({"C": 1, "O": 1}, _nasa_const_cp(3.5, -26.4 * kcal, 23.8)),
    }
    doc = {
        "units": {"length": "m", "quantity": "kmol", "activation-energy": "K"},
        "opensmoke-elements": [
            {"symbol": "C", "atomic-weight": 12.011},
            {"symbol": "H", "atomic-weight": 1.008},
            {"symbol": "O", "atomic-weight": 15.999},
        ],
        "phases": [{"name": "gas", "thermo": "ideal-gas", "species": list(species)}],
        "species": [
            {"name": n, "composition": comp, "thermo": th} for n, (comp, th) in species.items()
        ],
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def _gas(smiles, E, freqs):
    g = GasSpecies.from_smiles(smiles, phase="gas")
    g.E = E
    g.vib = {"phase": "gas", "freqs_cm1": list(freqs), "intact": True}
    return g


def _ads(smiles, mu, freqs, surface):
    a = AdsorbedSpecies.from_smiles(smiles, phase="ads")
    a.catalyst = surface
    a.ads_configs = {"0": {"ase": None, "mu": mu, "connectivity": True}}
    a.vib = {"phase": "ads", "freqs_cm1": list(freqs), "intact": True, "config_key": "0"}
    return a


def _build_network():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=list(range(9))))
    surface = Surface(ase_atoms_slab=slab, facet="111")
    site = SurfaceSite()
    h2 = _gas("[H][H]", -6.8, [0, 0, 0, 0, 0, 4300])
    h2o = _gas("O", -14.2, [0, 0, 0, 0, 0, 0, 1600, 3700, 3800])
    ch4 = _gas("C", -24.0, [0] * 6 + [1300] * 3 + [1500] * 2 + [2900] + [3000] * 3)
    co = _gas("[C-]#[O+]", -14.8, [0, 0, 0, 0, 0, 2100])
    co_a = _ads("[C-]#[O+]", -16.3, [1800, 350, 300, 250, 60, 55], surface)
    c_a = _ads("[C]", -7.5, [500, 450, 440], surface)
    o_a = _ads("[O]", -6.2, [450, 400, 390], surface)
    h_a = _ads("[H]", -3.8, [1000, 800, 790], surface)
    ads_co = ElementaryReaction(components=([site, co], [co_a]), r_type="adsorption")
    ads_h2 = ElementaryReaction(components=([site, h2], [h_a]), r_type="adsorption")
    diss = BondBreaking(components=([co_a, site], [c_a, o_a]), r_type="C-O")
    diss.e_ts = -14.0  # E_TS - E_slab (absolute), barrier 2.3 eV over CO*
    diss.ts_validation = {"status": "verified", "is_verified": True}
    diss.thermo = {"states": {"ts": {"freqs_cm1": [-500, 520, 480, 400, 300, 80]}}}
    # H2O and CH4 only appear as element references (their adsorption is not needed).
    h2o_a = _ads("O", -14.5, [1600, 3600, 3700, 500, 400, 300, 200, 100, 60], surface)
    ch4_a = _ads("C", -24.1, [1300] * 3 + [1500] * 2 + [2900] + [3000] * 3 + [100] * 6, surface)
    ads_h2o = ElementaryReaction(components=([site, h2o], [h2o_a]), r_type="adsorption")
    ads_ch4 = ElementaryReaction(components=([site, ch4], [ch4_a]), r_type="adsorption")
    # H2 also adsorbs molecularly: two sticking channels must share S0.
    h2_a = _ads("[H][H]", -6.9, [3000, 600, 500, 300, 200, 100], surface)
    ads_h2_mol = ElementaryReaction(components=([site, h2], [h2_a]), r_type="adsorption")
    crn = ReactionNetwork(reactions=[ads_co, ads_h2, ads_h2_mol, diss, ads_h2o, ads_ch4])
    crn.add_catalyst(surface)
    return crn


@pytest.fixture()
def network():
    return _build_network()


def test_harmonic_and_fits_are_consistent():
    T = np.linspace(300, 1000, 50)
    u, s, cp = harmonic_terms([1000.0, 500.0, 50.0], T)
    # dU/dT = Cp
    np.testing.assert_allclose(np.gradient(u, T)[2:-2], cp[2:-2], rtol=2e-3)

    def fn(TT):
        uu, ss, cc = harmonic_terms([1800, 350, 300, 250, 60, 55], TT)
        return cc / KB_EV, (uu - 1.0) / KB_EV, ss / KB_EV

    coeffs, errs = fit_nasa7((300.0, 1000.0, 3000.0), fn)
    assert errs["cp_R"] < 0.05 and errs["h_R_K"] < 5.0 and errs["s_R"] < 0.01
    k = 1e13 * (T / 500) ** 0.7 * np.exp(-12000.0 / T)
    A, b, Ea, rel = fit_arrhenius(T, k)
    assert rel < 1e-10 and b == pytest.approx(0.7) and Ea == pytest.approx(12000.0)


def test_export_catalyst_mechanism(network, tmp_path):
    main = tmp_path / "main.yaml"
    _write_main(main)
    out = tmp_path / "cat.yaml"
    rep = export_mechanism_yaml(network, out, main_mechanism_yaml=main)
    doc = yaml.safe_load(out.read_text())

    # Element references reproduce the reference gases exactly; CO carries the MLIP error.
    for ref in ("H2", "H2O", "CH4"):
        assert rep["gas_enthalpy_error_eV_at_Tref"][ref] == pytest.approx(0.0, abs=1e-9)
    assert "CO" in rep["gas_enthalpy_error_eV_at_Tref"]

    surf = next(ph for ph in doc["phases"] if ph["thermo"] == "ideal-surface")
    assert surf["species"][0] == "Cu(s)"
    assert {"CO(s)", "C(s)", "O(s)", "H(s)"} <= set(surf["species"])
    eqs = [r["equation"] for r in doc["surface-reactions"]]
    assert "CO + Cu(s) <=> CO(s)" in eqs
    assert any(e.startswith("H2 + 2 Cu(s)") for e in eqs)
    # Steps are keyed by CARE species codes: isomers stay separate species, so nothing
    # is merged here (CARE itself de-duplicates identical steps).
    assert rep["duplicates_merged"] == []
    stick = {r["equation"]: r["sticking-coefficient"]["A"] for r in doc["surface-reactions"]
             if "sticking-coefficient" in r}
    h2_channels = [a for e, a in stick.items() if e.startswith("H2 +")]
    assert len(h2_channels) == 2 and sum(h2_channels) == pytest.approx(1.0)
    assert stick["CO + Cu(s) <=> CO(s)"] == pytest.approx(1.0)
    diss = [r for r in rep["reactions"] if r["kind"] == "rate"]
    assert len(diss) == 1 and diss[0]["arrhenius_fit_max_rel_err"] < 0.05
    # every surface species carries one site atom (element spelled like OpenSMOKE, "CU")
    assert all(
        any(k.upper() == "CU" for k in s["composition"]) or s["name"] in ("H2", "H2O", "CH4", "CO")
        for s in doc["species"]
    )
    # Site density of Cu(111) is about 2.9e-8 kmol/m^2 (1.77e19 atoms/m^2)
    assert 2.5e-8 < surf["site-density"] < 3.3e-8

    # Loop closure: G(CO gas) -> CO* -> C* + O* evaluated from the written NASA7 must
    # equal the direct sum of written species G (detailed balance is built in).
    sp = {s["name"]: s for s in doc["species"]}
    T = np.array([573.15])

    def G(name):
        _, h, s = nasa7_eval_piecewise(sp[name]["thermo"], T)
        return float((h - T * s)[0]) * KB_EV

    dG_ads = G("CO(s)") - G("CO") - G("Cu(s)")
    dG_diss = G("C(s)") + G("O(s)") - G("CO(s)") - G("Cu(s)")
    rr = {r["equation"]: r for r in rep["reactions"]}
    assert rr["CO + Cu(s) <=> CO(s)"]["dG_rxn_eV_at_T_select"] == pytest.approx(dG_ads, abs=2e-3)
    diss_eq = next(e for e in rr if e.startswith("CO(s) + Cu(s)"))
    assert rr[diss_eq]["dG_rxn_eV_at_T_select"] == pytest.approx(dG_diss, abs=2e-3)
    # The forward barrier is at least the reaction free energy (no TS below the products)
    assert rr[diss_eq]["dG_act_eV_at_T_select"] >= max(0.0, dG_diss) - 1e-9


def test_export_drops_gas_species_missing_from_main(network, tmp_path):
    main = tmp_path / "main.yaml"
    _write_main(main)
    doc = yaml.safe_load(main.read_text())
    doc["phases"][0]["species"].remove("CO")
    doc["species"] = [s for s in doc["species"] if s["name"] != "CO"]
    main.write_text(yaml.safe_dump(doc))
    rep = export_mechanism_yaml(network, tmp_path / "cat.yaml", main_mechanism_yaml=main)
    assert rep["dropped_gas_species"] == ["CO"]
    assert any("not in main mechanism" in d["reason"] for d in rep["dropped_reactions"])
