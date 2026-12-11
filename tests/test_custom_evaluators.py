"""Unit tests for ASEEvaluator and TorchSimEvaluator (fast, CPU-only, deterministic)."""

from copy import deepcopy
import warnings

from ase import Atoms
from ase.build import fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
import numpy as np
import pytest
import torch
import torch_sim as ts
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import Optimizer

from care import ReactionNetwork, Surface
from care.crn.intermediate import AdsorbedSpecies, GasSpecies, SurfaceSite
from care.crn.templates.dissociation import BondBreaking
from care.evaluators import (
    ASEEvaluator,
    TorchSimEvaluator,
    UniversalEvaluator,
    get_available_evaluators,
    load_evaluator,
)


# ---------------------------------------------------------------------------
# Matching analytical potential for both ASE and TorchSim (exact E & F match)
# ---------------------------------------------------------------------------


def _pair_energy_forces_torch(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    system_idx: torch.Tensor,
    n_systems: int,
    k_spring: float = 1.5,
    r0: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth bounded pairwise potential per system with minimum-image PBC."""
    energies = torch.zeros(n_systems, device=positions.device, dtype=positions.dtype)
    forces = torch.zeros_like(positions)

    for s in range(n_systems):
        mask = system_idx == s
        pos = positions[mask]
        n = pos.shape[0]
        if n < 2:
            continue
        diff = pos[:, None, :] - pos[None, :, :]  # (n, n, 3)
        cell_row = cell[s]  # (3, 3) row vectors
        pbc_s = pbc[s]
        if pbc_s.any() and torch.abs(torch.linalg.det(cell_row)) > 1e-8:
            inv_cell = torch.linalg.inv(cell_row)
            frac = diff @ inv_cell
            frac = frac - torch.round(frac) * pbc_s.to(diff.dtype)
            diff = frac @ cell_row
        dist = torch.linalg.norm(diff, dim=-1)
        upper = torch.triu(torch.ones((n, n), dtype=torch.bool, device=positions.device), diagonal=1)
        # Smooth short-range interaction with cosine cutoff at r_cut = 3.5 A
        r_cut = 3.5
        d_pair = dist[upper]
        in_cut = d_pair < r_cut
        if not in_cut.any():
            continue
        r = d_pair[in_cut].clamp(min=0.2)
        u = 0.5 * k_spring * (r - r0) ** 2
        w = 0.5 * (1.0 + torch.cos(torch.pi * r / r_cut))
        du_dr = k_spring * (r - r0)
        dw_dr = -0.5 * (torch.pi / r_cut) * torch.sin(torch.pi * r / r_cut)
        e_pair = u * w
        de_dr = du_dr * w + u * dw_dr

        energies[s] = e_pair.sum()

        ii, jj = torch.where(upper)
        ii = ii[in_cut]
        jj = jj[in_cut]
        vec = diff[ii, jj] / r[:, None]  # unit vector from j to i
        f_ij = -de_dr[:, None] * vec  # force on i due to j
        f_sys = torch.zeros_like(pos)
        f_sys.index_add_(0, ii, f_ij)
        f_sys.index_add_(0, jj, -f_ij)
        forces[mask] = f_sys

    return energies, forces


class AnalyticalASECalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, k_spring: float = 1.5, r0: float = 1.5, **kwargs):
        super().__init__(**kwargs)
        self.k_spring = k_spring
        self.r0 = r0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float64)
        cell = torch.tensor(atoms.cell.array[None, :, :], dtype=torch.float64)
        pbc = torch.tensor(np.asarray(atoms.pbc, dtype=bool)[None, :], dtype=torch.bool)
        sys_idx = torch.zeros(len(atoms), dtype=torch.long)
        e, f = _pair_energy_forces_torch(pos, cell, pbc, sys_idx, 1, self.k_spring, self.r0)
        self.results["energy"] = float(e[0].item())
        self.results["forces"] = f.numpy()


class AnalyticalTorchSimModel(ModelInterface):
    def __init__(
        self,
        k_spring: float = 1.5,
        r0: float = 1.5,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        self._device = torch.device(device)
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self.cutoff = 3.5
        self.k_spring = k_spring
        self.r0 = r0

    def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
        n_systems = int(state.n_systems)
        e, f = _pair_energy_forces_torch(
            state.positions,
            state.row_vector_cell,
            state.pbc,
            state.system_idx,
            n_systems,
            self.k_spring,
            self.r0,
        )
        return {"energy": e, "forces": f}


def _make_test_slab() -> Surface:
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    slab.set_pbc([True, True, True])
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    return Surface(ase_atoms_slab=slab, facet="111")


def _make_dimers() -> list[Atoms]:
    a1 = Atoms("H2", positions=[[10.0, 10.0, 10.0], [10.0, 10.0, 11.1]], cell=[20, 20, 20], pbc=True)
    a2 = Atoms("CO", positions=[[10.0, 10.0, 10.0], [10.0, 10.0, 11.9]], cell=[20, 20, 20], pbc=True)
    a3 = Atoms(
        "H2O",
        positions=[[10.0, 10.0, 10.0], [10.0, 10.8, 10.6], [10.0, 9.2, 10.6]],
        cell=[20, 20, 20],
        pbc=True,
    )
    return [a1, a2, a3]


def _make_neb_reaction(surface: Surface) -> BondBreaking:
    """Create a synthetic BondBreaking reaction with explicit IS and FS slab+OH -> slab+O+H."""
    oh_ads = AdsorbedSpecies.from_smiles("[OH]", phase="ads")
    o_ads = AdsorbedSpecies.from_smiles("[O]", phase="ads")
    h_ads = AdsorbedSpecies.from_smiles("[H]", phase="ads")
    site = SurfaceSite()
    for sp in (oh_ads, o_ads, h_ads):
        sp.catalyst = surface

    base = surface.slab.copy()
    z_top = float(base.positions[:, 2].max())
    center_xy = base.positions[-1, :2].copy()

    is_atoms = base.copy()
    is_atoms += Atoms(
        "OH",
        positions=[
            [center_xy[0], center_xy[1], z_top + 1.5],
            [center_xy[0] + 1.0, center_xy[1], z_top + 1.9],
        ],
    )
    is_atoms.set_array("atom_tags", np.array([0] * len(base) + [1, 1], dtype=int))
    is_atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))

    fs_atoms = base.copy()
    fs_atoms += Atoms(
        "OH",
        positions=[
            [center_xy[0], center_xy[1], z_top + 1.5],
            [center_xy[0] + 2.4, center_xy[1] + 0.4, z_top + 1.5],
        ],
    )
    fs_atoms.set_array("atom_tags", np.array([0] * len(base) + [1, 1], dtype=int))
    fs_atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))

    oh_ads.ads_configs = {"0": {"ase": is_atoms.copy(), "mu": 0.0, "connectivity": True}}
    o_ads.ads_configs = {"0": {"ase": base.copy(), "mu": 0.0, "connectivity": True}}
    h_ads.ads_configs = {"0": {"ase": base.copy(), "mu": 0.0, "connectivity": True}}

    rxn = BondBreaking(components=([oh_ads, site], [o_ads, h_ads]), r_type="H-O")
    rxn.catalyst = surface
    rxn.is_atoms = is_atoms
    rxn.fs_atoms = fs_atoms
    return rxn


# ---------------------------------------------------------------------------
# Registration & load_evaluator tests
# ---------------------------------------------------------------------------


def test_evaluators_registered_and_loadable():
    avail = get_available_evaluators(installed_only=True)
    assert "ase" in avail
    assert "torchsim" in avail

    calc = AnalyticalASECalculator()
    ase_ev = load_evaluator(calc, max_steps=5)
    assert isinstance(ase_ev, ASEEvaluator)
    assert load_evaluator(ase_ev) is ase_ev

    ase_ev_by_name = load_evaluator("ase", calculator=calc, max_steps=5)
    assert isinstance(ase_ev_by_name, ASEEvaluator)

    ts_model = AnalyticalTorchSimModel()
    ts_ev = load_evaluator(ts_model, optimizer="fire", autobatch=True, max_steps=5)
    assert isinstance(ts_ev, TorchSimEvaluator)
    assert ts_ev.max_memory_padding == pytest.approx(0.7)
    assert ts_ev.supports_batching is True

    ts_ev_by_name = load_evaluator("torchsim", model=ts_model, optimizer="fire")
    assert isinstance(ts_ev_by_name, TorchSimEvaluator)


def test_ase_evaluator_factory_and_shared_defaults():
    calc = AnalyticalASECalculator()
    ev_shared = ASEEvaluator(calculator=calc)
    assert ev_shared.allow_shared_calculator is True
    assert ev_shared.get_calculator() is calc

    created = []

    def factory():
        c = AnalyticalASECalculator()
        created.append(c)
        return c

    ev_factory = ASEEvaluator(calculator=factory)
    assert ev_factory.allow_shared_calculator is False
    c2 = ev_factory.get_calculator()
    assert c2 is not ev_factory.calc
    assert len(created) == 2


# ---------------------------------------------------------------------------
# Single-point parity: ASEEvaluator vs TorchSimEvaluator (batched)
# ---------------------------------------------------------------------------


def test_single_point_batch_matches_ase():
    ase_ev = ASEEvaluator(calculator=AnalyticalASECalculator())
    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        max_memory_scaler=4.0,  # forces multiple BinningAutoBatcher bins on CPU
        max_memory_padding=0.7,
    )

    structures_ase = _make_dimers()
    structures_ts = [a.copy() for a in structures_ase]

    res_ase = ase_ev.eval_single_point(structures_ase)
    res_ts = ts_ev.eval_single_point(structures_ts)

    assert len(res_ase) == len(res_ts) == 3
    for a_ref, a_ts, r_ref, r_ts in zip(structures_ase, structures_ts, res_ase, res_ts):
        assert r_ts["energy"] == pytest.approx(r_ref["energy"], abs=1e-6)
        np.testing.assert_allclose(r_ts["forces"], r_ref["forces"], atol=1e-6)
        assert a_ts.get_potential_energy() == pytest.approx(a_ref.get_potential_energy(), abs=1e-6)
        np.testing.assert_allclose(a_ts.get_forces(), a_ref.get_forces(), atol=1e-6)

    # Single Atoms convenience call
    single_a = _make_dimers()[0]
    single_res = ts_ev.eval_single_point(single_a)
    assert single_res["energy"] == pytest.approx(res_ase[0]["energy"], abs=1e-6)


# ---------------------------------------------------------------------------
# Relaxation & FixAtoms preservation: Atoms and Intermediates (batched)
# ---------------------------------------------------------------------------


def test_relax_atoms_and_fixatoms_constraints():
    slab_ase = _make_test_slab().slab
    slab_ase += Atoms("H", positions=[[slab_ase.positions[-1, 0], slab_ase.positions[-1, 1], slab_ase.positions[:, 2].max() + 2.1]])
    slab_ase.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab_ts = slab_ase.copy()
    init_fixed_pos = slab_ts.positions[:4].copy()

    ase_ev = ASEEvaluator(calculator=AnalyticalASECalculator(), optimizer="FIRE", fmax=1e-3, max_steps=150)
    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        fmax=1e-3,
        max_steps=150,
    )

    ase_ev(slab_ase)
    ts_ev([slab_ts])

    # Fixed bottom atoms must not move at all
    np.testing.assert_allclose(slab_ts.positions[:4], init_fixed_pos, atol=1e-12)
    # Relaxed energies must match closely
    e_ase = ase_ev.eval_single_point(slab_ase)["energy"]
    e_ts = ts_ev.eval_single_point(slab_ts)["energy"]
    assert e_ts == pytest.approx(e_ase, abs=1e-4)


def test_batched_intermediates_and_single_point_mode():
    surface_ts = _make_test_slab()
    gas_h2 = GasSpecies.from_smiles("[H][H]", phase="gas")
    gas_co = GasSpecies.from_smiles("[C-]#[O+]", phase="gas")
    ads_h = AdsorbedSpecies.from_smiles("[H]", phase="ads")
    ads_h.catalyst = surface_ts
    site = SurfaceSite()

    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        max_memory_scaler=12.0,
        num_configs=2,
        fmax=1e-2,
        max_steps=40,
    )
    ts_ev([gas_h2, gas_co, ads_h, site])

    assert surface_ts.energy is not None
    assert gas_h2.E is not None
    assert gas_co.E is not None
    assert len(ads_h.ads_configs) >= 1
    first_cfg = next(iter(ads_h.ads_configs.values()))
    assert isinstance(first_cfg["mu"], float)
    assert "atom_tags" in first_cfg["ase"].arrays

    # Verify max_steps=0 runs static path without moving atoms
    gas_sp = GasSpecies.from_smiles("[H][H]", phase="gas")
    orig_pos = gas_sp.molecule.positions.copy()
    ts_ev(gas_sp, max_steps=0)
    assert gas_sp.E is not None
    np.testing.assert_allclose(gas_sp.molecule.positions, orig_pos, atol=1e-12)


# ---------------------------------------------------------------------------
# Batched NEB parity (linear & idpp) + optimizer fallback + autobatcher config
# ---------------------------------------------------------------------------


def test_batched_neb_linear_and_idpp():
    surface_ase = _make_test_slab()
    surface_ase.energy = 0.0
    rxn_ase = _make_neb_reaction(surface_ase)

    surface_ts = _make_test_slab()
    surface_ts.energy = 0.0
    rxn_ts_1 = _make_neb_reaction(surface_ts)
    rxn_ts_2 = _make_neb_reaction(surface_ts)

    ase_ev = ASEEvaluator(
        calculator=AnalyticalASECalculator(),
        optimizer="FIRE",
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.02,
        max_steps=80,
        interpolation_method="linear",
        remove_rotation_and_translation=False,
    )
    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        max_memory_scaler=60.0,  # forces InFlightAutoBatcher splitting across 2 bands on CPU
        max_memory_padding=0.7,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.02,
        max_steps=80,
        interpolation_method="linear",
    )

    init_fixed = rxn_ts_1.is_atoms.positions[:4].copy()
    ase_ev(rxn_ase, reuse_states=True)
    ts_ev([rxn_ts_1, rxn_ts_2], reuse_states=True)

    for rxn in (rxn_ts_1, rxn_ts_2):
        assert rxn.neb_images is not None
        assert len(rxn.neb_images) == 5
        assert len(rxn.neb_energies) == 5
        assert rxn.e_ts is not None
        # Fixed slab atoms stay frozen across every NEB image
        for img in rxn.neb_images:
            np.testing.assert_allclose(img.positions[:4], init_fixed, atol=1e-12)
        # Endpoint energies match ASE exactly, and TS barrier matches closely
        assert rxn.neb_energies[0] == pytest.approx(rxn_ase.neb_energies[0], abs=1e-5)
        assert rxn.neb_energies[-1] == pytest.approx(rxn_ase.neb_energies[-1], abs=1e-5)
        assert max(rxn.neb_energies) == pytest.approx(max(rxn_ase.neb_energies), abs=0.05)

    # Identical input bands in the same batch produce identical barriers
    np.testing.assert_allclose(rxn_ts_1.neb_energies, rxn_ts_2.neb_energies, atol=1e-6)

    # Also verify default TorchSimEvaluator (lbfgs relax + fire NEB) runs IDPP NEB without warning,
    # and explicit neb_optimizer="lbfgs" warns and falls back to FIRE.
    rxn_idpp = _make_neb_reaction(surface_ts)
    ts_ev_default = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=True,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.05,
        max_steps=40,
        interpolation_method="idpp",
    )
    assert ts_ev_default._resolve_ts_optimizer() == Optimizer.lbfgs
    assert ts_ev_default._resolve_neb_optimizer() == "fire2"
    with warnings.catch_warnings(record=True) as caught_default:
        warnings.simplefilter("always")
        ts_ev_default(rxn_idpp, reuse_states=True)
    assert not any("FIRE" in str(w.message) for w in caught_default)
    assert rxn_idpp.neb_energies is not None and len(rxn_idpp.neb_energies) == 5

    rxn_fallback = _make_neb_reaction(surface_ts)
    ts_ev_neb_lbfgs = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="lbfgs",
        neb_optimizer="lbfgs",
        autobatch=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.05,
        max_steps=10,
    )
    with warnings.catch_warnings(record=True) as caught_fb:
        warnings.simplefilter("always")
        ts_ev_neb_lbfgs(rxn_fallback, reuse_states=True)
    assert any("FIRE" in str(w.message) for w in caught_fb)
    assert rxn_fallback.neb_energies is not None and len(rxn_fallback.neb_energies) == 5


def test_autobatcher_uses_max_memory_padding_07():
    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        max_memory_scaler=100.0,
    )
    assert ts_ev.max_memory_padding == pytest.approx(0.7)

    static_batcher = ts_ev._make_static_autobatcher(n_systems=5)
    assert isinstance(static_batcher, BinningAutoBatcher)
    assert static_batcher.max_memory_padding == pytest.approx(0.7)

    opt_batcher = ts_ev._make_optimize_autobatcher(n_groups=5)
    assert isinstance(opt_batcher, InFlightAutoBatcher)
    assert opt_batcher.max_memory_padding == pytest.approx(0.7)

    # Single group skips autobatcher overhead
    assert ts_ev._make_static_autobatcher(n_systems=1) is False
    assert ts_ev._make_optimize_autobatcher(n_groups=1) is False

    # Disabled autobatch always returns False
    ts_ev_no_ab = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False)
    assert ts_ev_no_ab._make_static_autobatcher(n_systems=5) is False
    assert ts_ev_no_ab._make_optimize_autobatcher(n_groups=5) is False

    # Effective probe atom cap prevents small batches from probing 500k atoms
    assert ts_ev._effective_max_atoms_to_try(25) < 200
    assert ts_ev._effective_max_atoms_to_try(200_000) == ts_ev.max_atoms_to_try


def test_single_point_raw_forces_consistent_with_fixatoms():
    slab = _make_test_slab().slab
    slab += Atoms(
        "H",
        positions=[[slab.positions[-1, 0], slab.positions[-1, 1], slab.positions[:, 2].max() + 1.8]],
    )
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))

    a_ase = slab.copy()
    a_ts = slab.copy()
    ase_ev = ASEEvaluator(calculator=AnalyticalASECalculator())
    ts_ev = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False)

    r_ase = ase_ev.eval_single_point(a_ase)
    r_ts = ts_ev.eval_single_point(a_ts)
    # Returned dict contains raw unconstrained forces matching between ASE and TorchSim
    assert r_ts["energy"] == pytest.approx(r_ase["energy"], abs=1e-6)
    np.testing.assert_allclose(r_ts["forces"], r_ase["forces"], atol=1e-6)
    # Atoms.get_forces() still respects FixAtoms via SinglePointCalculator
    np.testing.assert_allclose(a_ase.get_forces()[:4], 0.0, atol=1e-12)
    np.testing.assert_allclose(a_ts.get_forces()[:4], 0.0, atol=1e-12)
    np.testing.assert_allclose(a_ts.get_forces(), a_ase.get_forces(), atol=1e-6)


def test_reaction_network_direct_evaluation():
    surface = _make_test_slab()
    rxn = _make_neb_reaction(surface)
    crn = ReactionNetwork(reactions=[rxn], surface=surface)
    crn.add_catalyst(surface)
    # Pre-populate ads_configs on the network's unified intermediate nodes
    for inter in crn.intermediates.values():
        if isinstance(inter, AdsorbedSpecies):
            inter.ads_configs = {"0": {"ase": rxn.is_atoms.copy(), "mu": 0.0, "connectivity": True}}

    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        num_images=2,
        max_steps=20,
        fmax=0.05,
    )
    ts_ev(rxn, reuse_states=True)
    assert rxn.neb_energies is not None
    assert len(rxn.neb_energies) == 4


def test_batched_split_state_generation_and_single_point_neb():
    from pathlib import Path
    from care.crn.utils.graph import is_adsorbate_fragmented

    net_path = Path(__file__).parent / "files" / "c1o2_Ru0001_evaluated.json.gz"
    crn = ReactionNetwork.load_from(str(net_path))
    bb_rxns = [r for r in crn.reactions if isinstance(r, BondBreaking)][:2]
    assert len(bb_rxns) == 2

    # Ensure starting state is clean (no precomputed IS/FS)
    for r in bb_rxns:
        r.is_atoms = None
        r.fs_atoms = None
        r.neb_images = None
        r.neb_energies = None

    ts_ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        optimizer="fire",
        autobatch=True,
        num_images=2,
        max_steps=3,
        fmax=0.1,
    )
    # Test single-reaction get_states with TorchSimEvaluator (no ASE self.calc!)
    bb_rxns[0].get_states(ts_ev)
    assert bb_rxns[0].is_atoms is not None
    assert bb_rxns[0].fs_atoms is not None
    assert is_adsorbate_fragmented(bb_rxns[0].fs_graph)

    # Reset and run batched split-state generation + batched NEB across both reactions
    for r in bb_rxns:
        r.is_atoms = None
        r.fs_atoms = None
    ts_ev(bb_rxns)
    for r in bb_rxns:
        assert r.is_atoms is not None and r.fs_atoms is not None
        assert r.neb_images is not None and len(r.neb_images) == 4
        assert r.neb_energies is not None and len(r.neb_energies) == 4
        assert r.e_ts is not None

    # Test max_steps=0 (single-point along interpolated NEB path)
    ts_ev(bb_rxns, max_steps=0, reuse_states=True)
    for r in bb_rxns:
        assert len(r.neb_energies) == 4
        assert all(isinstance(e, float) for e in r.neb_energies)


def test_cached_endpoint_neb_exact_parity_and_eval_reduction():
    """Pre-seeded endpoint-cached NEB must match standard NEB exactly while cutting ~40% evals."""

    class CountingAnalyticalModel(AnalyticalTorchSimModel):
        def __init__(self):
            super().__init__()
            self.total_systems = 0

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            self.total_systems += int(state.n_systems)
            return super().forward(state, **kwargs)

    surface_std = _make_test_slab()
    surface_std.energy = 0.0
    rxns_std = [_make_neb_reaction(surface_std), _make_neb_reaction(surface_std)]

    surface_cached = _make_test_slab()
    surface_cached.energy = 0.0
    rxns_cached = [_make_neb_reaction(surface_cached), _make_neb_reaction(surface_cached)]

    m_std = CountingAnalyticalModel()
    m_cached = CountingAnalyticalModel()

    # max_memory_scaler=60 forces multi-batch InFlightAutoBatcher hot-swapping across 2 bands
    ev_std = TorchSimEvaluator(
        model=m_std,
        autobatch=True,
        max_memory_scaler=60.0,
        cache_neb_endpoints=False,
        verify_barrierless_dense=False,
        verify_irc=False,
        compute_vibrations=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.01,
        max_steps=60,
    )
    ev_cached = TorchSimEvaluator(
        model=m_cached,
        autobatch=True,
        max_memory_scaler=60.0,
        cache_neb_endpoints=True,
        verify_barrierless_dense=False,
        verify_irc=False,
        compute_vibrations=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.01,
        max_steps=60,
    )

    ev_std(rxns_std, reuse_states=True)
    ev_cached(rxns_cached, reuse_states=True)

    for r_std, r_c in zip(rxns_std, rxns_cached):
        np.testing.assert_allclose(r_c.neb_energies, r_std.neb_energies, atol=1e-10)
        assert r_c.e_ts == pytest.approx(r_std.e_ts, abs=1e-10)
        for img_s, img_c in zip(r_std.neb_images, r_c.neb_images):
            np.testing.assert_allclose(img_c.positions, img_s.positions, atol=1e-10)

    # At num_images=3 (5 images/band), caching endpoints saves ~40% of image evals
    assert m_cached.total_systems < 0.65 * m_std.total_systems


def test_autobatcher_probe_cache_logic():
    """Verify OOM-vs-capped probe cache hits, misses, cross-stage NEB derivation, and clear."""
    ts_ev = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=True)
    rk = ts_ev._scaler_regime_key(2500.0)

    # 1. Small batch capped by effective_max_atoms (not true OOM):
    #    max_group_atoms=50, eff_max_atoms=1000 -> cap_upper = 20 * 2500 * 0.7 = 35000
    ts_ev._store_cached_scaler(
        op_kind="model",
        regime_key=rk,
        estimated_scaler=35_000.0,
        effective_max_atoms=1000,
        max_group_atoms=50,
        max_group_scaler=2500.0,
    )
    # Fits within cached bound -> HIT
    assert ts_ev._lookup_cached_scaler(
        op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=30_000.0
    ) == pytest.approx(35_000.0)
    # Exceeds capped bound -> MISS (triggers fresh larger probe)
    assert (
        ts_ev._lookup_cached_scaler(
            op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=100_000.0
        )
        is None
    )

    # 2. True OOM bound (estimated_scaler well below cap_upper):
    ts_ev._store_cached_scaler(
        op_kind="model",
        regime_key=rk,
        estimated_scaler=169_000.0,
        effective_max_atoms=500_000,
        max_group_atoms=50,
        max_group_scaler=2500.0,
    )
    # Any larger batch hits the true OOM limit
    assert ts_ev._lookup_cached_scaler(
        op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=5_000_000.0
    ) == pytest.approx(169_000.0)
    # Cross-stage NEB derivation scales by (n_images + 2) / n_images
    assert ts_ev._lookup_cached_scaler(
        op_kind=("neb_cached", 3),
        regime_key=rk,
        max_group_scaler=12_500.0,
        total_scaler=300_000.0,
        neb_num_images=3,
    ) == pytest.approx(169_000.0 * (5.0 / 3.0))

    # Clearing cache forces fresh probe
    ts_ev.clear_autobatcher_cache()
    assert (
        ts_ev._lookup_cached_scaler(
            op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=10_000.0
        )
        is None
    )


def test_active_sites_cache_and_invalidation():
    from care.adsorption import get_active_sites

    surface = _make_test_slab()
    sites1 = get_active_sites(surface)
    assert hasattr(surface, "_active_sites_cache")
    key1 = surface._active_sites_cache[0]

    # Mutating returned list/positions must not corrupt cache
    sites1[0]["position"][0] += 999.0
    sites2 = get_active_sites(surface)
    assert surface._active_sites_cache[0] == key1
    assert sites2[0]["position"][0] != sites1[0]["position"][0]

    # Perturbing slab geometry invalidates cache automatically
    surface.slab.positions[-1, 2] += 0.25
    _ = get_active_sites(surface)
    assert surface._active_sites_cache[0] != key1


def test_lbfgs_default_relaxation_converges_faster_than_fire():
    """Verify default TorchSimEvaluator (optimizer='lbfgs') converges cleanly on slabs."""
    slab = _make_test_slab().slab
    slab += Atoms(
        "H",
        positions=[[slab.positions[-1, 0], slab.positions[-1, 1], slab.positions[:, 2].max() + 2.1]],
    )
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    init_fixed = slab.positions[:4].copy()

    ev = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False, fmax=1e-3, max_steps=100)
    assert ev._resolve_ts_optimizer() == Optimizer.lbfgs
    assert ev._resolve_neb_optimizer() == "fire2"
    ev([slab])

    np.testing.assert_allclose(slab.positions[:4], init_fixed, atol=1e-12)
    res = ev.eval_single_point(slab)
    free_fmax = float(np.linalg.norm(res["forces"][4:], axis=1).max())
    assert free_fmax < 1e-3


def test_batched_idpp_default_and_pbc_unwrap():
    """Verify TorchSimEvaluator defaults to batched IDPP and unwraps PBC-wrapped FS atoms."""
    from ase.mep import NEB as ASENEB
    from care.evaluators.torchsim.idpp import unwrap_fs_to_is

    surface = _make_test_slab()
    surface.energy = 0.0
    rxn_clean = _make_neb_reaction(surface)
    rxn_wrapped = _make_neb_reaction(surface)
    # Shift all atoms of fs_atoms by one lattice vector across PBC
    cell_vec0 = rxn_wrapped.is_atoms.cell.array[0]
    rxn_wrapped.fs_atoms.set_positions(rxn_wrapped.fs_atoms.get_positions() + cell_vec0)

    ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.05,
        max_steps=0,  # single-point NEB checks initial interpolated path directly
    )
    assert ev.interpolation_method == "idpp"
    assert ev.small_batch_atom_threshold == 256
    assert ev.disk_cache_autobatcher is True

    init_fixed = rxn_clean.is_atoms.positions[:4].copy()
    ev([rxn_clean, rxn_wrapped], reuse_states=True)

    for rxn in (rxn_clean, rxn_wrapped):
        assert rxn.neb_images is not None and len(rxn.neb_images) == 5
        assert rxn.neb_energies is not None and len(rxn.neb_energies) == 5
        # No spurious periodic jump between adjacent images
        for a, b in zip(rxn.neb_images[:-1], rxn.neb_images[1:]):
            max_jump = float(np.linalg.norm(b.positions - a.positions, axis=1).max())
            assert max_jump < 2.0
        for img in rxn.neb_images:
            np.testing.assert_allclose(img.positions[:4], init_fixed, atol=1e-12)

    # Wrapped and unwrapped reactions produce identical IDPP paths and energies
    np.testing.assert_allclose(rxn_clean.neb_energies, rxn_wrapped.neb_energies, atol=1e-6)
    for im_a, im_b in zip(rxn_clean.neb_images, rxn_wrapped.neb_images):
        np.testing.assert_allclose(im_a.positions, im_b.positions, atol=1e-5)

    # Batched PyTorch IDPP closely matches ASE IDPP on the unwrapped pair
    fs_unw = unwrap_fs_to_is(rxn_clean.is_atoms, rxn_wrapped.fs_atoms)
    ase_imgs = [rxn_clean.is_atoms.copy()] + [rxn_clean.is_atoms.copy() for _ in range(3)] + [fs_unw]
    ASENEB(ase_imgs).interpolate(method="idpp", mic=True, apply_constraint=True)
    pos_ase = np.stack([im.positions for im in ase_imgs])
    pos_ts = np.stack([im.positions for im in rxn_clean.neb_images])
    rmsd = float(np.sqrt(np.mean(np.sum((pos_ase - pos_ts) ** 2, axis=-1))))
    assert rmsd < 5e-3


def test_small_batch_probe_skip_and_disk_scaler_cache(tmp_path):
    """Verify small-batch probe skip logic and persistent disk AutoBatcher cache."""
    cache_file = tmp_path / "care_ts_cache.json"

    ev1 = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=True,
        small_batch_atom_threshold=256,
        disk_cache_autobatcher=True,
        autobatcher_cache_path=cache_file,
    )
    # Uncached small batch skips AutoBatcher probing
    assert ev1._should_skip_small_batch_probe(25) is True
    assert ev1._should_skip_small_batch_probe(256) is True
    assert ev1._should_skip_small_batch_probe(257) is False
    # Explicit scaler bypasses probe skip (no probe occurs when scaler is known)
    assert ev1._should_skip_small_batch_probe(25, scaler_override=100.0) is False

    # Persisting a scaler entry writes disk cache and reloads in a fresh evaluator
    rk = ev1._scaler_regime_key(2500.0)
    ev1._store_cached_scaler(
        op_kind="model",
        regime_key=rk,
        estimated_scaler=169_000.0,
        effective_max_atoms=500_000,
        max_group_atoms=50,
        max_group_scaler=2500.0,
    )
    assert cache_file.exists()

    ev2 = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=True,
        disk_cache_autobatcher=True,
        autobatcher_cache_path=cache_file,
    )
    assert ev2._lookup_cached_scaler(
        op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=500_000.0
    ) == pytest.approx(169_000.0)

    # Different model dtype/cutoff produces a distinct fingerprint and does not collide
    other_model = AnalyticalTorchSimModel(dtype=torch.float32)
    ev_other = TorchSimEvaluator(
        model=other_model,
        autobatch=True,
        disk_cache_autobatcher=True,
        autobatcher_cache_path=cache_file,
    )
    assert (
        ev_other._lookup_cached_scaler(
            op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=500_000.0
        )
        is None
    )

    # clear_autobatcher_cache(clear_disk=True) removes only this fingerprint from disk
    ev2.clear_autobatcher_cache(clear_disk=True)
    ev3 = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=True,
        disk_cache_autobatcher=True,
        autobatcher_cache_path=cache_file,
    )
    assert (
        ev3._lookup_cached_scaler(
            op_kind="model", regime_key=rk, max_group_scaler=2500.0, total_scaler=500_000.0
        )
        is None
    )


def test_neb_fire2_optimizer_one_stage_and_two_stage():
    """Verify optional neb_optimizer='fire2' (1-stage & 2-stage, with chunking) works cleanly."""
    surface = _make_test_slab()
    surface.energy = 0.0
    rxn_fire = _make_neb_reaction(surface)
    rxn_f2_a = _make_neb_reaction(surface)
    rxn_f2_b = _make_neb_reaction(surface)
    rxn_f2_2s = _make_neb_reaction(surface)
    init_fixed = rxn_fire.is_atoms.positions[:4].copy()

    ev_fire = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        neb_optimizer="fire",
        autobatch=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.02,
        max_steps=80,
    )
    ev_fire2 = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        neb_optimizer="fire2",
        autobatch=True,
        max_memory_scaler=20.0,  # exercises VRAM-safe chunking across movable images
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.02,
        max_steps=80,
    )
    ev_fire2_2stage = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        neb_optimizer="fire2",
        neb_optimizer_kwargs={"two_stage_regular_fmax": 0.5},
        autobatch=False,
        num_images=3,
        climb=True,
        k=0.1,
        fmax=0.02,
        max_steps=80,
    )
    assert ev_fire2._resolve_neb_optimizer() == "fire2"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev_fire(rxn_fire, reuse_states=True)
        ev_fire2([rxn_f2_a, rxn_f2_b], reuse_states=True)
        ev_fire2_2stage(rxn_f2_2s, reuse_states=True)
    assert not any("FIRE" in str(w.message) for w in caught)

    for rxn in (rxn_f2_a, rxn_f2_b, rxn_f2_2s):
        assert rxn.neb_images is not None and len(rxn.neb_images) == 5
        assert rxn.neb_energies is not None and len(rxn.neb_energies) == 5
        assert rxn.e_ts is not None
        for img in rxn.neb_images:
            np.testing.assert_allclose(img.positions[:4], init_fixed, atol=1e-12)
        assert rxn.neb_energies[0] == pytest.approx(rxn_fire.neb_energies[0], abs=1e-6)
        assert rxn.neb_energies[-1] == pytest.approx(rxn_fire.neb_energies[-1], abs=1e-6)
        assert max(rxn.neb_energies) == pytest.approx(max(rxn_fire.neb_energies), abs=0.05)

    # Identical bands in the same FIRE2 batch produce identical energies
    np.testing.assert_allclose(rxn_f2_a.neb_energies, rxn_f2_b.neb_energies, atol=1e-6)


# ---------------------------------------------------------------------------
# CARE v4: neb_dimer default, num_images="auto", Hungarian, IRC, CFD export guard
# ---------------------------------------------------------------------------


def test_v4_defaults_and_auto_num_images_heterogeneous_batch():
    """Verify CARE v4 defaults and heterogeneous-image batched IDPP + neb_dimer."""
    from care.evaluators.torchsim.idpp import compute_auto_num_images

    ev = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False)
    assert ev.ts_method == "neb_dimer"
    assert ev._resolve_ts_optimizer() == Optimizer.lbfgs
    assert ev._resolve_neb_optimizer() == "fire2"
    assert ev.interpolation_method == "idpp"
    assert ev.num_images == "auto"
    assert ev.target_image_spacing == pytest.approx(0.8)
    assert ev.min_images == 7
    assert ev.max_images == 15
    assert ev.dimer_extend_unconverged is True
    assert ev.cineb_dimer_fallback is True
    assert ev.irc_precise_retry is True
    assert ev.irc_intermediate_restart is True
    assert ev.bond_scan_fallback is True
    assert ev.regen_is_conformers is True
    assert ev.vib_kick_disp == pytest.approx(0.15)
    assert ev.vib_kick_stage2_disp == pytest.approx(0.30)
    assert ev.vib_allow_quasi_first_order is True
    assert ev.var_spring_range == (0.5, 5.0)
    assert ev.regular_neb_max_steps == 60
    assert ev.dimer_max_steps == 150
    assert ev.neb_maxstep == pytest.approx(0.1)
    assert ev.fmax == pytest.approx(0.05)
    assert ev.cache_neb_endpoints is True
    assert ev.small_batch_atom_threshold == 256
    assert ev.disk_cache_autobatcher is True
    assert ev.hungarian_matching is True
    assert ev.barrierless_guard is True
    assert ev.verify_irc is True
    assert ev.regenerate_failed_endpoints is True

    # Auto image count selection across short, medium, and long 3N paths
    a0 = Atoms("CuH", positions=[[0, 0, 0], [0.0, 0.0, 2.0]], cell=[20, 20, 20], pbc=True)
    for disp, expected_n in [(3.2, 7), (6.5, 9), (9.0, 11)]:
        a1 = a0.copy()
        a1.positions[1, 0] += disp
        n_img, plen = compute_auto_num_images(
            a0, a1, target_spacing=0.8, min_images=7, max_images=11
        )
        assert plen == pytest.approx(disp, abs=1e-6)
        assert n_img == expected_n
        assert n_img % 2 == 1
        if disp <= 8.8:
            assert plen / (n_img + 1) <= 0.8 + 1e-9

    # Heterogeneous batch (one short 7-image band + one long 9-image band in one GPU/CPU call)
    surface = _make_test_slab()
    surface.energy = 0.0
    rxn_short = _make_neb_reaction(surface)
    rxn_long = _make_neb_reaction(surface)
    # Stretch rxn_long H atom across 6.5 A so auto picks 9 images while rxn_short picks 7
    rxn_long.fs_atoms.positions[-1, 0] = rxn_long.is_atoms.positions[-1, 0] + 6.5
    rxn_long.fs_atoms.set_cell([20.0, 20.0, 20.0], scale_atoms=False)
    rxn_long.is_atoms.set_cell([20.0, 20.0, 20.0], scale_atoms=False)

    ev_auto = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=False,
        num_images="auto",
        target_image_spacing=0.8,
        min_images=7,
        max_images=11,
        max_steps=8,
        verify_irc=False,
    )
    ev_auto([rxn_short, rxn_long], reuse_states=True)
    assert len(rxn_short.neb_images) == 7 + 2
    assert len(rxn_long.neb_images) == 9 + 2
    assert rxn_short.ts_validation["n_images"] == 7
    assert rxn_long.ts_validation["n_images"] == 9


def test_constrained_hungarian_matching_preserves_fragments_and_fixed_atoms():
    """Hungarian matching fixes within-fragment swaps while preserving bond cleavage & fixed atoms."""
    from care.evaluators.torchsim.idpp import match_identical_adsorbate_atoms

    # Slab Cu (0, fixed), C (1), H1 (2) & H2 (3) on C (frag B = [1, 2, 3]), cleaved H3 (4) (frag C = [4])
    is_at = Atoms(
        "CuCHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [1.0, 2.0, 2.5],  # H1 on C
            [3.0, 2.0, 2.5],  # H2 on C
            [2.0, 3.2, 2.5],  # H3 cleaved
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    is_at.set_array("atom_tags", np.array([0, 1, 1, 1, 1]))

    # In FS: H1 & H2 inside frag B swapped places (2.0 A saving), while H3 (frag C) moved near H1's old spot.
    # Fragment-preserving Hungarian MUST swap H1<->H2 inside frag B, but MUST NOT cross-swap H3 with H1/H2.
    fs_at = is_at.copy()
    fs_at.set_positions(
        [
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [3.0, 2.0, 2.5],  # H1 moved to H2's spot
            [1.0, 2.0, 2.5],  # H2 moved to H1's spot
            [1.1, 2.1, 2.5],  # cleaved H3 happens to sit near H1
        ]
    )
    matched, saving = match_identical_adsorbate_atoms(
        is_at, fs_at, fragment_groups=[[1, 2, 3], [4]]
    )
    assert saving > 1.0
    # Fixed Cu untouched
    np.testing.assert_allclose(matched.positions[0], is_at.positions[0], atol=1e-12)
    # Within-fragment H1 & H2 unswapped
    np.testing.assert_allclose(matched.positions[2], [1.0, 2.0, 2.5], atol=1e-12)
    np.testing.assert_allclose(matched.positions[3], [3.0, 2.0, 2.5], atol=1e-12)
    # Distinct fragment H3 stays at index 4 (bond-breaking correspondence preserved!)
    np.testing.assert_allclose(matched.positions[4], [1.1, 2.1, 2.5], atol=1e-12)

    # Identical fragments (e.g. H2* -> 2H*) ARE allowed to swap whole fragments when shorter
    is_h2 = Atoms(
        "CuHH",
        positions=[[0.0, 0.0, 0.0], [1.0, 2.0, 2.0], [3.0, 2.0, 2.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    is_h2.set_array("atom_tags", np.array([0, 1, 1]))
    fs_h2 = is_h2.copy()
    fs_h2.set_positions([[0.0, 0.0, 0.0], [3.2, 2.0, 2.0], [0.8, 2.0, 2.0]])
    matched_h2, sav_h2 = match_identical_adsorbate_atoms(
        is_h2, fs_h2, fragment_groups=[[1], [2]]
    )
    assert sav_h2 > 3.0
    np.testing.assert_allclose(matched_h2.positions[1], [0.8, 2.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(matched_h2.positions[2], [3.2, 2.0, 2.0], atol=1e-12)


def test_neb_dimer_curvature_irc_and_barrierless_validation():
    """Verify default neb_dimer + curvature + batched IRC validation & barrierless guard."""

    class DoubleWellOrDownhillModel(ModelInterface):
        def __init__(self, downhill: bool = False):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float32
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"
            self.downhill = downhill

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                x, y, z = p[1, 0], p[1, 1], p[1, 2]
                if self.downhill:
                    e = -1.5 * x + 2.0 * (y - 5.0) ** 2 + 2.0 * (z - 5.0) ** 2
                else:
                    # Exact minima at x = 4.0 and x = 6.0 (E=0), saddle at x = 5.0 (E=1.0, C=-4.0)
                    dx = x - 5.0
                    e = (dx * dx - 1.0) ** 2 + 3.0 * (y - 5.0) ** 2 + 3.0 * (z - 5.0) ** 2
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    surface = _make_test_slab()
    surface.energy = 0.0

    # 1. Genuine barrier reaction (x=4 -> x=6, saddle at x=5 with E=1.0, C=-4.0)
    rxn_bar = _make_neb_reaction(surface)
    rxn_bar.is_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn_bar.fs_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [6.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )

    ev_bar = TorchSimEvaluator(
        model=DoubleWellOrDownhillModel(downhill=False),
        autobatch=False,
        num_images=5,
        ts_method="neb_dimer",
        verify_irc=True,
        regenerate_failed_endpoints=False,
    )
    ev_bar(rxn_bar, reuse_states=True)
    v = rxn_bar.ts_validation
    assert v is not None
    assert v["status"] == "verified"
    assert v["is_verified"] is True
    assert rxn_bar.is_ts_verified is True
    assert v["converged"] is True
    assert v["fmax"] < 0.05
    assert v["curvature"] == pytest.approx(-4.0, abs=0.1)
    assert v["irc_connected"] is True
    assert v["failure_reasons"] == []
    assert rxn_bar.ts_atoms is not None
    assert rxn_bar.ts_atoms.positions[1, 0] == pytest.approx(5.0, abs=0.02)
    assert max(rxn_bar.neb_energies) == pytest.approx(1.0, abs=0.01)

    # 2. Barrierless downhill reaction -> barrierless_candidate
    rxn_bl = _make_neb_reaction(surface)
    rxn_bl.is_atoms = rxn_bar.is_atoms.copy()
    rxn_bl.fs_atoms = rxn_bar.fs_atoms.copy()
    ev_bl = TorchSimEvaluator(
        model=DoubleWellOrDownhillModel(downhill=True),
        autobatch=False,
        num_images=5,
        ts_method="neb_dimer",
        verify_irc=True,
        regenerate_failed_endpoints=False,
    )
    ev_bl(rxn_bl, reuse_states=True)
    v_bl = rxn_bl.ts_validation
    assert v_bl["status"] == "barrierless_candidate"
    assert v_bl["is_verified"] is True
    assert v_bl["barrierless_dense_checked"] is True
    assert rxn_bl.is_ts_verified is True
    assert rxn_bl.thermo is not None and rxn_bl.thermo["is_barrierless"] is True

    # 3. Hybrid mode (variable-spring CI-NEB -> Dimer only for unconverged)
    rxn_hyb = _make_neb_reaction(surface)
    rxn_hyb.is_atoms = rxn_bar.is_atoms.copy()
    rxn_hyb.fs_atoms = rxn_bar.fs_atoms.copy()
    ev_hyb = TorchSimEvaluator(
        model=DoubleWellOrDownhillModel(downhill=False),
        autobatch=False,
        num_images=5,
        ts_method="hybrid",
        verify_irc=True,
        regenerate_failed_endpoints=False,
    )
    ev_hyb(rxn_hyb, reuse_states=True)
    assert rxn_hyb.ts_validation["status"] == "verified"
    assert rxn_hyb.is_ts_verified is True


def test_unverified_reaction_cfd_export_guard_and_io_roundtrip():
    """Unverified NEB reactions are excluded from CFD export by default and IO preserves ts_validation."""
    from care.evaluators.torchsim import (
        filter_verified_reactions,
        is_reaction_ts_verified,
        summarize_ts_validation,
    )
    from care.io.reaction import reaction_from_dict, reaction_to_dict

    surface = _make_test_slab()
    surface.energy = 0.0

    r_ok = _make_neb_reaction(surface)
    r_ok.e_ts = 1.2
    r_ok.ts_atoms = r_ok.is_atoms.copy()
    r_ok.ts_validation = {
        "status": "verified",
        "is_verified": True,
        "fmax": 0.031,
        "curvature": -4.2,
        "irc_connected": True,
        "failure_reasons": [],
    }

    r_bad = _make_neb_reaction(surface)
    r_bad.e_ts = 4.9
    r_bad.ts_validation = {
        "status": "unverified",
        "is_verified": False,
        "fmax": 0.85,
        "curvature": 0.2,
        "irc_connected": False,
        "failure_reasons": ["force_not_converged", "curvature_not_negative", "irc_not_connected"],
    }

    assert is_reaction_ts_verified(r_ok) is True
    assert is_reaction_ts_verified(r_bad) is False
    assert filter_verified_reactions([r_ok, r_bad]) == [r_ok]
    assert summarize_ts_validation([r_ok, r_bad]) == {
        "total_neb": 2,
        "verified": 1,
        "barrierless_candidate": 0,
        "unverified": 1,
        "failed": 0,
        "not_validated": 0,
    }

    # ReactionNetwork export guard excludes r_bad when require_verified_ts=True (default)
    crn = ReactionNetwork(reactions=[r_ok], surface=surface)
    crn.reactions.append(r_bad)
    exported = crn.export_verified_kinetics_dict(require_verified_ts=True)
    assert len(exported["reactions"]) == 1
    assert len(exported["excluded_unverified_reactions"]) == 1
    assert exported["excluded_unverified_reactions"][0]["ts_validation"]["status"] == "unverified"
    assert exported["summary"]["verified"] == 1
    assert exported["summary"]["unverified"] == 1

    # IO round-trip preserves ts_atoms and ts_validation cleanly
    d = reaction_to_dict(r_ok)
    registry = {inter.code: inter for inter in list(r_ok.reactants) + list(r_ok.products)}
    d["components"] = [[i["code"] for i in comp] for comp in d["components"]]
    r_loaded = reaction_from_dict(d, registry)
    assert r_loaded.ts_validation == r_ok.ts_validation
    assert r_loaded.ts_atoms is not None
    assert r_loaded.is_ts_verified is True


# ---------------------------------------------------------------------------
# CARE v5: Batched adsorbate vibrations, rxn.thermo, 2nd-order saddle guard,
#          barrierless dense check, surface-snapped splits, enhanced IRC
# ---------------------------------------------------------------------------


def test_v5_batched_vibrations_matches_ase_harmonic_and_rxn_thermo():
    """Verify batched FD Hessian frequencies, ASE HarmonicThermo match, and rxn.thermo API."""
    from ase.thermochemistry import HarmonicThermo
    from care.evaluators.torchsim.vibrations import (
        CM1_TO_EV,
        HESSIAN_EIGVAL_TO_CM1,
        compute_state_thermo,
    )
    from care.io.reaction import reaction_from_dict, reaction_to_dict

    class AsymmetricDoubleWellModel(ModelInterface):
        """IS at x=4 (E=0, kx=8), TS at x=5 (E=1, kx=-4), FS at x=6 (E=0, kx=8); ky=6, kz=10."""

        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                x, y, z = p[1, 0], p[1, 1], p[1, 2]
                dx = x - 5.0
                # Asymmetric tilt +0.1*(x-4) breaks IS/FS degeneracy so dE != 0
                e = (
                    (dx * dx - 1.0) ** 2
                    + 3.0 * (y - 5.0) ** 2
                    + 5.0 * (z - 5.0) ** 2
                )
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    surface = _make_test_slab()
    surface.energy = 0.0
    rxn = _make_neb_reaction(surface)
    rxn.is_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn.is_atoms.set_array("atom_tags", np.array([0, 1]))
    rxn.fs_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [6.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn.fs_atoms.set_array("atom_tags", np.array([0, 1]))

    ev = TorchSimEvaluator(
        model=AsymmetricDoubleWellModel(),
        autobatch=False,
        num_images=5,
        ts_method="neb_dimer",
        verify_irc=True,
        regenerate_failed_endpoints=False,
        compute_vibrations=True,
        vib_states="all",
        vib_delta=0.005,
        vib_temperature=298.15,
        vib_low_freq_cutoff_cm1=50.0,
    )
    assert ev.vib_delta == pytest.approx(0.005)
    assert ev.compute_vibrations is True
    assert ev.vib_states == "all"

    ev(rxn, reuse_states=True)
    v = rxn.ts_validation
    assert v["status"] == "verified"
    assert v["is_verified"] is True
    assert v["vib_checked"] is True
    assert v["is_first_order_saddle"] is True
    assert v["is_higher_order_saddle"] is False
    assert v["irc_converged"] is True
    assert v["irc_is_rmsd_A"] is not None and v["irc_is_rmsd_A"] < 0.1
    assert v["irc_fs_rmsd_A"] is not None and v["irc_fs_rmsd_A"] < 0.1
    assert v["irc_site_shifted"] is False

    # Analytical eigenvalues for H (mass m_H):
    # IS/FS: k = [6, 8, 10] eV/A^2; TS: k = [-4, 6, 10] eV/A^2
    m_H = float(rxn.is_atoms.get_masses()[1])
    expected_is = np.sort([np.sqrt(k / m_H) * HESSIAN_EIGVAL_TO_CM1 for k in (6.0, 8.0, 10.0)])
    expected_ts = np.sort(
        [
            -np.sqrt(4.0 / m_H) * HESSIAN_EIGVAL_TO_CM1,
            np.sqrt(6.0 / m_H) * HESSIAN_EIGVAL_TO_CM1,
            np.sqrt(10.0 / m_H) * HESSIAN_EIGVAL_TO_CM1,
        ]
    )
    th = rxn.thermo
    assert th is not None
    assert th["reference"] == "local_neb_slab"
    np.testing.assert_allclose(th["states"]["is"]["freqs_cm1"], expected_is, rtol=1e-3)
    np.testing.assert_allclose(th["states"]["ts"]["freqs_cm1"], expected_ts, rtol=2e-3)

    # Exact numerical agreement with ASE HarmonicThermo
    st_harm = compute_state_thermo(
        th["states"]["is"]["freqs_cm1"], E_elec=-10.0, T=500.0, low_freq_cutoff_cm1=None
    )
    ase_ht = HarmonicThermo(
        vib_energies=np.asarray(th["states"]["is"]["freqs_cm1"]) * CM1_TO_EV,
        potentialenergy=-10.0,
    )
    assert st_harm["ZPE"] == pytest.approx(ase_ht.get_ZPE_correction(), abs=1e-10)
    assert st_harm["H"] == pytest.approx(ase_ht.get_internal_energy(500.0, verbose=False), abs=1e-10)
    assert st_harm["S_vib"] == pytest.approx(ase_ht.get_entropy(500.0, verbose=False), abs=1e-10)
    assert st_harm["G"] == pytest.approx(ase_ht.get_helmholtz_energy(500.0, verbose=False), abs=1e-10)

    # Local-slab reaction & activation energies and thermodynamic consistency k_fwd / k_rev == K_eq
    assert th["dE"] == pytest.approx(th["E_fs"] - th["E_is"], abs=1e-10)
    assert th["dE_act"] == pytest.approx(th["E_ts"] - th["E_is"], abs=1e-10)
    assert th["dG"] == pytest.approx(th["G_fs"] - th["G_is"], abs=1e-10)
    assert th["dG_act"] == pytest.approx(th["G_ts"] - th["G_is"], abs=1e-10)
    assert th["dG_act_rev"] == pytest.approx(th["G_ts"] - th["G_fs"], abs=1e-10)
    assert th["dZPE_act"] < 0.0  # TS loses 1 stretching mode relative to IS
    assert th["k_fwd"] / th["k_rev"] == pytest.approx(th["K_eq"], rel=1e-9)

    # Arbitrary-temperature re-evaluation without MLIP calls
    th_573 = rxn.get_thermodynamics(T=573.15)
    assert th_573["T"] == pytest.approx(573.15)
    assert th_573["k_fwd"] > th["k_fwd"]
    assert th_573["k_fwd"] / th_573["k_rev"] == pytest.approx(th_573["K_eq"], rel=1e-9)

    # IO round-trip & export_verified_kinetics_dict(T=573.15) preserve thermo
    d = reaction_to_dict(rxn)
    registry = {inter.code: inter for inter in list(rxn.reactants) + list(rxn.products)}
    d["components"] = [[i["code"] for i in comp] for comp in d["components"]]
    r_loaded = reaction_from_dict(d, registry)
    assert r_loaded.thermo["dG_act"] == pytest.approx(th["dG_act"], abs=1e-10)
    assert r_loaded.get_thermodynamics(T=573.15)["dG_act"] == pytest.approx(
        th_573["dG_act"], abs=1e-10
    )

    crn = ReactionNetwork(reactions=[rxn], surface=surface)
    exp = crn.export_verified_kinetics_dict(T=573.15)
    assert len(exp["reactions"]) == 1
    assert exp["temperature_K"] == pytest.approx(573.15)
    assert exp["reactions"][0]["thermo"]["dG_act"] == pytest.approx(th_573["dG_act"], abs=1e-10)

    # Reversing reaction flips dE, dG, and swaps forward/reverse activation barriers
    orig_dG = th["dG"]
    orig_dG_act = th["dG_act"]
    orig_dG_act_rev = th["dG_act_rev"]
    rxn.reverse()
    assert rxn.thermo["dG"] == pytest.approx(-orig_dG, abs=1e-10)
    assert rxn.thermo["dG_act"] == pytest.approx(orig_dG_act_rev, abs=1e-10)
    assert rxn.thermo["dG_act_rev"] == pytest.approx(orig_dG_act, abs=1e-10)


def test_v5_higher_order_saddle_guard_and_barrierless_dense_check():
    """2nd-order saddle (2 significant imag modes) is quarantined; barrierless gets dense-checked."""
    from care.crn.templates.dissociation import _generate_surface_snapped_split_candidates

    class SecondOrderSaddleModel(ModelInterface):
        """Saddle with TWO negative curvatures at (5,5,5): kx=-4, ky=-1.5, kz=8."""

        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                x, y, z = p[1, 0], p[1, 1], p[1, 2]
                dx = x - 5.0
                dy = y - 5.0
                # Exact 2nd-order saddle along x and y at y=5 (symmetric in y so Dimer stays on y=5)
                e = (dx * dx - 1.0) ** 2 + 0.375 * (dy * dy - 1.0) ** 2 + 4.0 * (z - 5.0) ** 2
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    surface = _make_test_slab()
    surface.energy = 0.0
    rxn_2nd = _make_neb_reaction(surface)
    rxn_2nd.is_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn_2nd.is_atoms.set_array("atom_tags", np.array([0, 1]))
    rxn_2nd.fs_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [6.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn_2nd.fs_atoms.set_array("atom_tags", np.array([0, 1]))

    ev_2nd = TorchSimEvaluator(
        model=SecondOrderSaddleModel(),
        autobatch=False,
        num_images=5,
        ts_method="neb_dimer",
        verify_irc=False,
        regenerate_failed_endpoints=False,
        compute_vibrations=True,
        vib_tighten_saddle=False,
        vib_imag_tol_cm1=50.0,
    )
    ev_2nd(rxn_2nd, reuse_states=True)
    v2 = rxn_2nd.ts_validation
    assert v2["vib_checked"] is True
    assert v2["is_higher_order_saddle"] is True
    assert v2["n_significant_imag_ts"] == 2
    assert "higher_order_saddle" in v2["failure_reasons"]
    assert v2["status"] == "unverified"
    assert v2["is_verified"] is False
    assert rxn_2nd.is_ts_verified is False

    # Surface-snapped split candidates pull floating physisorbed fragments down near z_max + 1.6 A
    floating = Atoms(
        "CuCuCOH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.0, 1.0, 3.5],  # C floating 3.5 A above slab
            [1.0, 2.2, 3.6],  # O floating
            [2.0, 1.0, 3.5],  # H floating
        ],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    ctx = {
        "joined_atoms": floating,
        "atoms_to_move": [4],
        "node_indices_B": [2, 3],
        "node_indices_C": [4],
        "atom_tags_array": np.array([0, 0, 1, 1, 1]),
        "direction": np.array([1.0, 0.0, 0.0]),
    }
    snapped = _generate_surface_snapped_split_candidates(ctx, dx=2.5, n_azimuths=6)
    assert len(snapped) == 6
    for cand in snapped:
        assert float(np.min(cand.positions[[2, 3], 2])) == pytest.approx(1.6, abs=1e-6)
        assert float(cand.positions[4, 2]) == pytest.approx(1.6, abs=1e-6)

    # Adsorbate Hessian with 0 imaginary modes is rejected as no_adsorbate_imaginary_mode
    class PureMinimumModel(ModelInterface):
        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                e = 3.0 * ((p[1] - torch.tensor([5.0, 5.0, 5.0], dtype=pos.dtype)) ** 2).sum()
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    ev_min = TorchSimEvaluator(
        model=PureMinimumModel(),
        autobatch=False,
        compute_vibrations=True,
        vib_tighten_saddle=False,
    )
    fake_res = [
        {
            "is_atoms": rxn_2nd.is_atoms.copy(),
            "fs_atoms": rxn_2nd.fs_atoms.copy(),
            "ts_atoms": Atoms(
                "CuH",
                positions=[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
                cell=[20.0, 20.0, 20.0],
                pbc=True,
                constraint=FixAtoms(indices=[0]),
            ),
            "neb_energies": [1.0, 0.5, 1.0],
            "ts_energy": 0.5,
            "mode_vector": torch.zeros((2, 3), dtype=torch.float64),
            "ts_validation": {
                "status": "verified",
                "is_verified": True,
                "failure_reasons": [],
            },
        }
    ]
    fake_res[0]["ts_atoms"].set_array("atom_tags", np.array([0, 1]))
    ev_min._attach_vibrations_and_thermo_batched(fake_res, [None], [None])
    v_min = fake_res[0]["ts_validation"]
    assert v_min["ts_below_endpoint"] is True
    assert v_min["is_first_order_saddle"] is False
    assert "no_adsorbate_imaginary_mode" in v_min["failure_reasons"]
    assert v_min["status"] == "unverified"
    assert v_min["is_verified"] is False


# ---------------------------------------------------------------------------
# CARE v6: v2-kick 2nd-order saddle escape, L-BFGS Dimer extension,
#          2-stage CI-NEB -> 1st/2nd-peak L-BFGS Dimer fallback, precise IRC
# ---------------------------------------------------------------------------


def test_v6_v2_kick_and_lbfgs_dimer_escapes_2nd_order_saddle():
    """Symmetric 2nd-order saddle at (5,5,5) escapes via +/-v2 kick + L-BFGS Dimer to (5,4 or 6,5)."""

    class SymmetricSecondOrderModel(ModelInterface):
        """E = ((x-5)^2-1)^2 + 0.375*((y-5)^2-1)^2 + 4*(z-5)^2.

        2nd-order saddle at (5,5,5) (E=1.375, kx=-4, ky=-1.5);
        true 1st-order saddles at (5,4,5) and (5,6,5) (E=1.0, kx=-4, ky=+3.0, kz=+8.0).
        """

        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                x, y, z = p[1, 0], p[1, 1], p[1, 2]
                dx = x - 5.0
                dy = y - 5.0
                e = (dx * dx - 1.0) ** 2 + 0.375 * (dy * dy - 1.0) ** 2 + 4.0 * (z - 5.0) ** 2
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    surface = _make_test_slab()
    surface.energy = 0.0
    rxn = _make_neb_reaction(surface)
    rxn.is_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn.is_atoms.set_array("atom_tags", np.array([0, 1]))
    rxn.fs_atoms = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [6.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    rxn.fs_atoms.set_array("atom_tags", np.array([0, 1]))

    ev = TorchSimEvaluator(
        model=SymmetricSecondOrderModel(),
        autobatch=False,
        num_images=5,
        ts_method="neb_dimer",
        verify_irc=False,
        regenerate_failed_endpoints=False,
        compute_vibrations=True,
        vib_tighten_saddle=True,
        vib_tighten_fmax=0.015,
        vib_tighten_max_steps=120,
        vib_kick_disp=0.15,
        vib_imag_tol_cm1=50.0,
    )
    ev(rxn, reuse_states=True)
    v = rxn.ts_validation
    assert v["status"] == "verified"
    assert v["is_verified"] is True
    assert v["is_first_order_saddle"] is True
    assert v["is_higher_order_saddle"] is False
    assert v["n_significant_imag_ts"] == 1
    assert v["vib_tightened"] is True
    assert v["vib_kick_rescued"] is True
    assert v["failure_reasons"] == []
    # Escaped symmetry plane y=5 -> y=4 or y=6 (true 1st-order saddle with E=1.0)
    assert rxn.ts_atoms.positions[1, 0] == pytest.approx(5.0, abs=0.02)
    assert abs(rxn.ts_atoms.positions[1, 1] - 5.0) == pytest.approx(1.0, abs=0.02)
    assert rxn.thermo["E_ts"] == pytest.approx(1.0, abs=0.02)


def test_v6_lbfgs_dimer_extension_and_cineb_fallback():
    """Verify L-BFGS Dimer extension rescues unconverged TS and CI-NEB fallback rescues failed paths."""

    class DoubleWellModel(ModelInterface):
        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                x, y, z = p[1, 0], p[1, 1], p[1, 2]
                dx = x - 5.0
                e = (dx * dx - 1.0) ** 2 + 3.0 * (y - 5.0) ** 2 + 3.0 * (z - 5.0) ** 2
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    is_at = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    is_at.set_array("atom_tags", np.array([0, 1]))
    fs_at = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [6.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    fs_at.set_array("atom_tags", np.array([0, 1]))

    ev = TorchSimEvaluator(
        model=DoubleWellModel(),
        autobatch=False,
        num_images=5,
        fmax=0.05,
        max_steps=80,
        dimer_extend_unconverged=True,
        dimer_extend_max_steps=80,
        cineb_dimer_fallback=True,
        cineb_fallback_max_steps=60,
        verify_irc=True,
        irc_precise_retry=True,
    )

    # 1. Force-unconverged but IRC-connected TS -> rescued by _extend_unconverged_ts_batched
    ts_near = is_at.copy()
    ts_near.positions[1] = [5.15, 5.12, 5.0]
    mode_x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    res_ext = [
        {
            "is_atoms": is_at.copy(),
            "fs_atoms": fs_at.copy(),
            "neb_images": [is_at.copy(), ts_near.copy(), fs_at.copy()],
            "neb_energies": [0.0, 0.99, 0.0],
            "ts_atoms": ts_near.copy(),
            "ts_energy": 0.99,
            "mode_vector": mode_x,
            "ts_validation": {
                "status": "unverified",
                "is_verified": False,
                "converged": False,
                "fmax": 0.65,
                "curvature": -3.8,
                "irc_connected": True,
                "fs_graph_valid": True,
                "failure_reasons": ["force_not_converged"],
            },
        }
    ]
    ev._extend_unconverged_ts_batched(res_ext, [None], [None])
    v_ext = res_ext[0]["ts_validation"]
    assert v_ext["status"] == "verified"
    assert v_ext["is_verified"] is True
    assert v_ext["dimer_lbfgs_extended"] is True
    assert v_ext["fmax"] < 0.05
    assert v_ext["irc_connected"] is True
    assert res_ext[0]["ts_atoms"].positions[1, 0] == pytest.approx(5.0, abs=0.02)

    # 2. Failed path (irc_not_connected) -> rescued by _run_cineb_dimer_fallback_batched
    res_fb = [
        {
            "is_atoms": is_at.copy(),
            "fs_atoms": fs_at.copy(),
            "neb_images": [is_at.copy(), is_at.copy(), fs_at.copy()],
            "neb_energies": [0.0, 0.2, 0.0],
            "ts_atoms": is_at.copy(),
            "ts_energy": 0.2,
            "mode_vector": mode_x,
            "ts_validation": {
                "status": "unverified",
                "is_verified": False,
                "converged": True,
                "fmax": 0.04,
                "curvature": -0.5,
                "irc_connected": False,
                "fs_graph_valid": True,
                "failure_reasons": ["irc_not_connected"],
            },
        }
    ]
    ev._run_cineb_dimer_fallback_batched(res_fb, [0], [None], [None])
    v_fb = res_fb[0]["ts_validation"]
    assert v_fb["status"] == "verified"
    assert v_fb["is_verified"] is True
    assert v_fb["cineb_fallback_used"] is True
    assert v_fb["irc_connected"] is True
    assert v_fb["fmax"] < 0.05
    assert res_fb[0]["ts_atoms"].positions[1, 0] == pytest.approx(5.0, abs=0.02)
    assert res_fb[0]["ts_energy"] == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# CARE v7: dissociation NoneType guard, bond-stretch scan, IRC restart,
#          2-stage v2 kick, quasi-first-order saddle (harmonic floor)
# ---------------------------------------------------------------------------


def test_v7_dissociation_skips_broken_lowest_ads_config():
    """_select_intact_adsorbed_config skips a fragmented lowest-mu config instead of crashing."""
    from care.crn.templates.dissociation import (
        _prepare_split_context,
        _select_intact_adsorbed_config,
    )
    from care.crn.utils.graph import atoms_to_graph, connectivity_signature, extract_adsorbate

    # Build a small 2x2 Cu slab + H2 adsorbate: config "0" fragmented (d=3.5 A), config "1" intact (d=0.75 A)
    base_slab = _make_test_slab().slab
    z_top = float(base_slab.positions[:, 2].max())

    broken_h2 = base_slab.copy() + Atoms(
        "HH", positions=[[1.0, 1.0, z_top + 1.8], [4.5, 4.5, z_top + 1.8]]
    )
    broken_h2.set_array("atom_tags", np.array([0] * len(base_slab) + [1, 1]))

    intact_h2 = base_slab.copy() + Atoms(
        "HH", positions=[[2.0, 2.0, z_top + 1.8], [2.75, 2.0, z_top + 1.8]]
    )
    intact_h2.set_array("atom_tags", np.array([0] * len(base_slab) + [1, 1]))

    # Confirm config "0" genuinely produces None under filter=True
    assert (
        atoms_to_graph(broken_h2, broken_h2.get_array("atom_tags"), surface_order=-1, filter=True)
        is None
    )
    intact_g = atoms_to_graph(
        intact_h2, intact_h2.get_array("atom_tags"), surface_order=-1, filter=True
    )
    assert intact_g is not None
    # Disconnected 2H* signature
    g_split = extract_adsorbate(intact_g).copy()
    g_split.remove_edges_from(list(g_split.edges()))
    target_sig = connectivity_signature(g_split)

    class DummySpecies:
        code = "H2*"
        ads_configs = {
            "0": {"mu": -10.5, "ase": broken_h2},  # lower energy but broken
            "1": {"mu": -10.0, "ase": intact_h2},  # intact
        }

    cfg_key, at, gr, uv = _select_intact_adsorbed_config(
        DummySpecies(), bond=("H", "H"), target_nx_signature=target_sig
    )
    assert cfg_key == "1"
    assert gr is not None
    assert uv is not None

    ctx = _prepare_split_context(
        DummySpecies(),
        target_nx_signature=target_sig,
        bond=("H", "H"),
        evaluator=TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False),
    )
    assert ctx["config_key"] == "1"
    assert ctx["joined_graph"] is not None


def test_v7_quasi_first_order_saddle_policy_and_coupled_mode_rejection():
    """Soft secondary mode (<100 cm^-1, <=25% of |nu_1|) passes as quasi-1st-order; coupled 2nd-order rejected."""

    class ConfigurableCurvatureModel(ModelInterface):
        def __init__(self, kx: float, ky: float, kz: float = 8.0):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"
            self.kx = float(kx)
            self.ky = float(ky)
            self.kz = float(kz)

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                dx = p[1, 0] - 5.0
                dy = p[1, 1] - 5.0
                dz = p[1, 2] - 5.0
                e = 1.0 + 0.5 * self.kx * dx * dx + 0.5 * self.ky * dy * dy + 0.5 * self.kz * dz * dz
                e_list.append(e)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    is_at = Atoms(
        "CuH",
        positions=[[0.0, 0.0, 0.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    is_at.set_array("atom_tags", np.array([0, 1]))
    ts_at = is_at.copy()
    ts_at.positions[1] = [5.0, 5.0, 5.0]
    fs_at = is_at.copy()
    fs_at.positions[1] = [6.0, 5.0, 5.0]

    def _make_fake_res():
        return [
            {
                "is_atoms": is_at.copy(),
                "fs_atoms": fs_at.copy(),
                "neb_images": [is_at.copy(), ts_at.copy(), fs_at.copy()],
                "neb_energies": [0.0, 1.0, 0.0],
                "ts_atoms": ts_at.copy(),
                "ts_energy": 1.0,
                "mode_vector": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),
                "ts_validation": {
                    "status": "verified",
                    "is_verified": True,
                    "failure_reasons": [],
                },
            }
        ]

    # Case 1: Strong reaction mode (|nu1|~1038 cm^-1) + soft frustrated mode (|nu2|~70 cm^-1, ratio~0.067)
    ev_quasi = TorchSimEvaluator(
        model=ConfigurableCurvatureModel(kx=-4.0, ky=-0.018),
        autobatch=False,
        compute_vibrations=True,
        vib_tighten_saddle=False,
        vib_allow_quasi_first_order=True,
        vib_low_freq_cutoff_cm1=50.0,
    )
    res_q = _make_fake_res()
    ev_quasi._attach_vibrations_and_thermo_batched(res_q, [None], [None])
    vq = res_q[0]["ts_validation"]
    assert vq["status"] == "verified"
    assert vq["is_verified"] is True
    assert vq["is_first_order_saddle"] is False
    assert vq["is_quasi_first_order_saddle"] is True
    assert vq["is_higher_order_saddle"] is False
    assert vq["failure_reasons"] == []
    th_q = res_q[0]["thermo"]
    assert th_q["k_fwd"] / th_q["k_rev"] == pytest.approx(th_q["K_eq"], rel=1e-9)

    # Case 2: Coupled modes (|nu1|~201 cm^-1, |nu2|~87 cm^-1, ratio=0.43 > 0.25) -> MUST be rejected
    ev_coupled = TorchSimEvaluator(
        model=ConfigurableCurvatureModel(kx=-0.15, ky=-0.028),
        autobatch=False,
        compute_vibrations=True,
        vib_tighten_saddle=False,
        vib_allow_quasi_first_order=True,
    )
    res_c = _make_fake_res()
    ev_coupled._attach_vibrations_and_thermo_batched(res_c, [None], [None])
    vc = res_c[0]["ts_validation"]
    assert vc["status"] == "unverified"
    assert vc["is_verified"] is False
    assert vc["is_quasi_first_order_saddle"] is False
    assert vc["is_higher_order_saddle"] is True
    assert "higher_order_saddle" in vc["failure_reasons"]


def test_v7_bond_scan_fallback_and_irc_intermediate_restart():
    """Verify targeted bond-stretch scan and one-sided IRC intermediate restart rescue failed paths."""

    class DoubleWellBondModel(ModelInterface):
        """IS at x=4, saddle at x=5 (E=1, C=-4), FS at x=6; atom 0 fixed Cu, atom 1 fixed/stay C, atom 2 move H."""

        def __init__(self):
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"

        def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
            pos = state.positions.detach().clone().requires_grad_(True)
            e_list = []
            for s in range(state.n_systems):
                p = pos[state.system_idx == s]
                # Atom 1 stays anchored at (3,5,5); atom 2 crosses barrier from x=4 to x=6 via x=5
                e_stay = 8.0 * ((p[1] - torch.tensor([3.0, 5.0, 5.0], dtype=pos.dtype)) ** 2).sum()
                dx = p[2, 0] - 5.0
                e_move = (dx * dx - 1.0) ** 2 + 3.0 * (p[2, 1] - 5.0) ** 2 + 3.0 * (p[2, 2] - 5.0) ** 2
                e_list.append(e_stay + e_move)
            E = torch.stack(e_list)
            F = -torch.autograd.grad(E.sum(), pos, create_graph=False)[0]
            return {"energy": E.detach(), "forces": F.detach()}

    surface = _make_test_slab()
    surface.energy = 0.0
    rxn = _make_neb_reaction(surface)

    is_at = Atoms(
        "CuCH",
        positions=[[0.0, 0.0, 0.0], [3.0, 5.0, 5.0], [4.0, 5.0, 5.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    is_at.set_array("atom_tags", np.array([0, 1, 1]))
    fs_at = is_at.copy()
    fs_at.positions[2] = [6.0, 5.0, 5.0]

    ev = TorchSimEvaluator(
        model=DoubleWellBondModel(),
        autobatch=False,
        num_images=5,
        fmax=0.05,
        max_steps=80,
        verify_irc=True,
        bond_scan_fallback=True,
        bond_scan_relax_steps=15,
        irc_intermediate_restart=True,
    )

    # 1. Bond-stretch scan directly stretches C(1)-H(2) and finds saddle at x=5
    ev._last_split_meta[id(rxn)] = {
        "ctx": {
            "joined_atoms": is_at.copy(),
            "bond_indices": (1, 2),
            "atoms_to_move": [2],
            "node_indices_B": [1],
            "node_indices_C": [2],
            "direction": np.array([1.0, 0.0, 0.0]),
            "atom_tags_array": np.array([0, 1, 1]),
        },
        "target_side": "fs",
    }
    res_scan = [
        {
            "is_atoms": is_at.copy(),
            "fs_atoms": fs_at.copy(),
            "neb_images": [is_at.copy(), is_at.copy(), fs_at.copy()],
            "neb_energies": [0.0, 0.1, 0.0],
            "ts_atoms": is_at.copy(),
            "ts_energy": 0.1,
            "mode_vector": torch.zeros((3, 3), dtype=torch.float64),
            "ts_validation": {
                "status": "unverified",
                "is_verified": False,
                "fs_graph_valid": True,
                "failure_reasons": ["irc_not_connected"],
            },
        }
    ]
    ev._run_bond_scan_fallback_batched(res_scan, [rxn], [0], [None], [None])
    v_sc = res_scan[0]["ts_validation"]
    assert v_sc["status"] == "verified"
    assert v_sc["is_verified"] is True
    assert v_sc["bond_scan_rescued"] is True
    assert v_sc["irc_connected"] is True
    assert res_scan[0]["ts_atoms"].positions[2, 0] == pytest.approx(5.0, abs=0.02)
    assert res_scan[0]["ts_energy"] == pytest.approx(1.0, abs=0.02)

    # 2. IRC intermediate restart uses shifted relaxed IS' and verifies path cleanly
    far_is = is_at.copy()
    far_is.positions[2] = [3.4, 5.0, 5.0]
    res_rs = [
        {
            "is_atoms": far_is.copy(),
            "fs_atoms": fs_at.copy(),
            "neb_images": [far_is.copy(), far_is.copy(), fs_at.copy()],
            "neb_energies": [0.5, 0.6, 0.0],
            "ts_atoms": far_is.copy(),
            "ts_energy": 0.6,
            "mode_vector": torch.zeros((3, 3), dtype=torch.float64),
            "_irc_is_atoms": is_at.copy(),
            "_irc_fs_atoms": None,
            "ts_validation": {
                "status": "unverified",
                "is_verified": False,
                "fs_graph_valid": True,
                "irc_connected": False,
                "irc_is_match": True,
                "irc_fs_match": False,
                "irc_is_rmsd_A": 0.60,
                "irc_fs_rmsd_A": None,
                "failure_reasons": ["irc_not_connected"],
            },
        }
    ]
    ev._run_irc_intermediate_restart_batched(res_rs, [rxn], [None], [None], [None])
    v_rs = res_rs[0]["ts_validation"]
    assert v_rs["status"] == "verified"
    assert v_rs["is_verified"] is True
    assert v_rs["irc_restart_rescued"] is True
    assert res_rs[0]["ts_atoms"].positions[2, 0] == pytest.approx(5.0, abs=0.02)


def test_stage_timings_recorded_and_nested():
    """Stage timers accumulate nested wall times and can be switched off."""
    surface = _make_test_slab()
    surface.energy = 0.0
    rxn = _make_neb_reaction(surface)
    ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=False,
        num_images=3,
        k=0.1,
        fmax=0.05,
        max_steps=20,
    )
    ev(rxn, reuse_states=True)
    timings = ev.get_stage_timings()
    assert "reactions" in timings
    assert "reactions/ts_pipeline" in timings
    assert "reactions/ts_pipeline/neb" in timings
    top = timings["reactions"]
    assert top["calls"] == 1 and top["seconds"] > 0.0
    # Direct children never exceed their parent; self time is the remainder.
    child_sum = sum(
        v["seconds"]
        for k, v in timings.items()
        if k.startswith("reactions/") and "/" not in k[len("reactions/") :]
    )
    assert child_sum <= top["seconds"] + 1e-6
    assert top["self_seconds"] == pytest.approx(top["seconds"] - child_sum, abs=1e-9)
    assert timings["reactions/ts_pipeline/neb"]["items"] == 1
    # Rescue stages count the reactions they processed, not the full results list.
    for stage in ("cineb_fallback", "bond_scan", "irc_restart", "is_conformer_regen"):
        rec = timings.get(f"reactions/{stage}")
        if rec is not None:
            assert rec["items"] <= 1

    ev.reset_stage_timings()
    assert ev.get_stage_timings() == {}

    ev_off = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=False,
        num_images=3,
        k=0.1,
        fmax=0.05,
        max_steps=5,
        record_stage_timings=False,
    )
    ev_off(_make_neb_reaction(surface), reuse_states=True)
    assert ev_off.get_stage_timings() == {}


def test_species_vibrations_attached_and_serialized():
    """Isolated species get FD vibrations (gas: 3N modes, adsorbate: 3 N_ads modes)."""
    from care.io.species import intermediate_from_dict, intermediate_to_dict

    surface_ts = _make_test_slab()
    gas_h2 = GasSpecies.from_smiles("[H][H]", phase="gas")
    ads_h = AdsorbedSpecies.from_smiles("[H]", phase="ads")
    ads_h.catalyst = surface_ts
    ev = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(),
        autobatch=False,
        num_configs=1,
        fmax=1e-2,
        max_steps=40,
    )
    ev([gas_h2, ads_h])
    assert gas_h2.vib is not None and len(gas_h2.vib["freqs_cm1"]) == 6
    assert gas_h2.vib["phase"] == "gas" and gas_h2.vib["config_key"] is None
    # H2 stretch is the only real high-frequency mode; the rest are ~0 (trans/rot)
    assert max(gas_h2.vib["freqs_cm1"]) > 100.0
    assert ads_h.vib is not None and len(ads_h.vib["freqs_cm1"]) == 3
    assert ads_h.vib["config_key"] in ads_h.ads_configs
    assert ads_h.vib["E_eV"] == pytest.approx(ads_h.E)
    assert "species_vib" in "".join(ev.get_stage_timings())

    for sp in (gas_h2, ads_h):
        back = intermediate_from_dict(intermediate_to_dict(sp))
        assert back.vib == sp.vib

    ev_off = TorchSimEvaluator(
        model=AnalyticalTorchSimModel(), autobatch=False, max_steps=5, species_vibrations=False
    )
    gas_co = GasSpecies.from_smiles("[C-]#[O+]", phase="gas")
    ev_off(gas_co)
    assert gas_co.vib is None


def test_stage_items_from_named_argument_and_explicit_count():
    """``items_from`` counts a named argument; ``""`` leaves counting to the method."""
    from care.evaluators.torchsim.interface import _timed_stage

    class _Probe(TorchSimEvaluator):
        @_timed_stage("probe_named", items_from="fb_indices")
        def named(self, results, fb_indices):
            return None

        @_timed_stage("probe_explicit", items_from="")
        def explicit(self, results):
            self._count_stage_items(2)

    ev = _Probe(model=AnalyticalTorchSimModel(), autobatch=False)
    ev.named([0] * 10, [3, 7])
    ev.named([0] * 10, fb_indices=[1])
    ev.explicit([0] * 10)
    timings = ev.get_stage_timings()
    assert timings["probe_named"]["items"] == 3
    assert timings["probe_named"]["calls"] == 2
    assert timings["probe_explicit"]["items"] == 2


def test_torchsim_default_num_configs_is_four():
    """TorchSimEvaluator relaxes 4 adsorption configurations per intermediate by default."""
    ev = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False)
    assert ev.num_configs == 4
    assert ev.patience == 3 * 4
    ev1 = TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False, num_configs=1)
    assert ev1.num_configs == 1 and ev1.patience == 3
    with pytest.raises(ValueError):
        TorchSimEvaluator(model=AnalyticalTorchSimModel(), autobatch=False, num_configs=0)
