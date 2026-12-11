"""TorchSim batched evaluator interface for CARE.

Accelerates single-point calculations (``torch_sim.static``), structural
relaxations (``torch_sim.optimize``), and NEB transition-state searches
(``torch_sim.workflows.neb.run_neb``) using TorchSim's native batching and
standard AutoBatchers (``BinningAutoBatcher`` / ``InFlightAutoBatcher``).
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import contextlib
from copy import deepcopy
import functools
import inspect
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional, Union
import warnings

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.data import chemical_symbols
from ase.mep import NEB
import numpy as np

from care import ElementaryReaction, Intermediate, Surface
from care.adsorption import place_adsorbate
from care.crn.intermediate import AdsorbedSpecies, GasSpecies, SurfaceSite
from care.crn.templates.dissociation import (
    BondBreaking,
    BondFormation,
    _build_fragment_nx,
    _generate_azimuthal_split_candidates,
    _generate_surface_snapped_split_candidates,
    _prepare_split_context,
    _split_graph_matches_target,
)
from care.crn.utils.graph import (
    atoms_to_graph,
    connectivity_signature,
    extract_adsorbate,
    is_adsorbate_fragmented,
)
from care.evaluators import UniversalEvaluator
from care.evaluators.torchsim.fire2_neb import (
    _eval_plain_chunked,
    run_batched_improved_dimer,
    run_fire2_neb,
)
from care.evaluators.torchsim.idpp import (
    compute_auto_num_images,
    interpolate_idpp_batched,
    match_identical_adsorbate_atoms,
    unwrap_fs_to_is,
)
from care.evaluators.torchsim.vibrations import (
    build_fd_displacements,
    compute_reaction_thermo,
    get_adsorbate_vib_indices,
    hessian_from_fd_forces,
)

try:
    import torch
    import torch_sim as ts
    from torch_sim.autobatching import (
        DEFAULT_OOM_ERROR_MESSAGES,
        BinningAutoBatcher,
        InFlightAutoBatcher,
        calculate_memory_scalers,
    )
    from torch_sim.constraints import FixAtoms as TSFixAtoms
    from torch_sim.models.interface import ModelInterface
    from torch_sim.optimizers import Optimizer
    from torch_sim.runners import generate_force_convergence_fn
    from torch_sim.workflows.neb import _NEBModel, interpolate_path, neb_forces, run_neb

    TORCHSIM_AVAILABLE = True
except ImportError:
    TORCHSIM_AVAILABLE = False
    DEFAULT_OOM_ERROR_MESSAGES = ("out of memory", "Failed to allocate")


if TORCHSIM_AVAILABLE:

    class _CachedEndpointNEBModel(ModelInterface):
        """NEB wrapper that evaluates only movable images when endpoint energies are cached.

        Endpoint energies are read from ``state.energy`` (on ``FireState`` during
        optimization steps) or from ``state._system_extras["neb_endpoint_energy"]``
        (pre-seeded on ``SimState`` for step 0 and OOM probing). Because endpoints
        stay fixed with zero NEB force, skipping endpoint evaluations avoids 40%
        (``num_images=3``) to 28.6% (``num_images=5``) redundant model work and VRAM
        while remaining compatible with ``InFlightAutoBatcher`` hot-swapping.
        """

        ENDPOINT_EXTRA_KEY = "neb_endpoint_energy"

        def __init__(
            self, model: ModelInterface, *, spring_constant: float, climb: bool
        ) -> None:
            super().__init__()
            if not model.compute_forces:
                raise ValueError("NEB needs a model that computes forces.")
            self.model = model
            self._device, self._dtype = model.device, model.dtype
            self._compute_forces = True
            self._compute_stress = model.compute_stress
            self._memory_scales_with = model.memory_scales_with
            self.spring_constant = spring_constant
            self.climb = climb
            self.full_calls = 0
            self.cached_calls = 0

        def forward(self, state: "ts.SimState", **kwargs: Any) -> dict[str, torch.Tensor]:
            n_systems = state.n_systems
            is_endpoint = torch.ones(n_systems, dtype=torch.bool, device=state.device)
            if n_systems > 2:
                g = state.group_idx
                is_endpoint[1:-1] = (g[1:-1] != g[:-2]) | (g[1:-1] != g[2:])

            cached_energy = getattr(state, "energy", None)
            if cached_energy is None:
                cached_energy = state._system_extras.get(self.ENDPOINT_EXTRA_KEY)

            if cached_energy is not None and (~is_endpoint).any() and is_endpoint.any():
                self.cached_calls += 1
                movable_sys_mask = ~is_endpoint
                movable_atom_mask = movable_sys_mask[state.system_idx]
                old_to_new = torch.cumsum(movable_sys_mask.to(torch.long), dim=0) - 1
                movable_state = ts.SimState(
                    positions=state.positions[movable_atom_mask],
                    masses=state.masses[movable_atom_mask],
                    cell=state.cell[movable_sys_mask],
                    pbc=state.pbc[movable_sys_mask],
                    atomic_numbers=state.atomic_numbers[movable_atom_mask],
                    system_idx=old_to_new[state.system_idx[movable_atom_mask]],
                )
                mov_out = self.model(movable_state, **kwargs)
                full_energy = cached_energy.to(
                    device=state.device, dtype=mov_out["energy"].dtype
                ).clone()
                full_energy[movable_sys_mask] = mov_out["energy"]
                full_forces = torch.zeros_like(state.positions)
                full_forces[movable_atom_mask] = mov_out["forces"]
                forces = neb_forces(
                    state,
                    full_energy,
                    full_forces,
                    spring_constant=self.spring_constant,
                    climb=self.climb,
                )
                out: dict[str, torch.Tensor] = {"energy": full_energy, "forces": forces}
                mov_stress = mov_out.get("stress")
                if mov_stress is not None:
                    existing_stress = getattr(state, "stress", None)
                    if existing_stress is not None:
                        full_stress = existing_stress.clone()
                    else:
                        full_stress = torch.zeros(
                            (n_systems, *mov_stress.shape[1:]),
                            device=state.device,
                            dtype=mov_stress.dtype,
                        )
                    full_stress[movable_sys_mask] = mov_stress
                    out["stress"] = full_stress
                return out

            self.full_calls += 1
            output = self.model(state, **kwargs)
            forces = neb_forces(
                state,
                output["energy"],
                output["forces"],
                spring_constant=self.spring_constant,
                climb=self.climb,
            )
            return {**output, "forces": forces}


def _parse_ts_optimizer(optimizer: Union[str, "Optimizer"]) -> "Optimizer":
    if isinstance(optimizer, Optimizer):
        return optimizer
    if not isinstance(optimizer, str):
        raise TypeError(
            f"optimizer must be a str or torch_sim.Optimizer, got {type(optimizer).__name__}."
        )
    key = optimizer.strip().lower().replace("-", "_")
    mapping = {
        "fire": Optimizer.fire,
        "lbfgs": Optimizer.lbfgs,
        "bfgs": Optimizer.bfgs,
        "gradient_descent": Optimizer.gradient_descent,
        "gd": Optimizer.gradient_descent,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported TorchSim optimizer '{optimizer}'. "
            f"Choose from {sorted(mapping.keys())}."
        )
    return mapping[key]


def _parse_neb_optimizer(optimizer: Union[str, "Optimizer"]) -> Union[str, "Optimizer"]:
    if isinstance(optimizer, str):
        key = optimizer.strip().lower().replace("-", "_")
        if key in {"fire2", "fire_2"}:
            return "fire2"
    return _parse_ts_optimizer(optimizer)


def _extract_fixed_indices(atoms: Atoms) -> list[int]:
    """Return sorted unique FixAtoms indices from an ASE Atoms object."""
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixAtoms):
            fixed.update(int(i) for i in constraint.index)
        else:
            warnings.warn(
                f"Constraint {type(constraint).__name__} is not supported by "
                "TorchSimEvaluator and will be ignored.",
                stacklevel=3,
            )
    return sorted(fixed)


def _align_fixed_atoms_mic(
    is_atoms: Atoms, fs_atoms: Atoms, tol: float = 1e-2
) -> Atoms:
    """Align wrapped fixed-atom coordinates of fs_atoms to is_atoms under MIC.

    ``split_atoms.wrap()`` can shift fixed atoms by one lattice vector; in float32
    this can introduce tiny rounding discrepancies against ``interpolate_path``'s
    strict fixed-atom check. Snapping fixed atoms that agree under MIC prevents
    spurious failures.
    """
    aligned = fs_atoms.copy()
    fixed_is = _extract_fixed_indices(is_atoms)
    fixed_fs = _extract_fixed_indices(aligned)
    if not fixed_is or fixed_is != fixed_fs:
        return aligned

    pos_is = is_atoms.get_positions()
    pos_fs = aligned.get_positions()
    cell = is_atoms.cell.array
    pbc = np.asarray(is_atoms.pbc, dtype=bool)
    dr = pos_fs[fixed_is] - pos_is[fixed_is]

    if pbc.any() and abs(np.linalg.det(cell)) > 1e-12:
        inv_cell = np.linalg.inv(cell)
        frac = dr @ inv_cell
        frac[:, pbc] -= np.round(frac[:, pbc])
        dr_mic = frac @ cell
    else:
        dr_mic = dr

    if np.all(np.linalg.norm(dr_mic, axis=1) < tol):
        pos_fs[fixed_is] = pos_is[fixed_is]
        aligned.set_positions(pos_fs)
    return aligned


def _tensor_stress_to_voigt(stress_3x3: np.ndarray) -> np.ndarray:
    """Convert a (3, 3) stress tensor to ASE 6-component Voigt order."""
    return np.array(
        [
            stress_3x3[0, 0],
            stress_3x3[1, 1],
            stress_3x3[2, 2],
            0.5 * (stress_3x3[1, 2] + stress_3x3[2, 1]),
            0.5 * (stress_3x3[0, 2] + stress_3x3[2, 0]),
            0.5 * (stress_3x3[0, 1] + stress_3x3[1, 0]),
        ],
        dtype=float,
    )


def _timed_stage(name: str, items_from: Optional[str] = None):
    """Decorate an evaluator method so its wall time is accumulated under ``name``.

    The stage name is nested under the currently open stages (e.g. a relaxation
    called from the bond-scan fallback is recorded as ``.../bond_scan/relax``).

    ``items`` counts what the stage actually processed:

    - ``items_from=None``: the length of the first positional argument, if it is a list;
    - ``items_from="<arg name>"``: the length of that argument (e.g. ``fb_indices``
      for rescue stages, whose first argument is the list of all results);
    - ``items_from=""``: nothing here; the method reports the reactions it selects
      itself through ``self._count_stage_items(n)``.
    """

    def deco(fn):
        sig = inspect.signature(fn) if items_from else None

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if items_from is None:
                n_items = len(args[0]) if args and isinstance(args[0], list) else 0
            elif items_from:
                value = sig.bind(self, *args, **kwargs).arguments.get(items_from)
                n_items = len(value) if value is not None else 0
            else:
                n_items = 0
            with self._stage(name, n_items=n_items):
                return fn(self, *args, **kwargs)

        return wrapper

    return deco


class TorchSimEvaluator(UniversalEvaluator):
    """Batched CARE evaluator powered by TorchSim.

    Supports batched single-point evaluation (``torch_sim.static``), batched
    structural relaxation (``torch_sim.optimize``), and batched NEB transition
    state searches (``torch_sim.workflows.neb.run_neb``) using TorchSim's
    standard AutoBatchers with ``max_memory_padding`` (default ``0.7``).

    Examples:
        >>> from sevenn.torchsim import SevenNetModel
        >>> from care.evaluators import TorchSimEvaluator
        >>> model = SevenNetModel(model="7net-omni", modal="matpes_pbe", enable_flash=True)
        >>> evaluator = TorchSimEvaluator(model=model, autobatch=True)
    """

    def __init__(
        self,
        model: "ModelInterface",
        optimizer: Union[str, "Optimizer"] = "lbfgs",
        autobatch: bool = True,
        max_memory_padding: float = 0.7,
        neb_optimizer: Optional[Union[str, "Optimizer"]] = "fire2",
        ts_method: str = "neb_dimer",
        interpolation_method: str = "idpp",
        num_images: Union[int, str] = "auto",
        target_image_spacing: float = 0.8,
        min_images: int = 7,
        max_images: int = 15,
        k: float = 0.5,
        var_spring_range: Optional[tuple[float, float]] = (0.5, 5.0),
        regular_neb_max_steps: int = 60,
        dimer_max_steps: int = 150,
        dimer_extend_unconverged: bool = True,
        dimer_extend_max_steps: int = 150,
        cineb_dimer_fallback: bool = True,
        cineb_fallback_max_steps: int = 120,
        bond_scan_fallback: bool = True,
        bond_scan_stretches: Sequence[float] = (0.35, 0.65, 0.95, 1.30, 1.70, 2.15),
        bond_scan_relax_steps: int = 30,
        neb_max_steps: Optional[int] = None,
        neb_maxstep: float = 0.1,
        dimer_maxstep: float = 0.05,
        dimer_dr: float = 0.01,
        dimer_max_rot: int = 3,
        dimer_rot_f_tol: float = 0.3,
        curvature_tol: float = 0.05,
        barrier_tol: float = 0.02,
        hungarian_matching: bool = True,
        hungarian_wide_fallback: bool = True,
        barrierless_guard: bool = True,
        verify_barrierless_dense: bool = True,
        barrierless_dense_images: int = 15,
        barrierless_dense_tol: float = 0.05,
        verify_irc: bool = True,
        irc_disp: float = 0.15,
        irc_max_steps: int = 80,
        irc_fmax: Optional[float] = None,
        irc_fire2_fallback: bool = True,
        irc_fallback_max_steps: int = 120,
        irc_precise_retry: bool = True,
        irc_precise_disp: float = 0.06,
        irc_precise_max_steps: int = 160,
        irc_intermediate_restart: bool = True,
        irc_site_shift_tol: float = 0.75,
        regenerate_failed_endpoints: bool = True,
        regen_azimuths: int = 6,
        regen_is_conformers: bool = True,
        regen_max_is_configs: int = 2,
        compute_vibrations: bool = True,
        species_vibrations: bool = True,
        vib_states: str = "all",
        vib_delta: float = 0.005,
        vib_temperature: float = 298.15,
        vib_low_freq_cutoff_cm1: Optional[float] = 50.0,
        vib_imag_tol_cm1: float = 50.0,
        vib_tighten_saddle: bool = True,
        vib_tighten_fmax: float = 0.015,
        vib_tighten_max_steps: int = 120,
        vib_kick_disp: float = 0.15,
        vib_kick_stage2_disp: float = 0.30,
        vib_allow_quasi_first_order: bool = True,
        vib_quasi_min_imag1_cm1: float = 200.0,
        vib_quasi_max_imag2_cm1: float = 100.0,
        vib_quasi_max_ratio: float = 0.25,
        vib_include_unverified: bool = False,
        memory_scales_with: Optional[str] = None,
        cutoff: Optional[float] = None,
        max_memory_scaler: Optional[float] = None,
        memory_scaling_factor: float = 1.6,
        max_atoms_to_try: int = 500_000,
        small_batch_atom_threshold: int = 256,
        oom_error_message: Optional[Union[str, Sequence[str]]] = None,
        steps_between_swaps: int = 5,
        neb_steps_between_swaps: int = 1,
        single_point: bool = False,
        cache_neb_endpoints: bool = True,
        cache_autobatcher: bool = True,
        disk_cache_autobatcher: bool = True,
        autobatcher_cache_path: Optional[Union[str, os.PathLike[str]]] = None,
        idpp_fmax: float = 0.1,
        idpp_steps: int = 100,
        num_workers: Optional[int] = None,
        adsorbate_domain: Optional[Sequence[str]] = None,
        surface_domain: Optional[Sequence[str]] = None,
        pbar: bool = False,
        record_stage_timings: bool = True,
        num_configs: int = 4,
        init_kwargs: Optional[dict[str, Any]] = None,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        neb_init_kwargs: Optional[dict[str, Any]] = None,
        neb_optimizer_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ):
        if not TORCHSIM_AVAILABLE:
            raise ImportError(
                "TorchSimEvaluator requires 'torch-sim-atomistic>=0.7.0' to be installed. "
                "Install it using pip install 'torch-sim-atomistic>=0.7.0'."
            )
        if not isinstance(model, ModelInterface):
            raise TypeError(
                f"model must be a torch_sim ModelInterface instance, got {type(model).__name__}."
            )
        if not (0.0 < max_memory_padding <= 1.0):
            raise ValueError(
                f"max_memory_padding must be in (0, 1], got {max_memory_padding}."
            )
        if small_batch_atom_threshold < 0:
            raise ValueError(
                f"small_batch_atom_threshold must be >= 0, got {small_batch_atom_threshold}."
            )
        if idpp_fmax <= 0:
            raise ValueError(f"idpp_fmax must be positive, got {idpp_fmax}.")
        if idpp_steps < 0:
            raise ValueError(f"idpp_steps must be >= 0, got {idpp_steps}.")
        ts_method_norm = str(ts_method).strip().lower().replace("-", "_")
        if ts_method_norm not in {"neb_dimer", "ci_neb", "hybrid"}:
            raise ValueError(
                f"Unsupported ts_method '{ts_method}'. Choose from 'neb_dimer', 'ci_neb', 'hybrid'."
            )
        if isinstance(num_images, str):
            if num_images.strip().lower() != "auto":
                raise ValueError(
                    f"num_images string must be 'auto', got '{num_images}'."
                )
            num_images_val: Union[int, str] = "auto"
        else:
            num_images_val = int(num_images)
            if num_images_val < 1:
                raise ValueError(f"num_images must be >= 1 or 'auto', got {num_images}.")
        if target_image_spacing <= 0:
            raise ValueError(
                f"target_image_spacing must be positive, got {target_image_spacing}."
            )
        if min_images < 1 or max_images < min_images:
            raise ValueError(
                f"Invalid image bounds: min_images={min_images}, max_images={max_images}."
            )
        if var_spring_range is not None:
            if len(var_spring_range) != 2 or var_spring_range[0] <= 0 or var_spring_range[1] < var_spring_range[0]:
                raise ValueError(
                    f"var_spring_range must be (k_min, k_max) with 0 < k_min <= k_max, got {var_spring_range}."
                )
            var_spring_val: Optional[tuple[float, float]] = (
                float(var_spring_range[0]),
                float(var_spring_range[1]),
            )
        else:
            var_spring_val = None
        vib_states_norm = str(vib_states).strip().lower()
        if vib_states_norm not in {"all", "ts", "none"}:
            raise ValueError(
                f"Unsupported vib_states '{vib_states}'. Choose from 'all', 'ts', 'none'."
            )
        if not (math.isfinite(vib_delta) and vib_delta > 0.0):
            raise ValueError(f"vib_delta must be finite and positive, got {vib_delta}.")
        if not (math.isfinite(vib_temperature) and vib_temperature >= 0.0):
            raise ValueError(
                f"vib_temperature must be finite and >= 0 K, got {vib_temperature}."
            )

        opt_str = optimizer.name if isinstance(optimizer, Optimizer) else str(optimizer)
        # Adsorption configurations relaxed per intermediate. The base default (1) places the
        # adsorbate only on the first active site (on-top on fcc(111)), so species energies are
        # not the most stable ones and reaction energies referenced to them (exported
        # mechanisms) come out wrong; 4 covers top / bridge / fcc / hcp on close-packed facets.
        if int(num_configs) < 1:
            raise ValueError(f"num_configs must be >= 1, got {num_configs}.")
        super().__init__(
            optimizer=opt_str,
            interpolation_method=interpolation_method,
            num_images=num_images_val,
            k=k,
            num_configs=int(num_configs),
            **kwargs,
        )

        self.model = model
        self._torch_device = (
            torch.device(model.device)
            if not isinstance(model.device, torch.device)
            else model.device
        )
        self.device = "cuda" if self._torch_device.type == "cuda" else str(self._torch_device)
        self.dtype = model.dtype

        self.ts_optimizer = _parse_ts_optimizer(optimizer)
        self.neb_optimizer = (
            _parse_neb_optimizer(neb_optimizer) if neb_optimizer is not None else None
        )
        self.ts_method = ts_method_norm
        self.target_image_spacing = float(target_image_spacing)
        self.min_images = int(min_images)
        self.max_images = int(max_images)
        self.var_spring_range = var_spring_val
        self.regular_neb_max_steps = int(regular_neb_max_steps)
        self.dimer_max_steps = int(dimer_max_steps)
        self.dimer_extend_unconverged = bool(dimer_extend_unconverged)
        self.dimer_extend_max_steps = max(1, int(dimer_extend_max_steps))
        self.cineb_dimer_fallback = bool(cineb_dimer_fallback)
        self.cineb_fallback_max_steps = max(1, int(cineb_fallback_max_steps))
        self.bond_scan_fallback = bool(bond_scan_fallback)
        self.bond_scan_stretches = tuple(float(x) for x in bond_scan_stretches)
        self.bond_scan_relax_steps = max(5, int(bond_scan_relax_steps))
        self.neb_max_steps = int(neb_max_steps) if neb_max_steps is not None else None
        self.neb_maxstep = float(neb_maxstep)
        self.dimer_maxstep = float(dimer_maxstep)
        self.dimer_dr = float(dimer_dr)
        self.dimer_max_rot = int(dimer_max_rot)
        self.dimer_rot_f_tol = float(dimer_rot_f_tol)
        self.curvature_tol = float(curvature_tol)
        self.barrier_tol = float(barrier_tol)
        self.hungarian_matching = bool(hungarian_matching)
        self.hungarian_wide_fallback = bool(hungarian_wide_fallback)
        self.barrierless_guard = bool(barrierless_guard)
        self.verify_barrierless_dense = bool(verify_barrierless_dense)
        self.barrierless_dense_images = max(5, int(barrierless_dense_images))
        self.barrierless_dense_tol = float(barrierless_dense_tol)
        self.verify_irc = bool(verify_irc)
        self.irc_disp = float(irc_disp)
        self.irc_max_steps = int(irc_max_steps)
        self.irc_fmax = float(irc_fmax) if irc_fmax is not None else None
        self.irc_fire2_fallback = bool(irc_fire2_fallback)
        self.irc_fallback_max_steps = max(1, int(irc_fallback_max_steps))
        self.irc_precise_retry = bool(irc_precise_retry)
        self.irc_precise_disp = float(irc_precise_disp)
        self.irc_precise_max_steps = max(1, int(irc_precise_max_steps))
        self.irc_intermediate_restart = bool(irc_intermediate_restart)
        self.irc_site_shift_tol = float(irc_site_shift_tol)
        self.regenerate_failed_endpoints = bool(regenerate_failed_endpoints)
        self.regen_azimuths = max(1, int(regen_azimuths))
        self.regen_is_conformers = bool(regen_is_conformers)
        self.regen_max_is_configs = max(0, int(regen_max_is_configs))
        self.compute_vibrations = bool(compute_vibrations)
        self.species_vibrations = bool(species_vibrations)
        self.vib_states = vib_states_norm
        self.vib_delta = float(vib_delta)
        self.vib_temperature = float(vib_temperature)
        self.vib_low_freq_cutoff_cm1 = (
            float(vib_low_freq_cutoff_cm1)
            if (vib_low_freq_cutoff_cm1 is not None and float(vib_low_freq_cutoff_cm1) > 0.0)
            else None
        )
        self.vib_imag_tol_cm1 = float(vib_imag_tol_cm1)
        self.vib_tighten_saddle = bool(vib_tighten_saddle)
        self.vib_tighten_fmax = float(vib_tighten_fmax)
        self.vib_tighten_max_steps = max(1, int(vib_tighten_max_steps))
        self.vib_kick_disp = float(vib_kick_disp)
        self.vib_kick_stage2_disp = float(vib_kick_stage2_disp)
        self.vib_allow_quasi_first_order = bool(vib_allow_quasi_first_order)
        self.vib_quasi_min_imag1_cm1 = float(vib_quasi_min_imag1_cm1)
        self.vib_quasi_max_imag2_cm1 = float(vib_quasi_max_imag2_cm1)
        self.vib_quasi_max_ratio = float(vib_quasi_max_ratio)
        self.vib_include_unverified = bool(vib_include_unverified)
        self.autobatch = bool(autobatch)
        self.max_memory_padding = float(max_memory_padding)
        self.memory_scales_with = (
            memory_scales_with
            if memory_scales_with is not None
            else getattr(model, "memory_scales_with", "n_atoms_x_density")
        )
        raw_cutoff = cutoff if cutoff is not None else getattr(model, "cutoff", 6.0)
        self.cutoff = float(raw_cutoff)
        self.max_memory_scaler = max_memory_scaler
        self.memory_scaling_factor = float(memory_scaling_factor)
        self.max_atoms_to_try = int(max_atoms_to_try)
        self.small_batch_atom_threshold = int(small_batch_atom_threshold)
        self.oom_error_message = (
            DEFAULT_OOM_ERROR_MESSAGES if oom_error_message is None else oom_error_message
        )
        self.steps_between_swaps = int(steps_between_swaps)
        self.neb_steps_between_swaps = int(neb_steps_between_swaps)
        self.single_point = bool(single_point)
        self.cache_neb_endpoints = bool(cache_neb_endpoints)
        self.cache_autobatcher = bool(cache_autobatcher)
        self.disk_cache_autobatcher = bool(disk_cache_autobatcher)
        self.autobatcher_cache_path = (
            Path(autobatcher_cache_path) if autobatcher_cache_path is not None else None
        )
        self.idpp_fmax = float(idpp_fmax)
        self.idpp_steps = int(idpp_steps)
        self.num_workers = (
            max(1, int(num_workers))
            if num_workers is not None
            else min(4, os.cpu_count() or 1)
        )
        self.pbar = pbar
        self.init_kwargs = dict(init_kwargs) if init_kwargs is not None else {}
        self.optimizer_kwargs = dict(optimizer_kwargs) if optimizer_kwargs is not None else {}
        self.neb_init_kwargs = (
            dict(neb_init_kwargs) if neb_init_kwargs is not None else None
        )
        self.neb_optimizer_kwargs = (
            dict(neb_optimizer_kwargs) if neb_optimizer_kwargs is not None else None
        )

        self._adsorbate_domain = (
            list(adsorbate_domain) if adsorbate_domain is not None else list(chemical_symbols[1:])
        )
        self._surface_domain = (
            list(surface_domain) if surface_domain is not None else list(chemical_symbols[1:])
        )
        self.is_mlp = True
        self.supports_batching = True
        self.last_max_memory_scaler: Optional[float] = None
        # Maps (op_kind, memory_scales_with, regime_key, padding, scale_factor)
        #   -> (cached_scaler, is_true_oom_bound)
        self._autobatcher_scaler_cache: dict[tuple, tuple[float, bool]] = {}
        self._disk_cache_fingerprint: Optional[str] = None
        self._last_split_meta: dict[int, dict[str, Any]] = {}
        # Per-stage wall-clock accounting (seconds). Keys are "/"-joined nested
        # stage names; values hold accumulated seconds, call counts and item counts.
        # The device is synchronized at stage boundaries so asynchronous GPU work
        # is charged to the stage that launched it.
        self.record_stage_timings = bool(record_stage_timings)
        self.stage_timings: dict[str, dict[str, float]] = {}
        self._stage_stack: list[str] = []
        self._stage_items: list[int] = []
        if self._disk_cache_enabled():
            self._load_disk_scaler_cache()

    def _sync_device(self) -> None:
        if self._torch_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self._torch_device)

    @contextlib.contextmanager
    def _stage(self, name: str, n_items: int = 0):
        """Accumulate the wall time of the enclosed block under a nested stage name."""
        if not self.record_stage_timings:
            yield
            return
        self._stage_stack.append(name)
        self._stage_items.append(int(n_items))
        key = "/".join(self._stage_stack)
        self._sync_device()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync_device()
            rec = self.stage_timings.setdefault(
                key, {"seconds": 0.0, "calls": 0, "items": 0}
            )
            rec["seconds"] += time.perf_counter() - t0
            rec["calls"] += 1
            rec["items"] += self._stage_items.pop()
            self._stage_stack.pop()

    def _count_stage_items(self, n: int) -> None:
        """Add ``n`` processed items to the innermost open stage."""
        if self.record_stage_timings and self._stage_items:
            self._stage_items[-1] += int(n)

    def get_stage_timings(self) -> dict[str, dict[str, float]]:
        """Return a copy of the accumulated stage timings, with exclusive (self) seconds.

        ``self_seconds`` is the stage's time minus the time of its direct child
        stages, i.e. work done in the stage itself (Python/CPU overhead, graph
        checks, placement, model calls not wrapped in a child stage).
        """
        out = {k: dict(v) for k, v in self.stage_timings.items()}
        for key, rec in out.items():
            child_sum = sum(
                v["seconds"]
                for k, v in self.stage_timings.items()
                if k.startswith(key + "/") and "/" not in k[len(key) + 1 :]
            )
            rec["self_seconds"] = rec["seconds"] - child_sum
        return dict(sorted(out.items()))

    def reset_stage_timings(self) -> None:
        """Clear the accumulated stage timings."""
        self.stage_timings.clear()

    def clear_autobatcher_cache(self, *, clear_disk: bool = False) -> None:
        """Clear cached AutoBatcher OOM-probe memory limits (and optionally disk entry)."""
        self._autobatcher_scaler_cache.clear()
        if clear_disk and self._disk_cache_enabled():
            self._delete_disk_scaler_cache_entry()

    def __repr__(self) -> str:
        if self.neb_optimizer is not None:
            neb_opt_name = (
                self.neb_optimizer
                if isinstance(self.neb_optimizer, str)
                else self.neb_optimizer.name
            )
        else:
            neb_opt_name = self._resolve_ts_optimizer().name
        return (
            f"TorchSimEvaluator({self.model.__class__.__name__}, "
            f"ts_method={self.ts_method}, "
            f"optimizer={self._resolve_ts_optimizer().name}, "
            f"neb_optimizer={neb_opt_name}, "
            f"num_images={self.num_images}, "
            f"interpolation_method={self.interpolation_method}, "
            f"autobatch={self.autobatch}, "
            f"max_memory_padding={self.max_memory_padding}, "
            f"device={self.device})"
        )

    @property
    def adsorbate_domain(self) -> list[str]:
        return self._adsorbate_domain

    @property
    def surface_domain(self) -> list[str]:
        return self._surface_domain

    def _resolve_ts_optimizer(self) -> "Optimizer":
        if isinstance(self.optimizer, Optimizer):
            return self.optimizer
        try:
            return _parse_ts_optimizer(self.optimizer)
        except ValueError:
            return self.ts_optimizer

    def _resolve_neb_optimizer(self) -> Union[str, "Optimizer"]:
        if self.neb_optimizer is not None:
            opt = (
                _parse_neb_optimizer(self.neb_optimizer)
                if isinstance(self.neb_optimizer, str)
                else self.neb_optimizer
            )
        else:
            opt = self._resolve_ts_optimizer()
        if opt == "fire2":
            return "fire2"
        if opt not in {Optimizer.fire, Optimizer.gradient_descent}:
            opt_name = opt.name if isinstance(opt, Optimizer) else str(opt)
            warnings.warn(
                f"TorchSim NEB supports FIRE, FIRE2, and gradient_descent (got '{opt_name}'); "
                "using FIRE for NEB.",
                stacklevel=3,
            )
            return Optimizer.fire
        return opt

    def _should_skip_small_batch_probe(
        self,
        total_atoms: Optional[int],
        *,
        scaler_override: Optional[float] = None,
    ) -> bool:
        """Return True when an uncached tiny batch can run directly without OOM probing."""
        return (
            scaler_override is None
            and self.max_memory_scaler is None
            and self.small_batch_atom_threshold > 0
            and total_atoms is not None
            and total_atoms <= self.small_batch_atom_threshold
        )

    def _disk_cache_enabled(self) -> bool:
        if not (self.cache_autobatcher and self.disk_cache_autobatcher):
            return False
        # Auto-persist on CUDA; on CPU only use disk cache if caller provided a path.
        return self._torch_device.type == "cuda" or self.autobatcher_cache_path is not None

    def _resolve_disk_cache_path(self) -> Path:
        if self.autobatcher_cache_path is not None:
            return self.autobatcher_cache_path
        env_path = os.environ.get("CARE_TORCHSIM_CACHE_PATH")
        if env_path:
            return Path(env_path)
        return Path.home() / ".cache" / "care" / "torchsim_autobatcher_cache.json"

    def _get_disk_cache_fingerprint(self) -> str:
        if self._disk_cache_fingerprint is not None:
            return self._disk_cache_fingerprint
        gpu_name = "cpu"
        gpu_vram_mb = 0
        if self._torch_device.type == "cuda" and torch.cuda.is_available():
            dev_idx = (
                self._torch_device.index
                if self._torch_device.index is not None
                else torch.cuda.current_device()
            )
            props = torch.cuda.get_device_properties(dev_idx)
            gpu_name = str(props.name)
            gpu_vram_mb = int(props.total_memory // (1024 * 1024))

        def _count_params(obj: Any) -> int:
            if isinstance(obj, torch.nn.Module):
                return sum(int(p.numel()) for p in obj.parameters())
            return 0

        inner_model = getattr(self.model, "model", None)
        n_params = _count_params(self.model)
        if n_params == 0 and inner_model is not None:
            n_params = _count_params(inner_model)

        scalar_attrs: dict[str, Any] = {}
        for attr in (
            "modal",
            "enable_flash",
            "use_cueq",
            "cutoff",
            "compute_forces",
            "compute_stress",
            "memory_scales_with",
            "model_type",
            "name",
        ):
            val = getattr(self.model, attr, None)
            if val is None and inner_model is not None:
                val = getattr(inner_model, attr, None)
            if isinstance(val, (str, int, float, bool)):
                scalar_attrs[attr] = val

        payload = {
            "schema": 1,
            "device_type": self._torch_device.type,
            "gpu_name": gpu_name,
            "gpu_vram_mb": gpu_vram_mb,
            "dtype": str(self.dtype),
            "model_cls": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
            "inner_cls": (
                f"{type(inner_model).__module__}.{type(inner_model).__qualname__}"
                if inner_model is not None
                else None
            ),
            "model_n_params": n_params,
            "model_attrs": scalar_attrs,
            "torch_version": getattr(torch, "__version__", ""),
            "torch_sim_version": getattr(ts, "__version__", ""),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        self._disk_cache_fingerprint = digest
        return digest

    @staticmethod
    def _serialize_cache_key(key: tuple) -> str:
        op_kind, scales_with, regime_key, padding, scale_factor = key
        op_json = list(op_kind) if isinstance(op_kind, tuple) else op_kind
        return json.dumps([op_json, scales_with, regime_key, padding, scale_factor])

    @staticmethod
    def _deserialize_cache_key(raw: str) -> Optional[tuple]:
        try:
            items = json.loads(raw)
            if not isinstance(items, list) or len(items) != 5:
                return None
            op_raw, scales_with, regime_key, padding, scale_factor = items
            op_kind = tuple(op_raw) if isinstance(op_raw, list) else op_raw
            return (
                op_kind,
                str(scales_with),
                int(regime_key),
                float(padding),
                float(scale_factor),
            )
        except Exception:
            return None

    def _load_disk_scaler_cache(self) -> None:
        cache_path = self._resolve_disk_cache_path()
        if not cache_path.exists():
            return
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        entries = data.get("fingerprints", {}).get(self._get_disk_cache_fingerprint(), {})
        if not isinstance(entries, dict):
            return
        for raw_key, val in entries.items():
            key = self._deserialize_cache_key(raw_key)
            if key is None or not isinstance(val, dict):
                continue
            scaler = val.get("scaler")
            is_oom = val.get("is_true_oom")
            if isinstance(scaler, (int, float)) and scaler > 0 and isinstance(is_oom, bool):
                self._autobatcher_scaler_cache[key] = (float(scaler), is_oom)

    def _save_disk_scaler_cache(self) -> None:
        if not self._disk_cache_enabled() or not self._autobatcher_scaler_cache:
            return
        cache_path = self._resolve_disk_cache_path()
        fp = self._get_disk_cache_fingerprint()
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {"schema": 1, "fingerprints": {}}
            if cache_path.exists():
                try:
                    loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(loaded.get("fingerprints"), dict):
                        data = loaded
                except Exception:
                    pass
            fp_entries = data["fingerprints"].setdefault(fp, {})
            if not isinstance(fp_entries, dict):
                fp_entries = {}
                data["fingerprints"][fp] = fp_entries
            now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            for key, (scaler, is_oom) in self._autobatcher_scaler_cache.items():
                raw_key = self._serialize_cache_key(key)
                prev = fp_entries.get(raw_key)
                if (
                    not isinstance(prev, dict)
                    or is_oom
                    or not prev.get("is_true_oom", False)
                    or scaler > float(prev.get("scaler", 0.0))
                ):
                    fp_entries[raw_key] = {
                        "scaler": float(scaler),
                        "is_true_oom": bool(is_oom),
                        "updated_utc": now_utc,
                    }
            tmp_path = cache_path.with_name(
                f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except Exception:
            # Never fail a calculation because a cache directory is read-only or unavailable.
            pass

    def _delete_disk_scaler_cache_entry(self) -> None:
        cache_path = self._resolve_disk_cache_path()
        if not cache_path.exists():
            return
        fp = self._get_disk_cache_fingerprint()
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("fingerprints"), dict):
                return
            if fp not in data["fingerprints"]:
                return
            del data["fingerprints"][fp]
            tmp_path = cache_path.with_name(
                f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except Exception:
            pass

    def _can_use_autobatcher(
        self, n_groups: int, scaler_override: Optional[float] = None
    ) -> bool:
        if not self.autobatch or n_groups <= 1:
            return False
        effective_scaler = (
            scaler_override if scaler_override is not None else self.max_memory_scaler
        )
        # TorchSim's OOM-based memory probing only supports CUDA devices.
        if self._torch_device.type != "cuda" and effective_scaler is None:
            return False
        return True

    def _effective_max_atoms_to_try(self, total_atoms: Optional[int]) -> int:
        """Cap AutoBatcher OOM probing to the atom budget actually needed for this batch.

        TorchSim's ``determine_max_batch_size`` steps back two geometric increments
        (``scale_factor**2``) from OOM and multiplies by ``max_memory_padding``.
        Capping ``max_atoms_to_try`` at ``ceil(total_atoms * scale^2 / padding)``
        prevents tiny batches (e.g. a few gas molecules) from probing tens of
        thousands of replicated systems while still triggering OOM whenever the
        requested batch exceeds the VRAM budget.
        """
        if total_atoms is None or total_atoms <= 0:
            return self.max_atoms_to_try
        needed = int(
            math.ceil(
                total_atoms
                * (self.memory_scaling_factor ** 2)
                / self.max_memory_padding
            )
        )
        return min(self.max_atoms_to_try, max(needed, total_atoms))

    def _split_by_scaler_regime(
        self, atoms_list: list[Atoms], *, scaler_override: Optional[float] = None
    ) -> list[list[int]]:
        """Group heterogeneous batches (e.g. vacuum-box gas + dense slabs) by scaler regime.

        Under ``n_atoms_x_density``, a 2-atom gas molecule in a 20 Å box can have a
        metric >1000x smaller than a metal slab, which causes TorchSim's min/max
        estimator to under-batch the slabs. Splitting only when the scaler span
        exceeds 20x keeps homogeneous batches in one pass while preserving full
        GPU utilization on mixed batches.
        """
        n = len(atoms_list)
        if (
            n <= 1
            or not self.autobatch
            or self.max_memory_scaler is not None
            or scaler_override is not None
            or self._torch_device.type != "cuda"
        ):
            return [list(range(n))]

        state = self._atoms_list_to_state(atoms_list, include_constraints=False)
        scalers = calculate_memory_scalers(
            state, memory_scales_with=self.memory_scales_with, cutoff=self.cutoff
        )
        pos_scalers = [s for s in scalers if s > 0]
        if not pos_scalers or (max(pos_scalers) / min(pos_scalers)) <= 20.0:
            return [list(range(n))]

        log_base = math.log(20.0)
        buckets: dict[int, list[int]] = {}
        for idx, s in enumerate(scalers):
            key = int(math.floor(math.log(max(s, 1e-9)) / log_base))
            buckets.setdefault(key, []).append(idx)
        return [buckets[k] for k in sorted(buckets)]

    def _scaler_regime_key(self, max_sys_scaler: float) -> int:
        return int(math.floor(math.log(max(max_sys_scaler, 1e-9)) / math.log(20.0)))

    def _cache_key(self, op_kind: Any, regime_key: int) -> tuple:
        return (
            op_kind,
            self.memory_scales_with,
            regime_key,
            round(self.max_memory_padding, 4),
            round(self.memory_scaling_factor, 4),
        )

    def _compute_batch_scaler_stats(
        self, state: "ts.SimState", *, group_size: int = 1
    ) -> tuple[int, float, float, int]:
        """Return (regime_key, max_group_scaler, total_scaler, max_group_atoms)."""
        sys_scalers = calculate_memory_scalers(
            state, memory_scales_with=self.memory_scales_with, cutoff=self.cutoff
        )
        if not sys_scalers:
            return 0, 0.0, 0.0, 0
        max_sys_scaler = max(sys_scalers)
        regime_key = self._scaler_regime_key(max_sys_scaler)
        total_scaler = float(sum(sys_scalers))
        n_atoms_per_sys = state.n_atoms_per_system.tolist()
        if group_size > 1 and state.n_groups < state.n_systems:
            group_scalers = [0.0] * state.n_groups
            group_atoms = [0] * state.n_groups
            for g_idx, sc, na in zip(state.group_idx.tolist(), sys_scalers, n_atoms_per_sys):
                group_scalers[g_idx] += sc
                group_atoms[g_idx] += na
            return regime_key, float(max(group_scalers)), total_scaler, int(max(group_atoms))
        return regime_key, float(max_sys_scaler), total_scaler, int(max(n_atoms_per_sys))

    def _lookup_cached_scaler(
        self,
        *,
        op_kind: Any,
        regime_key: int,
        max_group_scaler: float,
        total_scaler: float,
        neb_num_images: Optional[int] = None,
    ) -> Optional[float]:
        if not self.cache_autobatcher or self.max_memory_scaler is not None:
            return None

        entry = self._autobatcher_scaler_cache.get(self._cache_key(op_kind, regime_key))
        if entry is not None:
            cached_scaler, is_true_oom = entry
            if max_group_scaler <= cached_scaler and (
                is_true_oom or total_scaler <= cached_scaler
            ):
                return cached_scaler

        # Cross-stage derivation: reuse cached single-structure model limit for
        # endpoint-cached NEB where only n_images / (n_images + 2) images run in model.
        if neb_num_images is not None and neb_num_images > 0 and self.cache_neb_endpoints:
            model_entry = self._autobatcher_scaler_cache.get(
                self._cache_key("model", regime_key)
            )
            if model_entry is not None:
                model_scaler, model_is_true_oom = model_entry
                derived = model_scaler * ((neb_num_images + 2.0) / float(neb_num_images))
                if max_group_scaler <= derived and (
                    model_is_true_oom or total_scaler <= derived
                ):
                    return derived

        return None

    def _store_cached_scaler(
        self,
        *,
        op_kind: Any,
        regime_key: int,
        estimated_scaler: Optional[float],
        effective_max_atoms: int,
        max_group_atoms: int,
        max_group_scaler: float,
    ) -> None:
        if (
            not self.cache_autobatcher
            or self.max_memory_scaler is not None
            or estimated_scaler is None
            or estimated_scaler <= 0
            or max_group_atoms <= 0
            or max_group_scaler <= 0
        ):
            return
        cap_upper = (
            (effective_max_atoms / float(max_group_atoms))
            * max_group_scaler
            * self.max_memory_padding
        )
        is_true_oom = (effective_max_atoms >= self.max_atoms_to_try) or (
            estimated_scaler < 0.85 * cap_upper
        )
        key = self._cache_key(op_kind, regime_key)
        prev = self._autobatcher_scaler_cache.get(key)
        if prev is None or is_true_oom or estimated_scaler > prev[0]:
            self._autobatcher_scaler_cache[key] = (float(estimated_scaler), bool(is_true_oom))
            self._save_disk_scaler_cache()

    def _atoms_to_graphs_parallel(
        self,
        items: list[tuple[Atoms, Any]],
        *,
        filter: bool,
    ) -> list[Any]:
        """Run Voronoi atoms_to_graph checks, parallelized across threads for larger batches."""
        if not items:
            return []
        if len(items) < 4 or self.num_workers <= 1:
            return [
                atoms_to_graph(at, atom_tags=tags, surface_order=-1, filter=filter)
                for at, tags in items
            ]

        def _convert(pair: tuple[Atoms, Any]) -> Any:
            at, tags = pair
            return atoms_to_graph(at, atom_tags=tags, surface_order=-1, filter=filter)

        with ThreadPoolExecutor(max_workers=min(self.num_workers, len(items))) as ex:
            return list(ex.map(_convert, items))

    def _make_static_autobatcher(
        self,
        n_systems: int,
        *,
        model: Optional["ModelInterface"] = None,
        scaler_override: Optional[float] = None,
        total_atoms: Optional[int] = None,
    ) -> Union["BinningAutoBatcher", bool]:
        if not self._can_use_autobatcher(n_systems, scaler_override=scaler_override):
            return False
        if self._should_skip_small_batch_probe(total_atoms, scaler_override=scaler_override):
            return False
        return BinningAutoBatcher(
            model=model or self.model,
            memory_scales_with=self.memory_scales_with,
            cutoff=self.cutoff,
            max_memory_scaler=(
                scaler_override if scaler_override is not None else self.max_memory_scaler
            ),
            max_atoms_to_try=self._effective_max_atoms_to_try(total_atoms),
            memory_scaling_factor=self.memory_scaling_factor,
            max_memory_padding=self.max_memory_padding,
            oom_error_message=self.oom_error_message,
        )

    def _make_optimize_autobatcher(
        self,
        n_groups: int,
        *,
        model: Optional["ModelInterface"] = None,
        scaler_override: Optional[float] = None,
        total_atoms: Optional[int] = None,
    ) -> Union["InFlightAutoBatcher", bool]:
        if not self._can_use_autobatcher(n_groups, scaler_override=scaler_override):
            return False
        if self._should_skip_small_batch_probe(total_atoms, scaler_override=scaler_override):
            return False
        return InFlightAutoBatcher(
            model=model or self.model,
            memory_scales_with=self.memory_scales_with,
            cutoff=self.cutoff,
            max_memory_scaler=(
                scaler_override if scaler_override is not None else self.max_memory_scaler
            ),
            max_atoms_to_try=self._effective_max_atoms_to_try(total_atoms),
            memory_scaling_factor=self.memory_scaling_factor,
            max_memory_padding=self.max_memory_padding,
            oom_error_message=self.oom_error_message,
        )

    def _atoms_list_to_state(
        self, atoms_list: list[Atoms], *, include_constraints: bool = True
    ) -> "ts.SimState":
        state = ts.io.atoms_to_state(
            atoms_list, device=self._torch_device, dtype=self.dtype
        )
        if include_constraints:
            fixed_indices: list[int] = []
            atom_offset = 0
            for atoms in atoms_list:
                fixed = _extract_fixed_indices(atoms)
                if fixed:
                    fixed_indices.extend(atom_offset + idx for idx in fixed)
                atom_offset += len(atoms)
            if fixed_indices:
                state.constraints = [
                    TSFixAtoms(
                        atom_idx=torch.tensor(
                            fixed_indices, dtype=torch.long, device=self._torch_device
                        )
                    )
                ]
        return state

    def _clear_cuda_cache(self) -> None:
        if self._torch_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @_timed_stage("static")
    def _run_static_batch(
        self,
        atoms_list: list[Atoms],
        *,
        attach_calculator: bool = True,
        scaler_override: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        if not atoms_list:
            return []

        buckets = self._split_by_scaler_regime(atoms_list, scaler_override=scaler_override)
        ordered_results: list[Optional[dict[str, Any]]] = [None] * len(atoms_list)

        for bucket_indices in buckets:
            bucket_atoms = [atoms_list[i] for i in bucket_indices]
            state = self._atoms_list_to_state(bucket_atoms, include_constraints=False)
            eff_max_atoms = self._effective_max_atoms_to_try(state.n_atoms)
            use_cache = (
                scaler_override is None
                and self.max_memory_scaler is None
                and self.autobatch
                and len(bucket_atoms) > 1
                and self._torch_device.type == "cuda"
                and not self._should_skip_small_batch_probe(state.n_atoms)
            )
            cached_scaler: Optional[float] = None
            regime_key = 0
            max_g_scaler = 0.0
            max_g_atoms = 0
            if use_cache:
                regime_key, max_g_scaler, total_sc, max_g_atoms = (
                    self._compute_batch_scaler_stats(state)
                )
                cached_scaler = self._lookup_cached_scaler(
                    op_kind="model",
                    regime_key=regime_key,
                    max_group_scaler=max_g_scaler,
                    total_scaler=total_sc,
                )
            eff_scaler = scaler_override if scaler_override is not None else cached_scaler
            batcher = self._make_static_autobatcher(
                len(bucket_atoms),
                scaler_override=eff_scaler,
                total_atoms=state.n_atoms,
            )
            raw_props = ts.static(
                state,
                self.model,
                autobatcher=batcher,
                pbar=self.pbar,
            )
            if isinstance(batcher, BinningAutoBatcher):
                self.last_max_memory_scaler = batcher.max_memory_scaler
                if use_cache and cached_scaler is None:
                    self._store_cached_scaler(
                        op_kind="model",
                        regime_key=regime_key,
                        estimated_scaler=batcher.max_memory_scaler,
                        effective_max_atoms=eff_max_atoms,
                        max_group_atoms=max_g_atoms,
                        max_group_scaler=max_g_scaler,
                    )

            for orig_idx, atoms, prop in zip(bucket_indices, bucket_atoms, raw_props):
                energy = float(prop["potential_energy"].detach().cpu().reshape(-1)[0].item())
                entry: dict[str, Any] = {"energy": energy}

                sp_kwargs: dict[str, Any] = {"energy": energy}
                if "forces" in prop and self.model.compute_forces:
                    forces = prop["forces"].detach().cpu().numpy().astype(float, copy=False)
                    entry["forces"] = forces
                    sp_kwargs["forces"] = forces
                if "stress" in prop and self.model.compute_stress:
                    stress_tensor = prop["stress"].detach().cpu().numpy()
                    if stress_tensor.ndim == 3 and stress_tensor.shape[0] == 1:
                        stress_tensor = stress_tensor[0]
                    if stress_tensor.shape == (3, 3) and not np.isnan(stress_tensor).any():
                        entry["stress"] = stress_tensor.astype(float, copy=False)
                        if np.all(atoms.pbc):
                            sp_kwargs["stress"] = _tensor_stress_to_voigt(stress_tensor)

                if attach_calculator:
                    atoms.calc = SinglePointCalculator(atoms, **sp_kwargs)
                elif self.del_traj:
                    atoms.calc = None

                ordered_results[orig_idx] = entry

        self._clear_cuda_cache()
        return [r for r in ordered_results if r is not None]

    def eval_single_point(
        self, x: Union[Atoms, list[Atoms]], **kwargs
    ) -> Union[dict[str, Any], list[dict[str, Any]]]:
        """Run batched single-point energy/force calculations via ``torch_sim.static``."""
        original_attrs = {}
        for key, value in kwargs.items():
            if hasattr(self, key):
                original_attrs[key] = getattr(self, key)
                setattr(self, key, value)
        try:
            if isinstance(x, Atoms):
                return self._run_static_batch([x], attach_calculator=True)[0]
            if isinstance(x, (list, tuple)):
                if not x:
                    return []
                if not all(isinstance(item, Atoms) for item in x):
                    raise TypeError("All elements passed to eval_single_point must be ASE Atoms.")
                return self._run_static_batch(list(x), attach_calculator=True)
            raise TypeError(
                f"eval_single_point expects Atoms or list[Atoms], got {type(x).__name__}."
            )
        finally:
            for key, value in original_attrs.items():
                setattr(self, key, value)

    @_timed_stage("relax")
    def _run_relax_batch(
        self,
        atoms_list: list[Atoms],
        *,
        scaler_override: Optional[float] = None,
        max_steps_override: Optional[int] = None,
        fmax_override: Optional[float] = None,
        optimizer_override: Optional[Union[str, "Optimizer"]] = None,
        return_fmax: bool = False,
    ) -> Union[tuple[list[float], Optional[float]], tuple[list[float], Optional[float], list[float]]]:
        """Relax a batch of ASE Atoms in-place and return (energies, estimated_scaler[, fmax_list])."""
        if not atoms_list:
            if return_fmax:
                return [], scaler_override, []
            return [], scaler_override

        eff_max_steps = self.max_steps if max_steps_override is None else int(max_steps_override)
        eff_fmax = self.fmax if fmax_override is None else float(fmax_override)

        if self.single_point or eff_max_steps <= 0:
            sp_results = self._run_static_batch(
                atoms_list,
                attach_calculator=not self.del_traj,
                scaler_override=scaler_override,
            )
            e_list = [float(r["energy"]) for r in sp_results]
            if return_fmax:
                fm_list: list[float] = []
                for at, r in zip(atoms_list, sp_results):
                    f_arr = np.asarray(r["forces"], dtype=np.float64).copy()
                    fixed = _extract_fixed_indices(at)
                    if fixed:
                        f_arr[fixed] = 0.0
                    fm_list.append(
                        float(np.linalg.norm(f_arr, axis=1).max()) if len(f_arr) else 0.0
                    )
                return e_list, self.last_max_memory_scaler, fm_list
            return e_list, self.last_max_memory_scaler

        energies: list[Optional[float]] = [None] * len(atoms_list)
        fmax_list: list[float] = [0.0] * len(atoms_list)
        static_indices: list[int] = []
        free_indices: list[int] = []

        for idx, atoms in enumerate(atoms_list):
            fixed = _extract_fixed_indices(atoms)
            if len(atoms) == 0 or len(fixed) >= len(atoms):
                static_indices.append(idx)
            else:
                free_indices.append(idx)

        estimated_scaler = scaler_override
        if static_indices:
            static_atoms = [atoms_list[i] for i in static_indices]
            sp_results = self._run_static_batch(
                static_atoms,
                attach_calculator=not self.del_traj,
                scaler_override=estimated_scaler,
            )
            for idx, res in zip(static_indices, sp_results):
                energies[idx] = res["energy"]
                fmax_list[idx] = 0.0

        if free_indices:
            eff_opt = (
                self._resolve_ts_optimizer()
                if optimizer_override is None
                else _parse_ts_optimizer(optimizer_override)
            )
            eff_init_kw = self.init_kwargs if optimizer_override is None else {}
            eff_opt_kw = self.optimizer_kwargs if optimizer_override is None else {}

            free_atoms_all = [atoms_list[i] for i in free_indices]
            buckets = self._split_by_scaler_regime(
                free_atoms_all, scaler_override=estimated_scaler
            )
            eff_swaps = max(1, min(self.steps_between_swaps, eff_max_steps))
            if eff_max_steps % eff_swaps != 0 and eff_max_steps < 20:
                eff_swaps = 1

            for bucket_local_indices in buckets:
                bucket_orig_indices = [free_indices[i] for i in bucket_local_indices]
                bucket_atoms = [atoms_list[i] for i in bucket_orig_indices]
                state = self._atoms_list_to_state(bucket_atoms, include_constraints=True)
                bucket_scaler_override = estimated_scaler if len(buckets) == 1 else None
                eff_max_atoms = self._effective_max_atoms_to_try(state.n_atoms)
                use_cache = (
                    bucket_scaler_override is None
                    and self.max_memory_scaler is None
                    and self.autobatch
                    and len(bucket_atoms) > 1
                    and self._torch_device.type == "cuda"
                    and not self._should_skip_small_batch_probe(state.n_atoms)
                )
                cached_scaler: Optional[float] = None
                regime_key = 0
                max_g_scaler = 0.0
                max_g_atoms = 0
                if use_cache:
                    regime_key, max_g_scaler, total_sc, max_g_atoms = (
                        self._compute_batch_scaler_stats(state)
                    )
                    cached_scaler = self._lookup_cached_scaler(
                        op_kind="model",
                        regime_key=regime_key,
                        max_group_scaler=max_g_scaler,
                        total_scaler=total_sc,
                    )
                eff_scaler = (
                    bucket_scaler_override
                    if bucket_scaler_override is not None
                    else cached_scaler
                )
                batcher = self._make_optimize_autobatcher(
                    len(bucket_atoms),
                    scaler_override=eff_scaler,
                    total_atoms=state.n_atoms,
                )

                final_state = ts.optimize(
                    state,
                    self.model,
                    optimizer=eff_opt,
                    convergence_fn=generate_force_convergence_fn(eff_fmax),
                    max_steps=eff_max_steps,
                    steps_between_swaps=eff_swaps,
                    autobatcher=batcher,
                    pbar=self.pbar,
                    init_kwargs=eff_init_kw or None,
                    **eff_opt_kw,
                )
                if isinstance(batcher, InFlightAutoBatcher):
                    self.last_max_memory_scaler = batcher.max_memory_scaler
                    if use_cache and cached_scaler is None:
                        self._store_cached_scaler(
                            op_kind="model",
                            regime_key=regime_key,
                            estimated_scaler=batcher.max_memory_scaler,
                            effective_max_atoms=eff_max_atoms,
                            max_group_atoms=max_g_atoms,
                            max_group_scaler=max_g_scaler,
                        )
                    if len(buckets) == 1:
                        estimated_scaler = batcher.max_memory_scaler

                positions_np = final_state.positions.detach().cpu().numpy()
                energies_np = final_state.energy.detach().cpu().numpy().reshape(-1)
                forces_np = (
                    final_state.forces.detach().cpu().numpy()
                    if getattr(final_state, "forces", None) is not None
                    else None
                )

                atom_offset = 0
                for local_i, orig_i in enumerate(bucket_orig_indices):
                    atoms = atoms_list[orig_i]
                    n_atoms = len(atoms)
                    atoms.set_positions(positions_np[atom_offset : atom_offset + n_atoms])
                    e_val = float(energies_np[local_i])
                    energies[orig_i] = e_val
                    if forces_np is not None:
                        f_slice = forces_np[atom_offset : atom_offset + n_atoms].copy()
                        fixed = _extract_fixed_indices(atoms)
                        if fixed:
                            f_slice[fixed] = 0.0
                        fmax_list[orig_i] = (
                            float(np.linalg.norm(f_slice, axis=1).max())
                            if len(f_slice)
                            else 0.0
                        )
                    if not self.del_traj:
                        sp_kw: dict[str, Any] = {"energy": e_val}
                        if forces_np is not None:
                            sp_kw["forces"] = forces_np[atom_offset : atom_offset + n_atoms]
                        atoms.calc = SinglePointCalculator(atoms, **sp_kw)
                    else:
                        atoms.calc = None
                    atom_offset += n_atoms

            self._clear_cuda_cache()

        if return_fmax:
            return [float(e) for e in energies], estimated_scaler, fmax_list
        return [float(e) for e in energies], estimated_scaler

    def _eval_atoms(self, atoms: Atoms, **kwargs) -> None:
        self._run_relax_batch([atoms])

    def _eval_atoms_batch(self, atoms_list: list[Atoms], **kwargs) -> None:
        self._run_relax_batch(atoms_list)

    def _ensure_surfaces_evaluated(self, surfaces: Sequence[Surface]) -> None:
        unique_unevaluated: list[Surface] = []
        seen_ids: set[int] = set()
        for surface in surfaces:
            if getattr(surface, "energy", None) is None and id(surface) not in seen_ids:
                seen_ids.add(id(surface))
                unique_unevaluated.append(surface)
        if not unique_unevaluated:
            return
        slabs = [surface.slab for surface in unique_unevaluated]
        energies, _ = self._run_relax_batch(slabs)
        for surface, energy in zip(unique_unevaluated, energies):
            surface.energy = energy

    def _ensure_surface_evaluated(self, surface: Surface) -> None:
        self._ensure_surfaces_evaluated([surface])

    def _eval_gas_species(self, intermediate: GasSpecies, **kwargs) -> None:
        self._eval_species_batch([intermediate], **kwargs)

    def _eval_species(self, intermediate: Intermediate, **kwargs) -> None:
        self._eval_species_batch([intermediate], **kwargs)

    @_timed_stage("species")
    def _eval_species_batch(
        self, intermediates: list[Intermediate], **kwargs
    ) -> None:
        if not intermediates:
            return

        # Validate domains first
        for intermediate in intermediates:
            if isinstance(intermediate, SurfaceSite):
                continue
            if not all(
                elem in self.adsorbate_domain
                for elem in intermediate.molecule.get_chemical_symbols()
            ):
                raise ValueError(
                    f"{self.__class__.__name__} cannot evaluate elements outside its domain."
                )

        gas_species: list[GasSpecies] = []
        ads_species: list[AdsorbedSpecies] = []
        seen_gas: set[int] = set()
        seen_ads: set[int] = set()

        for intermediate in intermediates:
            if isinstance(intermediate, GasSpecies) and id(intermediate) not in seen_gas:
                seen_gas.add(id(intermediate))
                gas_species.append(intermediate)
            elif (
                isinstance(intermediate, AdsorbedSpecies)
                and id(intermediate) not in seen_ads
            ):
                seen_ads.add(id(intermediate))
                ads_species.append(intermediate)

        # 1. Batch evaluate all GasSpecies together
        if gas_species:
            gas_mols = [inter.molecule.copy() for inter in gas_species]
            gas_energies, _ = self._run_relax_batch(gas_mols)
            for inter, mol, energy in zip(gas_species, gas_mols, gas_energies):
                inter.E = energy
                inter.molecule = mol

        # 2. Batch evaluate all AdsorbedSpecies together
        if not ads_species:
            if self.species_vibrations:
                self.compute_species_vibrations(gas_species)
            return

        surfaces: list[Surface] = []
        for inter in ads_species:
            surface = getattr(inter, "catalyst", None)
            if not isinstance(surface, Surface):
                raise ValueError(f"No surface attached to intermediate {inter.code}.")
            surfaces.append(surface)
        self._ensure_surfaces_evaluated(surfaces)

        # Prepare adsorption candidates for every AdsorbedSpecies
        trackers: list[dict[str, Any]] = []
        for inter in ads_species:
            surface = inter.catalyst
            candidates = place_adsorbate(inter, surface, -1)
            trackers.append(
                {
                    "intermediate": inter,
                    "surface": surface,
                    "candidates": candidates,
                    "cursor": 0,
                    "attempts": 0,
                    "ads_config_dict": {},
                    "best_broken_ads": None,
                    "lowest_broken_mu": float("inf"),
                    "last_attempt_energy": None,
                }
            )

        # Round-robin batched relaxation across all intermediates
        while True:
            pending_meta: list[tuple[dict[str, Any], int, Atoms]] = []
            for tracker in trackers:
                need = self.num_configs - len(tracker["ads_config_dict"])
                remaining_attempts = self.patience - tracker["attempts"]
                remaining_cands = len(tracker["candidates"]) - tracker["cursor"]
                take = min(need, remaining_attempts, remaining_cands)
                if take <= 0:
                    continue
                for _ in range(take):
                    cand_idx = tracker["cursor"]
                    cand_atoms = tracker["candidates"][cand_idx]
                    tracker["cursor"] += 1
                    tracker["attempts"] += 1
                    pending_meta.append((tracker, cand_idx, cand_atoms))

            if not pending_meta:
                break

            batch_atoms = [item[2] for item in pending_meta]
            batch_energies, _ = self._run_relax_batch(batch_atoms)

            graphs = self._atoms_to_graphs_parallel(
                [(item[2], item[2].get_array("atom_tags")) for item in pending_meta],
                filter=True,
            )

            for (tracker, cand_idx, adsorption), current_energy, g in zip(
                pending_meta, batch_energies, graphs
            ):
                tracker["last_attempt_energy"] = current_energy
                if g is None:
                    if current_energy < tracker["lowest_broken_mu"]:
                        tracker["lowest_broken_mu"] = current_energy
                        tracker["best_broken_ads"] = adsorption.copy()
                    continue

                inter = tracker["intermediate"]
                surface = tracker["surface"]
                tracker["ads_config_dict"][str(cand_idx)] = {
                    "ase": adsorption,
                    "mu": self._calc_adsorbed_mu(
                        current_energy, inter, surface, adsorption
                    ),
                    "connectivity": True,
                }

        for tracker in trackers:
            inter = tracker["intermediate"]
            surface = tracker["surface"]
            ads_config_dict = tracker["ads_config_dict"]
            if len(ads_config_dict) == 0:
                warnings.warn(
                    f"Failed to find intact configuration for {inter.formula}. "
                    "Falling back to broken structure."
                )
                fallback_ads = (
                    tracker["best_broken_ads"]
                    if tracker["best_broken_ads"] is not None
                    else (tracker["candidates"][-1] if tracker["candidates"] else None)
                )
                fallback_energy = (
                    tracker["lowest_broken_mu"]
                    if tracker["best_broken_ads"] is not None
                    else tracker["last_attempt_energy"]
                )
                if fallback_ads is not None and fallback_energy is not None:
                    ads_config_dict["0"] = {
                        "ase": fallback_ads,
                        "mu": self._calc_adsorbed_mu(
                            fallback_energy, inter, surface, fallback_ads
                        ),
                        "connectivity": False,
                    }
            inter.ads_configs = ads_config_dict

        if self.species_vibrations:
            self.compute_species_vibrations(gas_species + ads_species)

    @_timed_stage("species_vib")
    def compute_species_vibrations(self, intermediates: Sequence[Intermediate]) -> None:
        """Finite-difference vibrations of isolated species, stored in ``species.vib``.

        These frequencies define each species' own free energy G_i(T), which the
        mechanism exporter needs so that every closed loop of the network obeys
        sum(dG) = 0 (reaction-local ``rxn.thermo`` cannot guarantee this because
        each reaction uses its own IS/FS configurations).

        * Adsorbed species: adsorbate atoms (``atom_tags == 1``) of the lowest-energy
          adsorption configuration, slab frozen -- the same harmonic adsorbate model
          used for the reaction IS/FS/TS in ``rxn.thermo``.
        * Gas species: all atoms of the relaxed molecule (3N modes; the near-zero
          translational/rotational modes are dropped later when ideal-gas
          thermochemistry is built).
        """
        jobs: list[tuple[Intermediate, Atoms, Optional[str], bool, list[int]]] = []
        for inter in intermediates:
            if isinstance(inter, AdsorbedSpecies):
                if not inter.ads_configs:
                    continue
                key, conf = min(inter.ads_configs.items(), key=lambda kv: kv[1]["mu"])
                at = conf["ase"]
                jobs.append(
                    (inter, at, str(key), bool(conf.get("connectivity", True)),
                     get_adsorbate_vib_indices(at))
                )
            elif isinstance(inter, GasSpecies):
                mol = inter.molecule
                if mol is None or len(mol) == 0:
                    continue
                jobs.append((inter, mol, None, True, list(range(len(mol)))))
        if not jobs:
            return
        vibs = self.compute_vibrations_batched(
            [j[1] for j in jobs], indices_list=[j[4] for j in jobs]
        )
        for (inter, _at, key, intact, _idx), v in zip(jobs, vibs):
            inter.vib = {
                "phase": inter.phase,
                "E_eV": float(inter.E) if inter.E is not None else None,
                "config_key": key,
                "intact": intact,
                "n_atoms_displaced": int(v["n_ads"]),
                "delta_A": float(v["delta_A"]),
                "hessian_asym_rel": float(v["hessian_asym_rel"]),
                "freqs_cm1": [float(f) for f in v["freqs_cm1"]],
            }

    def _select_best_split_candidate(
        self,
        joined_atoms: Atoms,
        candidates: list[Atoms],
        energies: list[float],
        graphs: list[Any],
        target_nx_signature: tuple,
        *,
        exclude_atoms: Optional[Atoms] = None,
        min_distinct_rmsd: float = 0.3,
        energy_window_eV: float = 0.35,
    ) -> tuple[Optional[Atoms], Optional[Any], bool]:
        """Select the best relaxed split candidate matching ``target_nx_signature``.

        Among candidates satisfying ``_split_graph_matches_target``, filters to those
        within ``energy_window_eV`` of the lowest valid energy (preferring structures
        distinct from ``exclude_atoms`` when provided) and picks the shortest 3N path
        to ``joined_atoms`` so subsequent NEB/Dimer avoids unnecessary surface diffusion.
        """
        valid_entries: list[tuple[float, float, bool, Atoms, Any]] = []
        frag_entries: list[tuple[float, Atoms, Any]] = []

        p_ref = joined_atoms.get_positions()
        p_excl = exclude_atoms.get_positions() if exclude_atoms is not None else None
        tags = (
            np.asarray(joined_atoms.get_array("atom_tags"))
            if "atom_tags" in joined_atoms.arrays
            else None
        )
        ads_mask = (tags == 1) if tags is not None else np.ones(len(joined_atoms), dtype=bool)

        for cand, en, gr in zip(candidates, energies, graphs):
            if _split_graph_matches_target(gr, target_nx_signature):
                cand_unw = unwrap_fs_to_is(joined_atoms, cand)
                path_len = float(np.linalg.norm(cand_unw.get_positions() - p_ref))
                is_distinct = True
                if p_excl is not None:
                    cand_vs_excl = unwrap_fs_to_is(exclude_atoms, cand)
                    diff_ads = (cand_vs_excl.get_positions() - p_excl)[ads_mask]
                    rmsd = float(np.sqrt(np.mean(np.sum(diff_ads * diff_ads, axis=-1)))) if len(diff_ads) else 0.0
                    is_distinct = rmsd >= min_distinct_rmsd
                valid_entries.append((float(en), path_len, is_distinct, cand, gr))
            elif is_adsorbate_fragmented(gr):
                frag_entries.append((float(en), cand, gr))

        if valid_entries:
            distinct_valid = [e for e in valid_entries if e[2]]
            pool = distinct_valid if distinct_valid else valid_entries
            e_min = min(e[0] for e in pool)
            near_min = [e for e in pool if e[0] <= e_min + energy_window_eV]
            best = min(near_min, key=lambda e: (e[1], e[0]))
            best[3].calc = None
            return best[3], best[4], True

        if frag_entries:
            best_f = min(frag_entries, key=lambda e: e[0])
            best_f[1].calc = None
            return best_f[1], best_f[2], False

        return None, None, False

    @_timed_stage("prepare_endpoints")
    def _prepare_reaction_states_batch(
        self, reactions: list[ElementaryReaction], *, reuse_states: bool = False
    ) -> list[ElementaryReaction]:
        """Prepare IS/FS endpoints for NEB reactions, batching split-state relaxations.

        Validates that split states match ``target_nx_signature`` (not merely
        fragmentation) and falls back to multi-azimuth batched candidate generation
        when the default split direction fails connectivity validation.
        """
        ready_reactions: list[ElementaryReaction] = []
        split_tasks: list[dict[str, Any]] = []

        for rxn in reactions:
            if not rxn.requires_neb:
                continue
            if reuse_states and rxn.is_atoms is not None and rxn.fs_atoms is not None:
                ready_reactions.append(rxn)
                continue

            if isinstance(rxn, (BondBreaking, BondFormation)):
                try:
                    if isinstance(rxn, BondBreaking):
                        joined_species = [
                            inter
                            for inter in list(rxn.reactants)
                            if isinstance(inter, AdsorbedSpecies)
                        ][0]
                        target_nx = _build_fragment_nx(rxn.stoic, list(rxn.products))
                        target_side = "fs"
                    else:
                        joined_species = [
                            inter
                            for inter in list(rxn.products)
                            if isinstance(inter, AdsorbedSpecies)
                        ][0]
                        target_nx = _build_fragment_nx(rxn.stoic, list(rxn.reactants))
                        target_side = "is"

                    target_sig = connectivity_signature(target_nx)
                    bond_tuple = tuple(rxn.r_type.split("-"))
                    ctx = _prepare_split_context(
                        joined_species=joined_species,
                        target_nx_signature=target_sig,
                        bond=bond_tuple,
                        evaluator=self,
                    )
                    if target_side == "fs":
                        rxn.is_atoms = ctx["joined_atoms"].copy()
                        rxn.is_graph = ctx["joined_graph"]
                    else:
                        rxn.fs_atoms = ctx["joined_atoms"].copy()
                        rxn.fs_graph = ctx["joined_graph"]

                    self._last_split_meta[id(rxn)] = {
                        "ctx": ctx,
                        "joined_species": joined_species,
                        "bond": bond_tuple,
                        "config_key": ctx.get("config_key"),
                        "target_side": target_side,
                        "target_nx_signature": target_sig,
                        "is_nx_signature": ctx.get("is_nx_signature"),
                        "fragment_groups": [
                            list(ctx["node_indices_B"]),
                            list(ctx["node_indices_C"]),
                        ],
                        "fs_graph_valid": True,
                    }
                    split_tasks.append(
                        {
                            "reaction": rxn,
                            "target_side": target_side,
                            "target_sig": target_sig,
                            "ctx": ctx,
                            "increment": 0.0,
                            "fallback_fragmented": None,
                        }
                    )
                except Exception as e:
                    print(
                        f"Error occurred while defining initial and final states "
                        f"for reaction {rxn.repr_hr}: {e}"
                    )
            else:
                try:
                    rxn.get_states(self)
                    if rxn.is_atoms is not None and rxn.fs_atoms is not None:
                        ready_reactions.append(rxn)
                except Exception as e:
                    print(
                        f"Error occurred while defining initial and final states "
                        f"for reaction {rxn.repr_hr}: {e}"
                    )

        # Batched displacement + relaxation loop for all split-state reactions
        active_tasks = split_tasks
        need_azimuth_recovery: list[dict[str, Any]] = []
        while active_tasks:
            still_trying: list[dict[str, Any]] = []
            batch_atoms: list[Atoms] = []

            for task in active_tasks:
                if task["increment"] >= 3.0:
                    need_azimuth_recovery.append(task)
                    continue
                ctx = task["ctx"]
                split_atoms = ctx["split_atoms"]
                split_atoms.positions[ctx["atoms_to_move"]] += (
                    self.dx + task["increment"]
                ) * ctx["direction"]
                split_atoms.wrap()
                still_trying.append(task)
                batch_atoms.append(split_atoms)

            if not still_trying:
                break

            self._run_relax_batch(batch_atoms)

            split_graphs = self._atoms_to_graphs_parallel(
                [(t["ctx"]["split_atoms"], t["ctx"]["atom_tags_array"]) for t in still_trying],
                filter=False,
            )

            next_tasks: list[dict[str, Any]] = []
            for task, split_graph in zip(still_trying, split_graphs):
                ctx = task["ctx"]
                split_atoms = ctx["split_atoms"]
                if _split_graph_matches_target(split_graph, task["target_sig"]):
                    split_atoms.calc = None
                    rxn = task["reaction"]
                    if task["target_side"] == "fs":
                        rxn.fs_atoms = split_atoms
                        rxn.fs_graph = split_graph
                    else:
                        rxn.is_atoms = split_atoms
                        rxn.is_graph = split_graph
                    self._last_split_meta[id(rxn)]["fs_graph_valid"] = True
                    ready_reactions.append(rxn)
                else:
                    if task["fallback_fragmented"] is None and is_adsorbate_fragmented(split_graph):
                        fb = split_atoms.copy()
                        fb.calc = None
                        task["fallback_fragmented"] = (fb, split_graph)
                    task["increment"] += 0.5
                    next_tasks.append(task)
            active_tasks = next_tasks

        # Batched multi-azimuth + surface-snapped recovery for reactions failing target graph match
        if need_azimuth_recovery:
            all_cands: list[Atoms] = []
            cand_slices: list[tuple[int, int]] = []
            for task in need_azimuth_recovery:
                cands = _generate_azimuthal_split_candidates(
                    task["ctx"],
                    self.dx + 0.5,
                    n_azimuths=self.regen_azimuths,
                    azimuth_offset_deg=30.0,
                )
                cands.extend(
                    _generate_surface_snapped_split_candidates(
                        task["ctx"],
                        self.dx + 1.0,
                        n_azimuths=self.regen_azimuths,
                        azimuth_offset_deg=15.0,
                    )
                )
                c0 = len(all_cands)
                all_cands.extend(cands)
                cand_slices.append((c0, len(all_cands)))

            cand_energies, _ = self._run_relax_batch(all_cands)
            graph_jobs = []
            for task, (c0, c1) in zip(need_azimuth_recovery, cand_slices):
                tags = task["ctx"]["atom_tags_array"]
                for idx_c in range(c0, c1):
                    graph_jobs.append((all_cands[idx_c], tags))
            cand_graphs = self._atoms_to_graphs_parallel(graph_jobs, filter=False)

            for task, (c0, c1) in zip(need_azimuth_recovery, cand_slices):
                rxn = task["reaction"]
                chosen_atoms, chosen_graph, graph_ok = self._select_best_split_candidate(
                    task["ctx"]["joined_atoms"],
                    all_cands[c0:c1],
                    cand_energies[c0:c1],
                    cand_graphs[c0:c1],
                    task["target_sig"],
                )
                if chosen_atoms is None and task["fallback_fragmented"] is not None:
                    chosen_atoms, chosen_graph = task["fallback_fragmented"]
                    graph_ok = False
                if chosen_atoms is not None:
                    if task["target_side"] == "fs":
                        rxn.fs_atoms = chosen_atoms
                        rxn.fs_graph = chosen_graph
                    else:
                        rxn.is_atoms = chosen_atoms
                        rxn.is_graph = chosen_graph
                    self._last_split_meta[id(rxn)]["fs_graph_valid"] = bool(graph_ok)
                    ready_reactions.append(rxn)
                else:
                    print(
                        f"{rxn.repr_hr}: Maximum increment reached "
                        f"({task['increment']}); displacement vector: {task['ctx']['direction']}"
                    )

        # Preserve original reaction order
        order_map = {id(rxn): idx for idx, rxn in enumerate(reactions)}
        ready_reactions.sort(key=lambda r: order_map[id(r)])
        return ready_reactions

    def _eval_reaction(self, reaction: ElementaryReaction, **kwargs) -> None:
        self._eval_reaction_batch([reaction], **kwargs)

    def _resolve_band_image_counts(
        self, is_list: list[Atoms], fs_list: list[Atoms]
    ) -> tuple[list[int], list[float]]:
        """Resolve per-band intermediate image counts and 3N path lengths."""
        n_images_per_band: list[int] = []
        path_lens: list[float] = []
        is_auto = isinstance(self.num_images, str) and self.num_images.strip().lower() == "auto"
        for is_at, fs_at in zip(is_list, fs_list):
            if is_auto:
                ni, plen = compute_auto_num_images(
                    is_at,
                    fs_at,
                    target_spacing=self.target_image_spacing,
                    min_images=self.min_images,
                    max_images=self.max_images,
                    force_odd=True,
                )
            else:
                ni = int(self.num_images)
                if ni < 1:
                    raise ValueError(f"num_images must be >= 1 or 'auto', got {self.num_images}")
                plen = float(np.linalg.norm(fs_at.get_positions() - is_at.get_positions()))
            n_images_per_band.append(ni)
            path_lens.append(plen)
        return n_images_per_band, path_lens

    @_timed_stage("interpolate")
    def _build_neb_bands(
        self,
        is_list: list[Atoms],
        fs_list: list[Atoms],
        n_images_per_band: Optional[Sequence[int]] = None,
    ) -> "ts.SimState":
        """Build batched NEB ``SimState`` supporting uniform or per-band image counts."""
        method = str(self.interpolation_method).strip().lower()
        n_bands = len(is_list)
        if n_images_per_band is None:
            counts, _ = self._resolve_band_image_counts(is_list, fs_list)
        else:
            counts = [int(v) for v in n_images_per_band]

        uniform = len(set(counts)) == 1
        if method in {"linear", "idpp"}:
            if uniform:
                initial_state = self._atoms_list_to_state(is_list, include_constraints=True)
                final_state = self._atoms_list_to_state(fs_list, include_constraints=True)
                bands = interpolate_path(initial_state, final_state, counts[0])
            else:
                all_band_atoms: list[Atoms] = []
                grp_parts: list[torch.Tensor] = []
                for b_idx, (is_at, fs_at, ni) in enumerate(zip(is_list, fs_list, counts)):
                    p0 = is_at.get_positions()
                    p1 = fs_at.get_positions()
                    for frac in np.linspace(0.0, 1.0, ni + 2):
                        frame = is_at.copy()
                        frame.set_positions((1.0 - frac) * p0 + frac * p1)
                        all_band_atoms.append(frame)
                    grp_parts.append(
                        torch.full((ni + 2,), b_idx, device=self._torch_device, dtype=torch.long)
                    )
                bands = self._atoms_list_to_state(all_band_atoms, include_constraints=True)
                bands.group_idx = torch.cat(grp_parts, dim=0)

            if method == "idpp":
                bands = interpolate_idpp_batched(
                    bands,
                    is_list,
                    counts,
                    fmax=self.idpp_fmax,
                    steps=self.idpp_steps,
                )
            return bands

        all_band_atoms = []
        grp_parts = []
        for b_idx, (is_at, fs_at, ni) in enumerate(zip(is_list, fs_list, counts)):
            imgs = [is_at.copy()] + [is_at.copy() for _ in range(ni)] + [fs_at.copy()]
            neb_interp = NEB(imgs)
            neb_interp.interpolate(
                method=self.interpolation_method, mic=True, apply_constraint=True
            )
            all_band_atoms.extend(imgs)
            grp_parts.append(
                torch.full((ni + 2,), b_idx, device=self._torch_device, dtype=torch.long)
            )

        bands = self._atoms_list_to_state(all_band_atoms, include_constraints=True)
        bands.group_idx = torch.cat(grp_parts, dim=0)
        return bands

    def _resolve_fire2_model_scaler(
        self, bands: "ts.SimState", *, n_per_band: Optional[int] = None
    ) -> Optional[float]:
        """Resolve a VRAM-safe per-chunk model scaler for ``neb_optimizer='fire2'``."""
        if self.max_memory_scaler is not None:
            return float(self.max_memory_scaler)
        if not self.autobatch or self._torch_device.type != "cuda":
            return None

        n_systems = bands.n_systems
        is_endpoint = torch.ones(n_systems, dtype=torch.bool, device=bands.device)
        if n_systems > 2:
            g = bands.group_idx
            is_endpoint[1:-1] = (g[1:-1] != g[:-2]) | (g[1:-1] != g[2:])
        movable_mask = (~is_endpoint) if self.cache_neb_endpoints else torch.ones_like(is_endpoint)
        mov_indices = torch.nonzero(movable_mask, as_tuple=False).reshape(-1)
        if int(mov_indices.numel()) <= 1:
            return None

        mov_state = bands[mov_indices]
        mov_state.group_idx = None
        if self._should_skip_small_batch_probe(mov_state.n_atoms):
            return None

        regime_key, max_g_scaler, total_sc, max_g_atoms = (
            self._compute_batch_scaler_stats(mov_state)
        )
        cached = self._lookup_cached_scaler(
            op_kind="model",
            regime_key=regime_key,
            max_group_scaler=max_g_scaler,
            total_scaler=total_sc,
        )
        if cached is not None:
            return cached

        eff_max_atoms = self._effective_max_atoms_to_try(mov_state.n_atoms)
        probe_batcher = BinningAutoBatcher(
            model=self.model,
            memory_scales_with=self.memory_scales_with,
            cutoff=self.cutoff,
            max_memory_scaler=None,
            max_atoms_to_try=eff_max_atoms,
            memory_scaling_factor=self.memory_scaling_factor,
            max_memory_padding=self.max_memory_padding,
            oom_error_message=self.oom_error_message,
        )
        probe_batcher.load_states(mov_state)
        estimated = probe_batcher.max_memory_scaler
        self.last_max_memory_scaler = estimated
        self._store_cached_scaler(
            op_kind="model",
            regime_key=regime_key,
            estimated_scaler=estimated,
            effective_max_atoms=eff_max_atoms,
            max_group_atoms=max_g_atoms,
            max_group_scaler=max_g_scaler,
        )
        return float(estimated) if estimated is not None else None

    def _compute_adsorbate_signature(self, atoms: Atoms) -> Optional[tuple]:
        """Compute adsorbate Voronoi connectivity signature if ``atom_tags`` are present."""
        if "atom_tags" not in atoms.arrays:
            return None
        tags = np.asarray(atoms.get_array("atom_tags"))
        if not np.any(tags == 1):
            return None
        try:
            g = atoms_to_graph(atoms, tags, surface_order=-1, filter=False)
            return connectivity_signature(extract_adsorbate(g))
        except Exception:
            return None

    @_timed_stage("curvature")
    def _eval_mode_curvatures_batched(
        self,
        ts_atoms_list: list[Atoms],
        mode_vectors: list[torch.Tensor],
        max_model_scaler: Optional[float],
    ) -> tuple[list[float], list[float]]:
        """Evaluate exact physical ``fmax`` and directional curvature ``C`` along ``mode_vectors``."""
        if not ts_atoms_list:
            return [], []
        n_cand = len(ts_atoms_list)
        disp_atoms: list[Atoms] = []
        for ts_at, n_hat in zip(ts_atoms_list, mode_vectors):
            at_p = ts_at.copy()
            at_p.set_positions(
                ts_at.get_positions() + self.dimer_dr * n_hat.detach().cpu().numpy()
            )
            disp_atoms.append(at_p)

        all_atoms = ts_atoms_list + disp_atoms
        state = self._atoms_list_to_state(all_atoms, include_constraints=False)
        scalers = (
            calculate_memory_scalers(
                state, memory_scales_with=self.memory_scales_with, cutoff=self.cutoff
            )
            if max_model_scaler is not None and max_model_scaler > 0
            else [1.0] * state.n_systems
        )
        _, f_all = _eval_plain_chunked(self.model, state, scalers, max_model_scaler)

        fmax_out: list[float] = []
        curv_out: list[float] = []
        na_list = [len(a) for a in ts_atoms_list]
        offsets = [0]
        for na in na_list:
            offsets.append(offsets[-1] + na)
        half_atoms = offsets[-1]

        for i, (ts_at, n_hat) in enumerate(zip(ts_atoms_list, mode_vectors)):
            a0, a1 = offsets[i], offsets[i + 1]
            f0 = f_all[a0:a1].clone()
            f1 = f_all[half_atoms + a0 : half_atoms + a1].clone()
            fixed = _extract_fixed_indices(ts_at)
            if fixed:
                f0[fixed] = 0.0
                f1[fixed] = 0.0
            fmax_out.append(float(torch.linalg.vector_norm(f0, dim=-1).max().item()))
            n_t = n_hat.to(device=f0.device, dtype=f0.dtype)
            curv_out.append(float((-((f1 - f0) * n_t).sum() / self.dimer_dr).item()))
        return fmax_out, curv_out

    @staticmethod
    def _adsorbate_mic_rmsd(ref_atoms: Atoms, cand_atoms: Atoms) -> float:
        """Compute minimum-image RMSD (A) of adsorbate atoms between two slabs."""
        ads_idx = get_adsorbate_vib_indices(ref_atoms)
        if not ads_idx:
            return 0.0
        dr = cand_atoms.get_positions()[ads_idx] - ref_atoms.get_positions()[ads_idx]
        cell = ref_atoms.cell.array
        pbc = np.asarray(ref_atoms.pbc, dtype=bool)
        if pbc.any() and abs(np.linalg.det(cell)) > 1e-12:
            inv_cell = np.linalg.inv(cell)
            frac = dr @ inv_cell
            frac[:, pbc] -= np.round(frac[:, pbc])
            dr = frac @ cell
        return float(np.sqrt(np.mean(np.sum(dr * dr, axis=1))))

    @_timed_stage("irc")
    def _verify_ts_irc_batched(
        self,
        ts_atoms_list: list[Atoms],
        mode_vectors: list[torch.Tensor],
        ts_energies: list[float],
        is_list: list[Atoms],
        fs_list: list[Atoms],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
        *,
        curvatures: Optional[list[Optional[float]]] = None,
        disps_from_neb: Optional[list[Optional[float]]] = None,
        allow_precise_retry: bool = True,
        disp_override: Optional[float] = None,
        optimizer_override: Optional[Union[str, "Optimizer"]] = None,
        max_steps_override: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Verify TS <-> IS/FS connectivity via batched two-sided unstable-mode relaxation."""
        if not ts_atoms_list:
            return []

        n_cand = len(ts_atoms_list)
        eff_disp = self.irc_disp if disp_override is None else float(disp_override)
        eff_steps = (
            self.irc_max_steps if max_steps_override is None else int(max_steps_override)
        )
        displaced_atoms: list[Atoms] = []
        for ts_at, n_hat in zip(ts_atoms_list, mode_vectors):
            n_np = n_hat.detach().cpu().numpy().copy()
            fixed = _extract_fixed_indices(ts_at)
            if fixed:
                n_np[fixed] = 0.0
            norm = float(np.linalg.norm(n_np))
            if norm > 1e-12:
                n_np = n_np / norm
            for sign in (+1.0, -1.0):
                at = ts_at.copy()
                at.set_positions(ts_at.get_positions() + sign * eff_disp * n_np)
                displaced_atoms.append(at)

        irc_fmax = self.fmax if self.irc_fmax is None else self.irc_fmax
        irc_energies, _, irc_fmaxs = self._run_relax_batch(
            displaced_atoms,
            max_steps_override=eff_steps,
            fmax_override=irc_fmax,
            optimizer_override=optimizer_override,
            return_fmax=True,
        )

        # Fallback damped FIRE relaxation for any IRC endpoints that did not converge under L-BFGS
        fallback_used = [False] * len(displaced_atoms)
        if self.irc_fire2_fallback and optimizer_override is None and self.max_steps >= 20:
            unconv_idx = [k for k, fm in enumerate(irc_fmaxs) if fm >= irc_fmax]
            if unconv_idx:
                fb_atoms = [displaced_atoms[k] for k in unconv_idx]
                fb_e, _, fb_fm = self._run_relax_batch(
                    fb_atoms,
                    max_steps_override=self.irc_fallback_max_steps,
                    fmax_override=irc_fmax,
                    optimizer_override=Optimizer.fire,
                    return_fmax=True,
                )
                for loc_i, orig_k in enumerate(unconv_idx):
                    irc_energies[orig_k] = fb_e[loc_i]
                    irc_fmaxs[orig_k] = fb_fm[loc_i]
                    fallback_used[orig_k] = True

        # Compute adsorbate connectivity signatures in parallel when atom_tags exist
        graph_jobs: list[tuple[Atoms, np.ndarray]] = []
        graph_job_indices: list[int] = []
        for idx, at in enumerate(displaced_atoms):
            if "atom_tags" in at.arrays and np.any(np.asarray(at.get_array("atom_tags")) == 1):
                graph_jobs.append((at, np.asarray(at.get_array("atom_tags"))))
                graph_job_indices.append(idx)

        disp_sigs: list[Optional[tuple]] = [None] * len(displaced_atoms)
        if graph_jobs:
            graphs = self._atoms_to_graphs_parallel(graph_jobs, filter=False)
            for idx, gr in zip(graph_job_indices, graphs):
                try:
                    disp_sigs[idx] = connectivity_signature(extract_adsorbate(gr))
                except Exception:
                    disp_sigs[idx] = None

        results: list[dict[str, Any]] = []
        for i in range(n_cand):
            idx_p = 2 * i
            idx_m = 2 * i + 1
            at_p, at_m = displaced_atoms[idx_p], displaced_atoms[idx_m]
            e_p, e_m = float(irc_energies[idx_p]), float(irc_energies[idx_m])
            e_ts = float(ts_energies[i])
            sig_p, sig_m = disp_sigs[idx_p], disp_sigs[idx_m]
            is_sig, fs_sig = is_sigs[i], fs_sigs[i]

            e_drop_ok = (e_p <= e_ts + 0.05) and (e_m <= e_ts + 0.05)
            at_is_side: Optional[Atoms] = None
            at_fs_side: Optional[Atoms] = None

            if is_sig is not None and fs_sig is not None and is_sig != fs_sig:
                if sig_p == is_sig and sig_m == fs_sig:
                    is_match, fs_match = True, True
                    e_is_side, e_fs_side = e_p, e_m
                    at_is_side, at_fs_side = at_p, at_m
                elif sig_m == is_sig and sig_p == fs_sig:
                    is_match, fs_match = True, True
                    e_is_side, e_fs_side = e_m, e_p
                    at_is_side, at_fs_side = at_m, at_p
                else:
                    is_match = is_sig in (sig_p, sig_m)
                    fs_match = fs_sig in (sig_p, sig_m)
                    e_is_side = e_p if sig_p == is_sig else (e_m if sig_m == is_sig else None)
                    e_fs_side = e_p if sig_p == fs_sig else (e_m if sig_m == fs_sig else None)
                    at_is_side = at_p if sig_p == is_sig else (at_m if sig_m == is_sig else None)
                    at_fs_side = at_p if sig_p == fs_sig else (at_m if sig_m == fs_sig else None)
                connected = bool(is_match and fs_match and e_drop_ok)
            else:
                # Geometric fallback for reactions without distinct adsorbate graph signatures
                is_at, fs_at, ts_at = is_list[i], fs_list[i], ts_atoms_list[i]
                p_is = is_at.get_positions()
                p_fs = fs_at.get_positions()
                p_ts = ts_at.get_positions()
                p_p = unwrap_fs_to_is(ts_at, at_p).get_positions()
                p_m = unwrap_fs_to_is(ts_at, at_m).get_positions()

                d_ts_is = float(np.linalg.norm(p_ts - p_is))
                d_ts_fs = float(np.linalg.norm(p_ts - p_fs))
                d_p_is = float(np.linalg.norm(p_p - p_is))
                d_p_fs = float(np.linalg.norm(p_p - p_fs))
                d_m_is = float(np.linalg.norm(p_m - p_is))
                d_m_fs = float(np.linalg.norm(p_m - p_fs))

                if (d_p_is + d_m_fs) <= (d_m_is + d_p_fs):
                    is_match = d_p_is < d_ts_is + 0.1
                    fs_match = d_m_fs < d_ts_fs + 0.1
                    e_is_side, e_fs_side = e_p, e_m
                    at_is_side, at_fs_side = at_p, at_m
                else:
                    is_match = d_m_is < d_ts_is + 0.1
                    fs_match = d_p_fs < d_ts_fs + 0.1
                    e_is_side, e_fs_side = e_m, e_p
                    at_is_side, at_fs_side = at_m, at_p
                connected = bool(is_match and fs_match and e_drop_ok)

            rmsd_is = (
                round(self._adsorbate_mic_rmsd(is_list[i], at_is_side), 4)
                if at_is_side is not None
                else None
            )
            rmsd_fs = (
                round(self._adsorbate_mic_rmsd(fs_list[i], at_fs_side), 4)
                if at_fs_side is not None
                else None
            )
            site_shifted = bool(
                (rmsd_is is not None and rmsd_is > self.irc_site_shift_tol)
                or (rmsd_fs is not None and rmsd_fs > self.irc_site_shift_tol)
            )
            irc_conv = bool((irc_fmaxs[idx_p] < irc_fmax) and (irc_fmaxs[idx_m] < irc_fmax))

            results.append(
                {
                    "irc_connected": connected,
                    "irc_is_match": bool(is_match),
                    "irc_fs_match": bool(fs_match),
                    "irc_converged": irc_conv,
                    "irc_fallback_used": bool(fallback_used[idx_p] or fallback_used[idx_m]),
                    "irc_precise_rescued": False,
                    "irc_e_is_side": round(e_is_side, 5) if e_is_side is not None else None,
                    "irc_e_fs_side": round(e_fs_side, 5) if e_fs_side is not None else None,
                    "irc_is_rmsd_A": rmsd_is,
                    "irc_fs_rmsd_A": rmsd_fs,
                    "irc_site_shifted": site_shifted,
                    "_irc_is_atoms": at_is_side.copy() if (is_match and at_is_side is not None) else None,
                    "_irc_fs_atoms": at_fs_side.copy() if (fs_match and at_fs_side is not None) else None,
                }
            )

        # Precise small-displacement damped-FIRE IRC retry for strong bond-cleavage saddles
        # where large L-BFGS steps may have overshot a shallow basin into a side channel
        if (
            allow_precise_retry
            and self.irc_precise_retry
            and self.max_steps >= 20
        ):
            retry_idx: list[int] = []
            for i, res in enumerate(results):
                if res["irc_connected"]:
                    continue
                c_i = curvatures[i] if (curvatures is not None and i < len(curvatures)) else None
                d_i = disps_from_neb[i] if (disps_from_neb is not None and i < len(disps_from_neb)) else None
                strong_curv = c_i is None or (math.isfinite(c_i) and c_i < -1.5)
                near_neb = d_i is None or (math.isfinite(d_i) and d_i < 1.2)
                if strong_curv and near_neb:
                    retry_idx.append(i)
            if retry_idx:
                precise_res = self._verify_ts_irc_batched(
                    [ts_atoms_list[i] for i in retry_idx],
                    [mode_vectors[i] for i in retry_idx],
                    [ts_energies[i] for i in retry_idx],
                    [is_list[i] for i in retry_idx],
                    [fs_list[i] for i in retry_idx],
                    [is_sigs[i] for i in retry_idx],
                    [fs_sigs[i] for i in retry_idx],
                    allow_precise_retry=False,
                    disp_override=self.irc_precise_disp,
                    optimizer_override=Optimizer.fire,
                    max_steps_override=self.irc_precise_max_steps,
                )
                for orig_i, p_res in zip(retry_idx, precise_res):
                    if p_res["irc_connected"]:
                        p_res["irc_precise_rescued"] = True
                        results[orig_i] = p_res

        return results

    def _build_mini_dimer_diag(
        self,
        triple_frames: list[tuple[Atoms, Atoms, Atoms]],
        triple_energies: list[tuple[float, float, float]],
        mode_vectors: list[torch.Tensor],
    ) -> dict[str, Any]:
        """Build a 3-image ``neb_diag`` dict suitable for ``run_batched_improved_dimer``."""
        band_pos: list[torch.Tensor] = []
        band_energies: list[torch.Tensor] = []
        band_tangents: list[torch.Tensor] = []
        band_n_atoms: list[int] = []
        band_n_images: list[int] = []
        band_masses: list[torch.Tensor] = []
        band_Z: list[torch.Tensor] = []
        band_cells: list[torch.Tensor] = []
        band_pbc: list[torch.Tensor] = []
        band_sys_scalers: list[list[float]] = []

        for (fr_prev, fr_peak, fr_next), (e0, e1, e2), n_vec in zip(
            triple_frames, triple_energies, mode_vectors
        ):
            st3 = self._atoms_list_to_state(
                [fr_prev, fr_peak, fr_next], include_constraints=False
            )
            na = len(fr_peak)
            t_all = torch.zeros_like(st3.positions)
            t_all[na : 2 * na] = n_vec.to(device=st3.device, dtype=st3.dtype)
            sc3 = calculate_memory_scalers(
                st3, memory_scales_with=self.memory_scales_with, cutoff=self.cutoff
            )
            band_pos.append(st3.positions)
            band_energies.append(
                torch.tensor([e0, e1, e2], device=st3.device, dtype=st3.dtype)
            )
            band_tangents.append(t_all)
            band_n_atoms.append(na)
            band_n_images.append(1)
            band_masses.append(st3.masses)
            band_Z.append(st3.atomic_numbers)
            band_cells.append(st3.cell)
            band_pbc.append(st3.pbc)
            band_sys_scalers.append([float(v) for v in sc3])

        return {
            "band_pos": band_pos,
            "band_energies": band_energies,
            "band_tangents": band_tangents,
            "band_n_atoms": band_n_atoms,
            "band_n_images": band_n_images,
            "band_masses": band_masses,
            "band_Z": band_Z,
            "band_cells": band_cells,
            "band_pbc": band_pbc,
            "band_sys_scalers": band_sys_scalers,
        }

    @_timed_stage("barrierless_dense", items_from="bl_indices")
    def _verify_barrierless_dense_batched(
        self,
        band_frames: list[list[Atoms]],
        band_energies: list[list[float]],
        is_list: list[Atoms],
        bl_indices: list[int],
        max_model_scaler: Optional[float],
        eff_dimer_steps: int,
    ) -> dict[int, dict[str, Any]]:
        """High-density path scan for barrierless candidates; promotes hidden peaks to Dimer."""
        if not bl_indices:
            return {}

        n_dense = self.barrierless_dense_images
        dense_atoms: list[Atoms] = []
        dense_slices: list[tuple[int, int]] = []
        dense_full_frames: dict[int, list[Atoms]] = {}

        for b in bl_indices:
            frames = band_frames[b]
            m_pts = len(frames)
            pos_stack = np.stack([fr.get_positions() for fr in frames], axis=0)
            seg_lens = [
                float(np.linalg.norm(pos_stack[k + 1] - pos_stack[k]))
                for k in range(m_pts - 1)
            ]
            cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total_len = float(cum[-1])
            s_targets = np.linspace(0.0, total_len, n_dense + 2)[1:-1]

            interp_frames: list[Atoms] = [frames[0].copy()]
            for s in s_targets:
                if total_len <= 1e-12:
                    pos_s = pos_stack[0].copy()
                else:
                    seg = int(np.searchsorted(cum, s, side="right")) - 1
                    seg = max(0, min(m_pts - 2, seg))
                    denom = max(float(cum[seg + 1] - cum[seg]), 1e-12)
                    frac = (float(s) - float(cum[seg])) / denom
                    pos_s = (1.0 - frac) * pos_stack[seg] + frac * pos_stack[seg + 1]
                fr = frames[0].copy()
                fr.set_positions(pos_s)
                interp_frames.append(fr)
            interp_frames.append(frames[-1].copy())
            dense_full_frames[b] = interp_frames

            c0 = len(dense_atoms)
            dense_atoms.extend(interp_frames[1:-1])
            dense_slices.append((c0, len(dense_atoms)))

        sp_res = self._run_static_batch(dense_atoms, attach_calculator=False)

        out: dict[int, dict[str, Any]] = {}
        promote_b: list[int] = []
        promote_triples: list[tuple[Atoms, Atoms, Atoms]] = []
        promote_energies: list[tuple[float, float, float]] = []
        promote_modes: list[torch.Tensor] = []

        for b, (c0, c1) in zip(bl_indices, dense_slices):
            e_is = float(band_energies[b][0])
            e_fs = float(band_energies[b][-1])
            e_ref = max(e_is, e_fs)
            int_e = [float(sp_res[k]["energy"]) for k in range(c0, c1)]
            peak_loc = int(np.argmax(int_e))
            peak_e = int_e[peak_loc]
            max_excess = peak_e - e_ref
            info: dict[str, Any] = {
                "barrierless_dense_checked": True,
                "barrierless_dense_max_excess_eV": round(max_excess, 5),
                "promoted_to_dimer": False,
                "dimer_res": None,
            }
            if max_excess > self.barrierless_dense_tol:
                full_f = dense_full_frames[b]
                full_e = [e_is] + int_e + [e_fs]
                pk = peak_loc + 1
                fr_prev, fr_peak, fr_next = full_f[pk - 1], full_f[pk], full_f[pk + 1]
                chord = fr_next.get_positions() - fr_prev.get_positions()
                t_vec = torch.tensor(chord, device=self._torch_device, dtype=self.dtype)
                fixed = _extract_fixed_indices(fr_peak)
                if fixed:
                    t_vec[fixed] = 0.0
                tn = float(t_vec.norm().item())
                if tn > 1e-12:
                    t_vec = t_vec / tn
                promote_b.append(b)
                promote_triples.append((fr_prev, fr_peak, fr_next))
                promote_energies.append((e_is, peak_e, e_fs))
                promote_modes.append(t_vec)
            out[b] = info

        if promote_b:
            mini_diag = self._build_mini_dimer_diag(
                promote_triples, promote_energies, promote_modes
            )
            dimer_res_map = run_batched_improved_dimer(
                mini_diag,
                self.model,
                [is_list[b] for b in promote_b],
                band_indices=list(range(len(promote_b))),
                max_steps=eff_dimer_steps,
                fmax=self.fmax,
                dR=self.dimer_dr,
                max_rot=self.dimer_max_rot,
                rot_f_tol=self.dimer_rot_f_tol,
                maxstep=self.dimer_maxstep,
                curvature_tol=self.curvature_tol,
                barrier_tol=self.barrier_tol,
                max_model_scaler=max_model_scaler,
            )
            for loc_i, orig_b in enumerate(promote_b):
                d_res = dimer_res_map.get(loc_i)
                if d_res is not None and not bool(d_res.get("is_barrierless", False)):
                    out[orig_b]["promoted_to_dimer"] = True
                    out[orig_b]["dimer_res"] = d_res

        return out

    @_timed_stage("vib_fd")
    def compute_vibrations_batched(
        self,
        atoms_list: Sequence[Atoms],
        *,
        delta: Optional[float] = None,
        indices_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> list[dict[str, Any]]:
        """Compute batched adsorbate-only finite-difference vibrations for a list of slabs.

        Displaces only adsorbate atoms (``atom_tags == 1``, or unconstrained atoms
        if absent) by ``+/- delta`` along x, y, z, evaluates all displaced
        structures in one batched ``ts.static`` pass, and diagonalizes the
        symmetrized mass-weighted Hessian.
        """
        if not atoms_list:
            return []
        eff_delta = self.vib_delta if delta is None else float(delta)
        displaced, meta = build_fd_displacements(
            atoms_list, delta=eff_delta, indices_list=indices_list
        )
        if not displaced:
            return hessian_from_fd_forces(atoms_list, [], meta)
        sp_results = self._run_static_batch(displaced, attach_calculator=False)
        return hessian_from_fd_forces(atoms_list, sp_results, meta)

    @_timed_stage("ts_pipeline")
    def _run_ts_pipeline_once(
        self,
        valid_rxns: list[ElementaryReaction],
        raw_is_list: list[Atoms],
        raw_fs_list: list[Atoms],
        frag_groups_list: list[Optional[list[list[int]]]],
        fs_graph_valid_list: list[bool],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
        *,
        regenerated: bool = False,
        hungarian_mode: str = "fragment_constrained",
    ) -> list[dict[str, Any]]:
        """Run full TS search + curvature + IRC validation pipeline for a batch of reactions."""
        n_bands = len(valid_rxns)
        is_list: list[Atoms] = []
        fs_list: list[Atoms] = []
        hung_savings: list[float] = []

        for is_raw, fs_raw, frags in zip(raw_is_list, raw_fs_list, frag_groups_list):
            is_copy = is_raw.copy()
            if self.hungarian_matching:
                fs_matched, sav = match_identical_adsorbate_atoms(
                    is_copy, fs_raw, fragment_groups=frags
                )
            else:
                fs_matched, sav = fs_raw.copy(), 0.0
            fs_unwrapped = unwrap_fs_to_is(is_copy, fs_matched)
            fs_aligned = _align_fixed_atoms_mic(is_copy, fs_unwrapped)
            is_list.append(is_copy)
            fs_list.append(fs_aligned)
            hung_savings.append(sav)

        n_images_per_band, path_lens = self._resolve_band_image_counts(is_list, fs_list)
        n_per_band_list = [ni + 2 for ni in n_images_per_band]

        neb_opt = self._resolve_neb_optimizer()
        ts_method = str(self.ts_method).strip().lower().replace("-", "_")

        # Legacy TorchSim ts.optimize requires uniform n_images across a batch
        if neb_opt != "fire2" and ts_method == "ci_neb" and len(set(n_images_per_band)) > 1:
            max_ni = max(n_images_per_band)
            n_images_per_band = [max_ni] * n_bands
            n_per_band_list = [max_ni + 2] * n_bands

        bands = self._build_neb_bands(is_list, fs_list, n_images_per_band=n_images_per_band)

        ep_energies: Optional[torch.Tensor] = None
        if self.cache_neb_endpoints:
            ep_results = self._run_static_batch(is_list + fs_list, attach_calculator=False)
            ep_energies = torch.zeros(
                bands.n_systems, device=self._torch_device, dtype=self.dtype
            )
            s_cursor = 0
            for b in range(n_bands):
                n_pb = n_per_band_list[b]
                ep_energies[s_cursor] = float(ep_results[b]["energy"])
                ep_energies[s_cursor + n_pb - 1] = float(ep_results[n_bands + b]["energy"])
                s_cursor += n_pb
            bands._system_extras[_CachedEndpointNEBModel.ENDPOINT_EXTRA_KEY] = ep_energies

        same_opt = neb_opt == self._resolve_ts_optimizer()
        neb_init_kw = (
            self.neb_init_kwargs
            if self.neb_init_kwargs is not None
            else (self.init_kwargs if same_opt else {})
        )
        neb_opt_kw = (
            self.neb_optimizer_kwargs
            if self.neb_optimizer_kwargs is not None
            else (self.optimizer_kwargs if same_opt else {})
        )

        # Effective step caps (honoring tiny max_steps in unit tests while preserving full 60/150 in production)
        eff_neb_steps = self.neb_max_steps if self.neb_max_steps is not None else self.max_steps
        eff_reg_steps = (
            min(self.regular_neb_max_steps, self.max_steps)
            if self.max_steps < 20
            else self.regular_neb_max_steps
        )
        eff_dimer_steps = (
            min(self.dimer_max_steps, self.max_steps)
            if self.max_steps < 20
            else self.dimer_max_steps
        )

        band_frames: list[list[Atoms]] = []
        band_energies: list[list[float]] = []
        ts_atoms_list: list[Atoms] = []
        ts_energies_list: list[float] = []
        mode_vectors: list[torch.Tensor] = []
        is_barrierless_list: list[bool] = []
        converged_list: list[bool] = []
        fmax_list: list[float] = []
        curv_list: list[Optional[float]] = []
        align_list: list[Optional[float]] = []
        disp_list: list[Optional[float]] = []
        used_method_list: list[str] = []

        if ts_method in {"neb_dimer", "hybrid"} or neb_opt == "fire2":
            fire2_kw = dict(neb_opt_kw)
            two_stage_reg = fire2_kw.pop("two_stage_regular_fmax", None)
            fixed_climber = bool(fire2_kw.pop("fixed_climber", two_stage_reg is not None))
            fire2_kw.setdefault("maxstep", self.neb_maxstep)
            model_scaler = self._resolve_fire2_model_scaler(bands)

            stage1_climb = False if ts_method == "neb_dimer" else self.climb
            stage1_steps = eff_reg_steps if ts_method == "neb_dimer" else eff_neb_steps

            with self._stage("neb", n_items=n_bands):
                neb_diag = run_fire2_neb(
                    bands,
                    self.model,
                    is_list,
                    n_images=n_images_per_band,
                    spring_constant=self.k,
                    climb=stage1_climb,
                    fmax=self.fmax,
                    max_steps=stage1_steps,
                    endpoint_energies=ep_energies,
                    cache_endpoints=self.cache_neb_endpoints,
                    max_model_scaler=model_scaler,
                    memory_scales_with=self.memory_scales_with,
                    cutoff=self.cutoff,
                    var_spring_range=self.var_spring_range,
                    barrierless_guard=self.barrierless_guard,
                    two_stage_regular_fmax=two_stage_reg if stage1_climb else None,
                    fixed_climber=fixed_climber if stage1_climb else False,
                    fire2_kwargs=fire2_kw,
                    return_diagnostics=True,
                )

            dimer_out: dict[int, dict[str, Any]] = {}
            if ts_method == "neb_dimer":
                with self._stage("dimer"):
                    dimer_out = run_batched_improved_dimer(
                        neb_diag,
                        self.model,
                        is_list,
                        band_indices=list(range(n_bands)),
                        max_steps=eff_dimer_steps,
                        fmax=self.fmax,
                        dR=self.dimer_dr,
                        max_rot=self.dimer_max_rot,
                        rot_f_tol=self.dimer_rot_f_tol,
                        maxstep=self.dimer_maxstep,
                        curvature_tol=self.curvature_tol,
                        barrier_tol=self.barrier_tol,
                        max_model_scaler=model_scaler,
                    )
            elif ts_method == "hybrid":
                unconv_bar = [
                    b
                    for b in range(n_bands)
                    if (not neb_diag["converged"][b]) and neb_diag["has_barrier"][b]
                ]
                if unconv_bar:
                    with self._stage("dimer"):
                        dimer_out = run_batched_improved_dimer(
                            neb_diag,
                            self.model,
                            is_list,
                            band_indices=unconv_bar,
                            max_steps=eff_dimer_steps,
                            fmax=self.fmax,
                            dR=self.dimer_dr,
                            max_rot=self.dimer_max_rot,
                            rot_f_tol=self.dimer_rot_f_tol,
                            maxstep=self.dimer_maxstep,
                            curvature_tol=self.curvature_tol,
                            barrier_tol=self.barrier_tol,
                            max_model_scaler=model_scaler,
                        )

            # Unpack bands & combine Dimer results
            need_curv_idx: list[int] = []
            for b in range(n_bands):
                template = is_list[b]
                na = len(template)
                n_pb = n_per_band_list[b]
                pos_b = neb_diag["band_pos"][b].detach().cpu().numpy().reshape(n_pb, na, 3)
                e_b = [float(x) for x in neb_diag["band_energies"][b].detach().cpu().tolist()]
                frames_b: list[Atoms] = []
                for m in range(n_pb):
                    fr = template.copy()
                    fr.set_positions(pos_b[m])
                    fr.calc = None
                    frames_b.append(fr)

                e_ref = max(e_b[0], e_b[-1])
                peak_loc = int(np.argmax(e_b[1:-1])) + 1
                if b in dimer_out:
                    d_res = dimer_out[b]
                    is_bl = bool(d_res["is_barrierless"])
                    if not is_bl:
                        ts_pos_np = d_res["ts_positions"].detach().cpu().numpy()
                        ts_frame = template.copy()
                        ts_frame.set_positions(ts_pos_np)
                        ts_frame.calc = None
                        frames_b[d_res["peak_img_idx"]] = ts_frame.copy()
                        e_b[d_res["peak_img_idx"]] = float(d_res["ts_energy"])
                        ts_e = float(d_res["ts_energy"])
                    else:
                        ts_frame = frames_b[0 if e_b[0] >= e_b[-1] else -1].copy()
                        ts_e = e_ref

                    band_frames.append(frames_b)
                    band_energies.append(e_b)
                    ts_atoms_list.append(ts_frame)
                    ts_energies_list.append(ts_e)
                    mode_vectors.append(d_res["mode_vector"])
                    is_barrierless_list.append(is_bl)
                    converged_list.append(bool(d_res["converged"]))
                    fmax_list.append(float(d_res["final_fmax"]))
                    curv_list.append(d_res["curvature"])
                    align_list.append(float(d_res["mode_alignment"]))
                    disp_list.append(float(d_res["disp_from_neb_A"]))
                    used_method_list.append(ts_method)
                else:
                    is_bl = (not neb_diag["has_barrier"][b]) or (e_b[peak_loc] <= e_ref + self.barrier_tol)
                    if is_bl:
                        ts_frame = frames_b[0 if e_b[0] >= e_b[-1] else -1].copy()
                        ts_e = e_ref
                    else:
                        ts_frame = frames_b[peak_loc].copy()
                        ts_e = float(e_b[peak_loc])
                    t_vec = neb_diag["band_tangents"][b][peak_loc * na : (peak_loc + 1) * na].detach().clone()
                    fixed = _extract_fixed_indices(template)
                    if fixed:
                        t_vec[fixed] = 0.0
                    tn = float(t_vec.norm().item())
                    if tn > 1e-12:
                        t_vec = t_vec / tn
                    band_frames.append(frames_b)
                    band_energies.append(e_b)
                    ts_atoms_list.append(ts_frame)
                    ts_energies_list.append(ts_e)
                    mode_vectors.append(t_vec)
                    is_barrierless_list.append(is_bl)
                    converged_list.append(bool(neb_diag["converged"][b]) or is_bl)
                    fmax_list.append(0.0 if is_bl else float(neb_diag["final_fmax"][b]))
                    curv_list.append(None)
                    align_list.append(1.0)
                    disp_list.append(0.0)
                    used_method_list.append("ci_neb")
                    if not is_bl:
                        need_curv_idx.append(b)

            if need_curv_idx:
                _, curvs = self._eval_mode_curvatures_batched(
                    [ts_atoms_list[b] for b in need_curv_idx],
                    [mode_vectors[b] for b in need_curv_idx],
                    model_scaler,
                )
                for b, c_val in zip(need_curv_idx, curvs):
                    curv_list[b] = c_val
        else:
            # Legacy TorchSim ts.optimize NEB path (e.g. explicit neb_optimizer="fire", ts_method="ci_neb")
            n_img_unif = n_images_per_band[0]
            n_pb_unif = n_img_unif + 2
            eff_swaps = max(1, min(self.neb_steps_between_swaps, eff_neb_steps))
            total_band_atoms = sum(len(a) for a in is_list) * n_pb_unif

            if self.cache_neb_endpoints:
                neb_model: ModelInterface = _CachedEndpointNEBModel(
                    self.model, spring_constant=self.k, climb=self.climb
                )
                neb_op_kind: Any = ("neb_cached", n_img_unif)
            else:
                neb_model = _NEBModel(
                    self.model, spring_constant=self.k, climb=self.climb
                )
                neb_op_kind = ("neb_std", n_img_unif)

            eff_max_atoms = self._effective_max_atoms_to_try(total_band_atoms)
            use_cache = (
                self.max_memory_scaler is None
                and self.autobatch
                and n_bands > 1
                and self._torch_device.type == "cuda"
                and not self._should_skip_small_batch_probe(total_band_atoms)
            )
            cached_scaler: Optional[float] = None
            regime_key = 0
            max_g_scaler = 0.0
            max_g_atoms = 0
            if use_cache:
                regime_key, max_g_scaler, total_sc, max_g_atoms = (
                    self._compute_batch_scaler_stats(bands, group_size=n_pb_unif)
                )
                cached_scaler = self._lookup_cached_scaler(
                    op_kind=neb_op_kind,
                    regime_key=regime_key,
                    max_group_scaler=max_g_scaler,
                    total_scaler=total_sc,
                    neb_num_images=n_img_unif if self.cache_neb_endpoints else None,
                )

            batcher = self._make_optimize_autobatcher(
                n_bands,
                model=neb_model,
                scaler_override=cached_scaler,
                total_atoms=total_band_atoms,
            )
            final_bands = ts.optimize(
                bands,
                neb_model,
                optimizer=neb_opt,
                convergence_fn=generate_force_convergence_fn(self.fmax),
                max_steps=eff_neb_steps,
                steps_between_swaps=eff_swaps,
                autobatcher=batcher,
                pbar=self.pbar,
                init_kwargs=neb_init_kw or None,
                **neb_opt_kw,
            )
            if isinstance(batcher, InFlightAutoBatcher):
                self.last_max_memory_scaler = batcher.max_memory_scaler
                if use_cache and cached_scaler is None:
                    self._store_cached_scaler(
                        op_kind=neb_op_kind,
                        regime_key=regime_key,
                        estimated_scaler=batcher.max_memory_scaler,
                        effective_max_atoms=eff_max_atoms,
                        max_group_atoms=max_g_atoms,
                        max_group_scaler=max_g_scaler,
                    )

            positions_np = final_bands.positions.detach().cpu().numpy()
            energies_np = final_bands.energy.detach().cpu().numpy().reshape(-1)
            atom_offset = 0
            sys_offset = 0
            need_curv_idx = []
            for b in range(n_bands):
                template = is_list[b]
                na = len(template)
                frames_b = []
                e_b = []
                for _ in range(n_pb_unif):
                    fr = template.copy()
                    fr.set_positions(positions_np[atom_offset : atom_offset + na])
                    fr.calc = None
                    frames_b.append(fr)
                    e_b.append(float(energies_np[sys_offset]))
                    atom_offset += na
                    sys_offset += 1
                e_ref = max(e_b[0], e_b[-1])
                peak_loc = int(np.argmax(e_b[1:-1])) + 1
                is_bl = e_b[peak_loc] <= e_ref + self.barrier_tol
                ts_frame = frames_b[0 if e_b[0] >= e_b[-1] else -1].copy() if is_bl else frames_b[peak_loc].copy()
                ts_e = e_ref if is_bl else float(e_b[peak_loc])
                chord = frames_b[peak_loc + 1].get_positions() - frames_b[peak_loc - 1].get_positions()
                t_vec = torch.tensor(chord, device=self._torch_device, dtype=self.dtype)
                fixed = _extract_fixed_indices(template)
                if fixed:
                    t_vec[fixed] = 0.0
                tn = float(t_vec.norm().item())
                if tn > 1e-12:
                    t_vec = t_vec / tn
                band_frames.append(frames_b)
                band_energies.append(e_b)
                ts_atoms_list.append(ts_frame)
                ts_energies_list.append(ts_e)
                mode_vectors.append(t_vec)
                is_barrierless_list.append(is_bl)
                converged_list.append(is_bl)
                fmax_list.append(0.0 if is_bl else float("inf"))
                curv_list.append(None)
                align_list.append(1.0)
                disp_list.append(0.0)
                used_method_list.append("ci_neb")
                if not is_bl:
                    need_curv_idx.append(b)

            if need_curv_idx:
                fmaxs_m, curvs_m = self._eval_mode_curvatures_batched(
                    [ts_atoms_list[b] for b in need_curv_idx],
                    [mode_vectors[b] for b in need_curv_idx],
                    self.max_memory_scaler,
                )
                for b, fm_v, c_v in zip(need_curv_idx, fmaxs_m, curvs_m):
                    fmax_list[b] = fm_v
                    converged_list[b] = fm_v < self.fmax
                    curv_list[b] = c_v

        # High-density path check for barrierless candidates (detects hidden inter-image barriers)
        bl_dense_map: dict[int, dict[str, Any]] = {}
        if self.verify_barrierless_dense:
            bl_indices = [b for b in range(n_bands) if is_barrierless_list[b]]
            if bl_indices:
                eff_scaler_bl = (
                    self.max_memory_scaler
                    if self.max_memory_scaler is not None
                    else self.last_max_memory_scaler
                )
                bl_dense_map = self._verify_barrierless_dense_batched(
                    band_frames,
                    band_energies,
                    is_list,
                    bl_indices,
                    eff_scaler_bl,
                    eff_dimer_steps,
                )
                for b, bl_info in bl_dense_map.items():
                    if bl_info.get("promoted_to_dimer") and bl_info.get("dimer_res") is not None:
                        d_res = bl_info["dimer_res"]
                        template = is_list[b]
                        ts_frame = template.copy()
                        ts_frame.set_positions(
                            d_res["ts_positions"].detach().cpu().numpy()
                        )
                        ts_frame.calc = None
                        ts_atoms_list[b] = ts_frame
                        ts_energies_list[b] = float(d_res["ts_energy"])
                        mode_vectors[b] = d_res["mode_vector"]
                        is_barrierless_list[b] = False
                        converged_list[b] = bool(d_res["converged"])
                        fmax_list[b] = float(d_res["final_fmax"])
                        curv_list[b] = d_res["curvature"]
                        align_list[b] = float(d_res["mode_alignment"])
                        disp_list[b] = float(d_res["disp_from_neb_A"])
                        used_method_list[b] = "neb_dimer"

        # Batched two-sided IRC connection verification for all barrier-bearing bands
        irc_map: dict[int, dict[str, Any]] = {}
        if self.verify_irc:
            irc_indices = [b for b in range(n_bands) if not is_barrierless_list[b]]
            if irc_indices:
                irc_res = self._verify_ts_irc_batched(
                    [ts_atoms_list[b] for b in irc_indices],
                    [mode_vectors[b] for b in irc_indices],
                    [ts_energies_list[b] for b in irc_indices],
                    [is_list[b] for b in irc_indices],
                    [fs_list[b] for b in irc_indices],
                    [is_sigs[b] for b in irc_indices],
                    [fs_sigs[b] for b in irc_indices],
                    curvatures=[curv_list[b] for b in irc_indices],
                    disps_from_neb=[disp_list[b] for b in irc_indices],
                )
                for b, r_irc in zip(irc_indices, irc_res):
                    irc_map[b] = r_irc

        outputs: list[dict[str, Any]] = []
        for b in range(n_bands):
            is_bl = is_barrierless_list[b]
            fs_ok = bool(fs_graph_valid_list[b])
            fm_val = float(fmax_list[b])
            c_val = curv_list[b]
            irc_info = irc_map.get(b, {})
            irc_conn = irc_info.get("irc_connected") if not is_bl else None
            bl_info = bl_dense_map.get(b, {})

            reasons: list[str] = []
            if not fs_ok:
                reasons.append("fs_graph_mismatch")

            if is_bl:
                if fs_ok:
                    status = "barrierless_candidate"
                    is_verified = True
                else:
                    status = "unverified"
                    is_verified = False
            else:
                if not converged_list[b] or not math.isfinite(fm_val) or fm_val >= self.fmax:
                    reasons.append("force_not_converged")
                if c_val is None or not math.isfinite(c_val) or c_val >= -self.curvature_tol:
                    reasons.append("curvature_not_negative")
                if self.verify_irc and not bool(irc_conn):
                    reasons.append("irc_not_connected")
                if not reasons:
                    status = "verified"
                    is_verified = True
                elif (not math.isfinite(fm_val)) or fm_val > 10.0:
                    status = "failed"
                    is_verified = False
                else:
                    status = "unverified"
                    is_verified = False

            val_dict = {
                "status": status,
                "is_verified": is_verified,
                "method": used_method_list[b],
                "converged": bool(converged_list[b]),
                "fmax": round(fm_val, 5) if math.isfinite(fm_val) else None,
                "curvature": round(float(c_val), 5) if (c_val is not None and math.isfinite(c_val)) else None,
                "mode_alignment": round(float(align_list[b]), 4) if align_list[b] is not None else None,
                "disp_from_neb_A": round(float(disp_list[b]), 4) if disp_list[b] is not None else None,
                "irc_connected": irc_conn,
                "irc_is_match": irc_info.get("irc_is_match"),
                "irc_fs_match": irc_info.get("irc_fs_match"),
                "irc_converged": irc_info.get("irc_converged"),
                "irc_fallback_used": irc_info.get("irc_fallback_used"),
                "irc_precise_rescued": irc_info.get("irc_precise_rescued"),
                "irc_e_is_side": irc_info.get("irc_e_is_side"),
                "irc_e_fs_side": irc_info.get("irc_e_fs_side"),
                "irc_is_rmsd_A": irc_info.get("irc_is_rmsd_A"),
                "irc_fs_rmsd_A": irc_info.get("irc_fs_rmsd_A"),
                "irc_site_shifted": irc_info.get("irc_site_shifted"),
                "barrierless_dense_checked": bl_info.get("barrierless_dense_checked"),
                "barrierless_dense_max_excess_eV": bl_info.get("barrierless_dense_max_excess_eV"),
                "barrierless_dense_promoted": bl_info.get("promoted_to_dimer"),
                "fs_graph_valid": fs_ok,
                "n_images": int(n_images_per_band[b]),
                "path_len_3N_A": round(float(path_lens[b]), 4),
                "hungarian_saving_A": round(float(hung_savings[b]), 4),
                "hungarian_mode": hungarian_mode if self.hungarian_matching else "disabled",
                "regenerated": bool(regenerated),
                "failure_reasons": reasons,
            }
            outputs.append(
                {
                    "is_atoms": is_list[b],
                    "fs_atoms": fs_list[b],
                    "neb_images": band_frames[b],
                    "neb_energies": band_energies[b],
                    "ts_atoms": ts_atoms_list[b],
                    "ts_energy": ts_energies_list[b],
                    "mode_vector": mode_vectors[b],
                    "ts_validation": val_dict,
                    "_irc_is_atoms": irc_info.get("_irc_is_atoms"),
                    "_irc_fs_atoms": irc_info.get("_irc_fs_atoms"),
                }
            )
        return outputs

    @_timed_stage("v2_kick", items_from="tight_indices")
    def _run_v2_kick_round_batched(
        self,
        results: list[dict[str, Any]],
        vib_map: dict[tuple[int, str], dict[str, Any]],
        tight_indices: list[int],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
        *,
        kick_disp: float,
        include_zero_kick: bool = True,
        stage_tag: int = 1,
    ) -> None:
        """Run one batched +/-v2 Hessian kick + L-BFGS Improved Dimer + vib + IRC round."""
        if not tight_indices:
            return

        eff_tight_fmax = min(self.vib_tighten_fmax, self.fmax)
        cand_orig_b: list[int] = []
        cand_kick_vals: list[float] = []
        triples: list[tuple[Atoms, Atoms, Atoms]] = []
        tri_e: list[tuple[float, float, float]] = []
        tri_modes: list[torch.Tensor] = []

        for b in tight_indices:
            ts_base = results[b]["ts_atoms"]
            na = len(ts_base)
            v_ts = vib_map[(b, "ts")]
            sel = v_ts.get("indices", [])
            imag_modes = v_ts.get("imag_modes_cart", [])
            fixed = _extract_fixed_indices(ts_base)

            if len(imag_modes) >= 1 and len(sel) == len(imag_modes[0]):
                v1_full = np.zeros((na, 3), dtype=np.float64)
                v1_full[sel] = imag_modes[0]
                if fixed:
                    v1_full[fixed] = 0.0
                n1 = float(np.linalg.norm(v1_full))
                if n1 > 1e-12:
                    v1_full /= n1
                mode_t = torch.tensor(
                    v1_full, device=self._torch_device, dtype=self.dtype
                )
            else:
                mode_t = results[b]["mode_vector"]

            kicks: list[tuple[float, Optional[np.ndarray]]] = (
                [(0.0, None)] if include_zero_kick else []
            )
            if (
                kick_disp > 0.0
                and len(imag_modes) >= 2
                and len(sel) == len(imag_modes[1])
            ):
                v2_full = np.zeros((na, 3), dtype=np.float64)
                v2_full[sel] = imag_modes[1]
                if fixed:
                    v2_full[fixed] = 0.0
                n2 = float(np.linalg.norm(v2_full))
                if n2 > 1e-12:
                    v2_full /= n2
                    kicks.append((+float(kick_disp), v2_full))
                    kicks.append((-float(kick_disp), v2_full))

            if not kicks:
                continue

            e_is_b = float(results[b]["neb_energies"][0])
            e_fs_b = float(results[b]["neb_energies"][-1])
            e_ts_b = float(results[b]["ts_energy"])
            e_peak_guard = max(e_ts_b, max(e_is_b, e_fs_b) + 1.0)
            for kick_mag, v2_vec in kicks:
                ts_start = ts_base.copy()
                if v2_vec is not None and kick_mag != 0.0:
                    ts_start.set_positions(ts_base.get_positions() + kick_mag * v2_vec)
                cand_orig_b.append(b)
                cand_kick_vals.append(kick_mag)
                triples.append((results[b]["is_atoms"], ts_start, results[b]["fs_atoms"]))
                tri_e.append((e_is_b, e_peak_guard, e_fs_b))
                tri_modes.append(mode_t)

        if not cand_orig_b:
            return

        mini_diag = self._build_mini_dimer_diag(triples, tri_e, tri_modes)
        eff_scaler = (
            self.max_memory_scaler
            if self.max_memory_scaler is not None
            else self.last_max_memory_scaler
        )
        tight_dimer = run_batched_improved_dimer(
            mini_diag,
            self.model,
            [results[b]["is_atoms"] for b in cand_orig_b],
            band_indices=list(range(len(cand_orig_b))),
            translation_method="lbfgs",
            max_steps=self.vib_tighten_max_steps,
            fmax=eff_tight_fmax,
            dR=self.dimer_dr,
            max_rot=self.dimer_max_rot,
            rot_f_tol=self.dimer_rot_f_tol,
            maxstep=self.dimer_maxstep,
            curvature_tol=self.curvature_tol,
            barrier_tol=self.barrier_tol,
            max_model_scaler=eff_scaler,
        )

        cand_b: list[int] = []
        cand_kicks: list[float] = []
        cand_ts_atoms: list[Atoms] = []
        cand_modes: list[torch.Tensor] = []
        cand_e: list[float] = []
        cand_dres: list[dict[str, Any]] = []
        for loc_i, (orig_b, kmag) in enumerate(zip(cand_orig_b, cand_kick_vals)):
            d_res = tight_dimer.get(loc_i)
            if d_res is None or bool(d_res.get("is_barrierless", False)):
                continue
            fm_new = float(d_res["final_fmax"])
            c_new = d_res["curvature"]
            if (
                math.isfinite(fm_new)
                and fm_new < self.fmax
                and c_new is not None
                and c_new < -self.curvature_tol
            ):
                ts_new = results[orig_b]["is_atoms"].copy()
                ts_new.set_positions(d_res["ts_positions"].detach().cpu().numpy())
                ts_new.calc = None
                cand_b.append(orig_b)
                cand_kicks.append(kmag)
                cand_ts_atoms.append(ts_new)
                cand_modes.append(d_res["mode_vector"])
                cand_e.append(float(d_res["ts_energy"]))
                cand_dres.append(d_res)

        if not cand_b:
            return

        new_vibs = self.compute_vibrations_batched(cand_ts_atoms, delta=self.vib_delta)
        irc_new_list = (
            self._verify_ts_irc_batched(
                cand_ts_atoms,
                cand_modes,
                cand_e,
                [results[b]["is_atoms"] for b in cand_b],
                [results[b]["fs_atoms"] for b in cand_b],
                [is_sigs[b] for b in cand_b],
                [fs_sigs[b] for b in cand_b],
                curvatures=[d["curvature"] for d in cand_dres],
                disps_from_neb=[0.0 for _ in cand_b],
            )
            if self.verify_irc
            else [{"irc_connected": True} for _ in cand_b]
        )

        best_per_b: dict[int, tuple[tuple, dict[str, Any]]] = {}
        for orig_b, kmag, ts_new, mode_new, e_new, d_res, v_new, irc_new in zip(
            cand_b,
            cand_kicks,
            cand_ts_atoms,
            cand_modes,
            cand_e,
            cand_dres,
            new_vibs,
            irc_new_list,
        ):
            if self.verify_irc and not bool(irc_new.get("irc_connected")):
                continue
            new_freqs = np.sort(np.asarray(v_new["freqs_cm1"], dtype=np.float64))
            new_sig = int(np.sum(new_freqs < -abs(self.vib_imag_tol_cm1)))
            if new_sig == 0:
                continue
            is_1st = bool(
                len(new_freqs) >= 1
                and new_freqs[0] < -abs(self.vib_imag_tol_cm1)
                and new_sig == 1
            )
            new_i2 = (
                abs(float(new_freqs[1]))
                if len(new_freqs) >= 2 and new_freqs[1] < 0
                else 0.0
            )
            e_is_ref = float(results[orig_b]["neb_energies"][0])
            e_fs_ref = float(results[orig_b]["neb_energies"][-1])
            above_ep = e_new > max(e_is_ref, e_fs_ref)
            tier = (0 if above_ep else 2) + (0 if is_1st else 1)
            rank_key = (tier, new_sig, 0.0 if is_1st else round(new_i2, 1), e_new)
            if orig_b not in best_per_b or rank_key < best_per_b[orig_b][0]:
                best_per_b[orig_b] = (
                    rank_key,
                    {
                        "kmag": kmag,
                        "ts_new": ts_new,
                        "mode_new": mode_new,
                        "e_new": e_new,
                        "d_res": d_res,
                        "v_new": v_new,
                        "irc_new": irc_new,
                        "new_sig": new_sig,
                        "new_i2": new_i2,
                        "is_1st": is_1st,
                    },
                )

        for orig_b, (_, best) in best_per_b.items():
            old_freqs = np.sort(
                np.asarray(vib_map[(orig_b, "ts")]["freqs_cm1"], dtype=np.float64)
            )
            old_sig = int(np.sum(old_freqs < -abs(self.vib_imag_tol_cm1)))
            old_i2 = (
                abs(float(old_freqs[1]))
                if len(old_freqs) >= 2 and old_freqs[1] < 0
                else 0.0
            )
            improved = (
                best["is_1st"]
                or best["new_sig"] < old_sig
                or (best["new_sig"] == old_sig and best["new_i2"] < old_i2 - 1.0)
            )
            if improved:
                results[orig_b]["ts_atoms"] = best["ts_new"]
                results[orig_b]["ts_energy"] = best["e_new"]
                results[orig_b]["mode_vector"] = best["mode_new"]
                neb_e = results[orig_b].get("neb_energies")
                neb_imgs = results[orig_b].get("neb_images")
                if neb_e is not None and len(neb_e) >= 3:
                    pk = int(np.argmax(neb_e[1:-1])) + 1
                    neb_e[pk] = best["e_new"]
                    if neb_imgs is not None and len(neb_imgs) == len(neb_e):
                        neb_imgs[pk] = best["ts_new"].copy()
                vib_map[(orig_b, "ts")] = best["v_new"]
                val = results[orig_b]["ts_validation"]
                val["fmax"] = round(float(best["d_res"]["final_fmax"]), 5)
                val["curvature"] = round(float(best["d_res"]["curvature"]), 5)
                val["vib_tightened"] = True
                if best["kmag"] != 0.0:
                    val["vib_kick_rescued"] = True
                    val["vib_kick_stage"] = int(stage_tag)
                if self.verify_irc:
                    irc_new = best["irc_new"]
                    val["irc_connected"] = irc_new.get("irc_connected")
                    val["irc_converged"] = irc_new.get("irc_converged")
                    val["irc_is_rmsd_A"] = irc_new.get("irc_is_rmsd_A")
                    val["irc_fs_rmsd_A"] = irc_new.get("irc_fs_rmsd_A")
                    val["irc_site_shifted"] = irc_new.get("irc_site_shifted")
                    if irc_new.get("irc_precise_rescued"):
                        val["irc_precise_rescued"] = True

    @_timed_stage("vib_thermo")
    def _attach_vibrations_and_thermo_batched(
        self,
        results: list[dict[str, Any]],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
        valid_rxns: Optional[list[ElementaryReaction]] = None,
    ) -> None:
        """Run batched adsorbate vibrations, multi-stage TS rescue, and populate ``thermo``."""
        n_bands = len(results)
        if n_bands == 0:
            return

        do_vib = self.compute_vibrations and (self.vib_states != "none")
        vib_rxn_indices = (
            [
                b
                for b, res in enumerate(results)
                if res["ts_validation"]["is_verified"] or self.vib_include_unverified
            ]
            if do_vib
            else []
        )

        # Collect (band_idx, role) -> vib result
        vib_map: dict[tuple[int, str], dict[str, Any]] = {}
        if vib_rxn_indices:
            vib_atoms: list[Atoms] = []
            vib_keys: list[tuple[int, str]] = []
            for b in vib_rxn_indices:
                res = results[b]
                is_bl = res["ts_validation"]["status"] == "barrierless_candidate"
                if self.vib_states == "all":
                    vib_atoms.append(res["is_atoms"])
                    vib_keys.append((b, "is"))
                    vib_atoms.append(res["fs_atoms"])
                    vib_keys.append((b, "fs"))
                if not is_bl:
                    vib_atoms.append(res["ts_atoms"])
                    vib_keys.append((b, "ts"))

            if vib_atoms:
                vib_out = self.compute_vibrations_batched(vib_atoms, delta=self.vib_delta)
                for key, vres in zip(vib_keys, vib_out):
                    vib_map[key] = vres

            # Sub-step 6a: rescue slab-only saddles (0 adsorbate imaginary modes) via bond-stretch scan
            if self.bond_scan_fallback and self.max_steps >= 20 and valid_rxns is not None:
                no_ads_imag_indices: list[int] = []
                for b in vib_rxn_indices:
                    res = results[b]
                    val = res["ts_validation"]
                    if val["status"] == "barrierless_candidate" or not val["is_verified"]:
                        continue
                    v_ts = vib_map.get((b, "ts"))
                    if v_ts is None:
                        continue
                    freqs = np.sort(np.asarray(v_ts["freqs_cm1"], dtype=np.float64))
                    sig_imag = freqs[freqs < -abs(self.vib_imag_tol_cm1)]
                    if len(sig_imag) == 0 and id(valid_rxns[b]) in self._last_split_meta:
                        no_ads_imag_indices.append(b)
                if no_ads_imag_indices:
                    scan_cands = self._run_bond_scan_fallback_batched(
                        results,
                        valid_rxns,
                        no_ads_imag_indices,
                        is_sigs,
                        fs_sigs,
                        return_candidates_only=True,
                    )
                    if scan_cands:
                        cand_bs = list(scan_cands.keys())
                        cand_vibs = self.compute_vibrations_batched(
                            [scan_cands[b]["ts_atoms"] for b in cand_bs],
                            delta=self.vib_delta,
                        )
                        for b, v_new in zip(cand_bs, cand_vibs):
                            nf = np.sort(np.asarray(v_new["freqs_cm1"], dtype=np.float64))
                            if int(np.sum(nf < -abs(self.vib_imag_tol_cm1))) >= 1:
                                results[b] = scan_cands[b]
                                vib_map[(b, "ts")] = v_new

            # Sub-step 6b: 2-stage +/-v2 Hessian kick + L-BFGS Improved Dimer for 2nd-order saddles
            if self.vib_tighten_saddle and self.max_steps >= 20:
                def _collect_higher_order() -> list[int]:
                    out_idx: list[int] = []
                    for b in vib_rxn_indices:
                        res = results[b]
                        val = res["ts_validation"]
                        if val["status"] == "barrierless_candidate" or not val["is_verified"]:
                            continue
                        v_ts = vib_map.get((b, "ts"))
                        if v_ts is None:
                            continue
                        freqs = np.sort(np.asarray(v_ts["freqs_cm1"], dtype=np.float64))
                        sig_imag = freqs[freqs < -abs(self.vib_imag_tol_cm1)]
                        if len(sig_imag) >= 2:
                            out_idx.append(b)
                    return out_idx

                tight_stage1 = _collect_higher_order()
                if tight_stage1:
                    self._run_v2_kick_round_batched(
                        results,
                        vib_map,
                        tight_stage1,
                        is_sigs,
                        fs_sigs,
                        kick_disp=self.vib_kick_disp,
                        include_zero_kick=True,
                        stage_tag=1,
                    )
                if self.vib_kick_stage2_disp > 0.0:
                    tight_stage2 = _collect_higher_order()
                    if tight_stage2:
                        self._run_v2_kick_round_batched(
                            results,
                            vib_map,
                            tight_stage2,
                            is_sigs,
                            fs_sigs,
                            kick_disp=self.vib_kick_stage2_disp,
                            include_zero_kick=False,
                            stage_tag=2,
                        )

                # For any remaining non-quasi 2nd-order saddles (coupled modes |i2/i1| > ratio),
                # try targeted bond-stretch scan to find a cleaner 1st-order saddle
                if self.bond_scan_fallback and valid_rxns is not None:
                    stubborn_ho: list[int] = []
                    for b in _collect_higher_order():
                        v_ts = vib_map.get((b, "ts"))
                        if v_ts is None or id(valid_rxns[b]) not in self._last_split_meta:
                            continue
                        freqs = np.sort(np.asarray(v_ts["freqs_cm1"], dtype=np.float64))
                        ai1 = abs(float(freqs[0])) if len(freqs) >= 1 and freqs[0] < 0 else 0.0
                        ai2 = abs(float(freqs[1])) if len(freqs) >= 2 and freqs[1] < 0 else 0.0
                        quasi_ok = (
                            self.vib_allow_quasi_first_order
                            and ai1 >= self.vib_quasi_min_imag1_cm1
                            and ai2 < self.vib_quasi_max_imag2_cm1
                            and (ai2 / max(ai1, 1e-9)) <= self.vib_quasi_max_ratio
                        )
                        if not quasi_ok:
                            stubborn_ho.append(b)
                    if stubborn_ho:
                        scan_cands = self._run_bond_scan_fallback_batched(
                            results,
                            valid_rxns,
                            stubborn_ho,
                            is_sigs,
                            fs_sigs,
                            return_candidates_only=True,
                        )
                        if scan_cands:
                            cand_bs = list(scan_cands.keys())
                            cand_vibs = self.compute_vibrations_batched(
                                [scan_cands[b]["ts_atoms"] for b in cand_bs],
                                delta=self.vib_delta,
                            )
                            for b, v_new in zip(cand_bs, cand_vibs):
                                nf = np.sort(np.asarray(v_new["freqs_cm1"], dtype=np.float64))
                                n_sig = int(np.sum(nf < -abs(self.vib_imag_tol_cm1)))
                                if n_sig == 1:
                                    results[b] = scan_cands[b]
                                    vib_map[(b, "ts")] = v_new

        # Assemble rxn.thermo for every reaction and enforce 1st-order / quasi-1st-order saddle check
        for b, res in enumerate(results):
            val = res["ts_validation"]
            is_bl = val["status"] == "barrierless_candidate"
            e_is = float(res["neb_energies"][0])
            e_fs = float(res["neb_energies"][-1])
            e_ts = float(res["ts_energy"])

            v_is = vib_map.get((b, "is"))
            v_fs = vib_map.get((b, "fs"))
            v_ts = vib_map.get((b, "ts"))

            thermo_dict = compute_reaction_thermo(
                E_is=e_is,
                E_fs=e_fs,
                E_ts=e_ts,
                freqs_is=v_is["freqs_cm1"] if v_is is not None else None,
                freqs_fs=v_fs["freqs_cm1"] if v_fs is not None else None,
                freqs_ts=v_ts["freqs_cm1"] if v_ts is not None else None,
                T=self.vib_temperature,
                low_freq_cutoff_cm1=self.vib_low_freq_cutoff_cm1,
                imag_tol_cm1=self.vib_imag_tol_cm1,
                is_barrierless=is_bl,
                vib_delta_A=self.vib_delta if (v_is or v_fs or v_ts) else None,
                hessian_asym_rel={
                    "is": v_is["hessian_asym_rel"] if v_is is not None else None,
                    "fs": v_fs["hessian_asym_rel"] if v_fs is not None else None,
                    "ts": v_ts["hessian_asym_rel"] if v_ts is not None else None,
                },
            )
            res["thermo"] = thermo_dict

            st_ts = thermo_dict["states"].get("ts")
            val["ts_below_endpoint"] = bool(
                (not is_bl) and (e_ts < e_is - 1e-3 or e_ts < e_fs - 1e-3)
            )
            if st_ts is not None:
                val["vib_checked"] = True
                val["n_imag_ts"] = st_ts["n_imag"]
                val["n_significant_imag_ts"] = st_ts["n_significant_imag"]
                val["imag1_cm1"] = st_ts["imag1_cm1"]
                val["imag2_cm1"] = st_ts["imag2_cm1"]
                val["is_first_order_saddle"] = st_ts["is_first_order_saddle"]
                val["hessian_asym_rel_ts"] = st_ts["hessian_asym_rel"]

                abs_i1 = abs(float(st_ts["imag1_cm1"]))
                abs_i2 = abs(float(st_ts["imag2_cm1"]))
                is_quasi_1st = bool(
                    self.vib_allow_quasi_first_order
                    and st_ts["is_higher_order_saddle"]
                    and (not val["ts_below_endpoint"])
                    and val["is_verified"]
                    and abs_i1 >= self.vib_quasi_min_imag1_cm1
                    and abs_i2 < self.vib_quasi_max_imag2_cm1
                    and (abs_i2 / max(abs_i1, 1e-9)) <= self.vib_quasi_max_ratio
                )
                val["is_quasi_first_order_saddle"] = is_quasi_1st
                st_ts["is_quasi_first_order_saddle"] = is_quasi_1st

                if st_ts["is_higher_order_saddle"] and not is_quasi_1st:
                    val["is_higher_order_saddle"] = True
                    if "higher_order_saddle" not in val["failure_reasons"]:
                        val["failure_reasons"].append("higher_order_saddle")
                    val["status"] = "unverified"
                    val["is_verified"] = False
                elif is_quasi_1st:
                    # Soft frustrated mode (<100 cm^-1, <=25% of |nu_1|) floored at harmonic cutoff
                    val["is_higher_order_saddle"] = False
                elif not st_ts["is_first_order_saddle"]:
                    val["is_higher_order_saddle"] = False
                    if "no_adsorbate_imaginary_mode" not in val["failure_reasons"]:
                        val["failure_reasons"].append("no_adsorbate_imaginary_mode")
                    val["status"] = "unverified"
                    val["is_verified"] = False
                else:
                    val["is_higher_order_saddle"] = False
            else:
                val["vib_checked"] = bool(is_bl and (v_is is not None or v_fs is not None))

    @_timed_stage("cineb_fallback", items_from="fb_indices")
    def _run_cineb_dimer_fallback_batched(
        self,
        results: list[dict[str, Any]],
        fb_indices: list[int],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
    ) -> None:
        """Fallback two-stage variable-spring CI-NEB -> primary & 2nd-peak L-BFGS Dimer."""
        if not fb_indices:
            return

        is_list = [results[b]["is_atoms"].copy() for b in fb_indices]
        fs_list = [results[b]["fs_atoms"].copy() for b in fb_indices]
        n_fb = len(fb_indices)
        n_images_per_band, path_lens = self._resolve_band_image_counts(is_list, fs_list)
        n_per_band_list = [ni + 2 for ni in n_images_per_band]

        bands = self._build_neb_bands(is_list, fs_list, n_images_per_band=n_images_per_band)
        ep_energies: Optional[torch.Tensor] = None
        if self.cache_neb_endpoints:
            ep_energies = torch.zeros(
                bands.n_systems, device=self._torch_device, dtype=self.dtype
            )
            s_cur = 0
            for loc_i, orig_b in enumerate(fb_indices):
                n_pb = n_per_band_list[loc_i]
                ep_energies[s_cur] = float(results[orig_b]["neb_energies"][0])
                ep_energies[s_cur + n_pb - 1] = float(results[orig_b]["neb_energies"][-1])
                s_cur += n_pb
            bands._system_extras[_CachedEndpointNEBModel.ENDPOINT_EXTRA_KEY] = ep_energies

        model_scaler = self._resolve_fire2_model_scaler(bands)
        eff_cineb_steps = (
            min(self.cineb_fallback_max_steps, self.max_steps)
            if self.max_steps < 20
            else self.cineb_fallback_max_steps
        )
        eff_dimer_steps = (
            min(self.dimer_max_steps, self.max_steps)
            if self.max_steps < 20
            else self.dimer_max_steps
        )

        neb_diag = run_fire2_neb(
            bands,
            self.model,
            is_list,
            n_images=n_images_per_band,
            spring_constant=self.k,
            climb=True,
            fmax=self.fmax,
            max_steps=eff_cineb_steps,
            endpoint_energies=ep_energies,
            cache_endpoints=self.cache_neb_endpoints,
            max_model_scaler=model_scaler,
            memory_scales_with=self.memory_scales_with,
            cutoff=self.cutoff,
            var_spring_range=self.var_spring_range,
            barrierless_guard=self.barrierless_guard,
            two_stage_regular_fmax=0.3,
            fixed_climber=True,
            fire2_kwargs={"maxstep": self.neb_maxstep},
            return_diagnostics=True,
        )

        # Pack primary peak + optional 2nd local maximum into one batched L-BFGS Dimer call
        cand_loc: list[int] = []
        cand_peak_idx: list[int] = []
        cand_is_2nd: list[bool] = []
        pack_keys = (
            "band_pos",
            "band_energies",
            "band_tangents",
            "band_n_atoms",
            "band_n_images",
            "band_masses",
            "band_Z",
            "band_cells",
            "band_pbc",
            "band_sys_scalers",
        )
        packed_diag: dict[str, list[Any]] = {k: [] for k in pack_keys}
        peak_override: dict[int, int] = {}

        for loc_i in range(n_fb):
            e_b = [float(x) for x in neb_diag["band_energies"][loc_i].detach().cpu().tolist()]
            e_ref = max(e_b[0], e_b[-1])
            n_pb = len(e_b)
            peak1 = int(np.argmax(e_b[1:-1])) + 1
            if e_b[peak1] <= e_ref + self.barrier_tol:
                continue

            peaks_for_band: list[tuple[int, bool]] = [(peak1, False)]
            # Look for a distinct 2nd local maximum (e.g. bond-cleavage peak behind a diffusion peak)
            sec_cands = [
                (e_b[m], m)
                for m in range(1, n_pb - 1)
                if m != peak1
                and e_b[m] > e_b[m - 1]
                and e_b[m] > e_b[m + 1]
                and e_b[m] > e_ref + 0.05
            ]
            if sec_cands:
                sec_cands.sort(reverse=True)
                peaks_for_band.append((sec_cands[0][1], True))

            for pk_img, is_2nd in peaks_for_band:
                c_id = len(cand_loc)
                cand_loc.append(loc_i)
                cand_peak_idx.append(pk_img)
                cand_is_2nd.append(is_2nd)
                for k in pack_keys:
                    packed_diag[k].append(neb_diag[k][loc_i])
                peak_override[c_id] = pk_img

        if not cand_loc:
            return

        dimer_out = run_batched_improved_dimer(
            packed_diag,
            self.model,
            [is_list[loc_i] for loc_i in cand_loc],
            band_indices=list(range(len(cand_loc))),
            peak_indices_override=peak_override,
            translation_method="lbfgs",
            max_steps=eff_dimer_steps,
            fmax=self.fmax,
            dR=self.dimer_dr,
            max_rot=self.dimer_max_rot,
            rot_f_tol=self.dimer_rot_f_tol,
            maxstep=self.dimer_maxstep,
            curvature_tol=self.curvature_tol,
            barrier_tol=self.barrier_tol,
            max_model_scaler=model_scaler,
        )

        # Verify all non-barrierless Dimer candidates via batched IRC
        irc_cand_ids: list[int] = []
        cand_ts_map: dict[int, Atoms] = {}
        for c_id, loc_i in enumerate(cand_loc):
            d_res = dimer_out.get(c_id)
            if d_res is None or bool(d_res.get("is_barrierless", False)):
                continue
            ts_fr = is_list[loc_i].copy()
            ts_fr.set_positions(d_res["ts_positions"].detach().cpu().numpy())
            ts_fr.calc = None
            cand_ts_map[c_id] = ts_fr
            irc_cand_ids.append(c_id)

        irc_map: dict[int, dict[str, Any]] = {}
        if self.verify_irc and irc_cand_ids:
            irc_res = self._verify_ts_irc_batched(
                [cand_ts_map[c_id] for c_id in irc_cand_ids],
                [dimer_out[c_id]["mode_vector"] for c_id in irc_cand_ids],
                [float(dimer_out[c_id]["ts_energy"]) for c_id in irc_cand_ids],
                [is_list[cand_loc[c_id]] for c_id in irc_cand_ids],
                [fs_list[cand_loc[c_id]] for c_id in irc_cand_ids],
                [is_sigs[fb_indices[cand_loc[c_id]]] for c_id in irc_cand_ids],
                [fs_sigs[fb_indices[cand_loc[c_id]]] for c_id in irc_cand_ids],
                curvatures=[dimer_out[c_id]["curvature"] for c_id in irc_cand_ids],
                disps_from_neb=[dimer_out[c_id]["disp_from_neb_A"] for c_id in irc_cand_ids],
            )
            for c_id, r_irc in zip(irc_cand_ids, irc_res):
                irc_map[c_id] = r_irc

        # Select best candidate per band and update results if strictly improved
        best_per_loc: dict[int, tuple[tuple, int]] = {}
        for c_id in irc_cand_ids:
            loc_i = cand_loc[c_id]
            d_res = dimer_out[c_id]
            fm = float(d_res["final_fmax"])
            c_val = d_res["curvature"]
            irc_info = irc_map.get(c_id, {})
            irc_ok = True if not self.verify_irc else bool(irc_info.get("irc_connected"))

            reasons: list[str] = []
            if not bool(d_res["converged"]) or not math.isfinite(fm) or fm >= self.fmax:
                reasons.append("force_not_converged")
            if c_val is None or not math.isfinite(c_val) or c_val >= -self.curvature_tol:
                reasons.append("curvature_not_negative")
            if self.verify_irc and not irc_ok:
                reasons.append("irc_not_connected")
            is_ver = len(reasons) == 0
            rank_key = (0 if is_ver else 1, len(reasons), float(d_res["ts_energy"]) if is_ver else fm)
            if loc_i not in best_per_loc or rank_key < best_per_loc[loc_i][0]:
                best_per_loc[loc_i] = (rank_key, c_id)

        for loc_i, (_, best_cid) in best_per_loc.items():
            orig_b = fb_indices[loc_i]
            old_v = results[orig_b]["ts_validation"]
            d_res = dimer_out[best_cid]
            fm = float(d_res["final_fmax"])
            c_val = d_res["curvature"]
            irc_info = irc_map.get(best_cid, {})
            irc_ok = True if not self.verify_irc else bool(irc_info.get("irc_connected"))

            reasons: list[str] = []
            if not bool(d_res["converged"]) or not math.isfinite(fm) or fm >= self.fmax:
                reasons.append("force_not_converged")
            if c_val is None or not math.isfinite(c_val) or c_val >= -self.curvature_tol:
                reasons.append("curvature_not_negative")
            if self.verify_irc and not irc_ok:
                reasons.append("irc_not_connected")
            is_ver = len(reasons) == 0

            better = is_ver or (len(reasons) < len(old_v["failure_reasons"]))
            if not better:
                continue

            # Unpack updated NEB frames/energies
            template = is_list[loc_i]
            na = len(template)
            n_pb = n_per_band_list[loc_i]
            pos_b = neb_diag["band_pos"][loc_i].detach().cpu().numpy().reshape(n_pb, na, 3)
            e_b = [float(x) for x in neb_diag["band_energies"][loc_i].detach().cpu().tolist()]
            frames_b: list[Atoms] = []
            for m in range(n_pb):
                fr = template.copy()
                fr.set_positions(pos_b[m])
                fr.calc = None
                frames_b.append(fr)
            pk_img = cand_peak_idx[best_cid]
            ts_fr = cand_ts_map[best_cid]
            frames_b[pk_img] = ts_fr.copy()
            e_b[pk_img] = float(d_res["ts_energy"])

            new_val = dict(old_v)
            new_val.update(
                {
                    "status": "verified" if is_ver else ("failed" if (not math.isfinite(fm) or fm > 10.0) else "unverified"),
                    "is_verified": is_ver,
                    "method": "cineb_dimer_fallback",
                    "converged": bool(d_res["converged"]),
                    "fmax": round(fm, 5) if math.isfinite(fm) else None,
                    "curvature": round(float(c_val), 5) if (c_val is not None and math.isfinite(c_val)) else None,
                    "mode_alignment": round(float(d_res["mode_alignment"]), 4),
                    "disp_from_neb_A": round(float(d_res["disp_from_neb_A"]), 4),
                    "irc_connected": irc_info.get("irc_connected") if self.verify_irc else None,
                    "irc_is_match": irc_info.get("irc_is_match"),
                    "irc_fs_match": irc_info.get("irc_fs_match"),
                    "irc_converged": irc_info.get("irc_converged"),
                    "irc_fallback_used": irc_info.get("irc_fallback_used"),
                    "irc_precise_rescued": irc_info.get("irc_precise_rescued"),
                    "irc_e_is_side": irc_info.get("irc_e_is_side"),
                    "irc_e_fs_side": irc_info.get("irc_e_fs_side"),
                    "irc_is_rmsd_A": irc_info.get("irc_is_rmsd_A"),
                    "irc_fs_rmsd_A": irc_info.get("irc_fs_rmsd_A"),
                    "irc_site_shifted": irc_info.get("irc_site_shifted"),
                    "cineb_fallback_used": True,
                    "cineb_2nd_peak_used": bool(cand_is_2nd[best_cid]),
                    "n_images": int(n_images_per_band[loc_i]),
                    "path_len_3N_A": round(float(path_lens[loc_i]), 4),
                    "failure_reasons": reasons,
                }
            )
            results[orig_b] = {
                "is_atoms": is_list[loc_i],
                "fs_atoms": fs_list[loc_i],
                "neb_images": frames_b,
                "neb_energies": e_b,
                "ts_atoms": ts_fr,
                "ts_energy": float(d_res["ts_energy"]),
                "mode_vector": d_res["mode_vector"],
                "ts_validation": new_val,
                "_irc_is_atoms": irc_info.get("_irc_is_atoms"),
                "_irc_fs_atoms": irc_info.get("_irc_fs_atoms"),
            }

    @_timed_stage("dimer_extend", items_from="")
    def _extend_unconverged_ts_batched(
        self,
        results: list[dict[str, Any]],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
    ) -> None:
        """Extend IRC-connected, negative-curvature but force-unconverged TSs with L-BFGS Dimer."""
        if not self.dimer_extend_unconverged or self.max_steps < 20:
            return

        ext_indices: list[int] = []
        for b, res in enumerate(results):
            val = res["ts_validation"]
            reasons = val.get("failure_reasons", [])
            if (
                (not val["is_verified"])
                and reasons == ["force_not_converged"]
                and val.get("curvature") is not None
                and float(val["curvature"]) < -self.curvature_tol
                and (not self.verify_irc or bool(val.get("irc_connected")))
            ):
                ext_indices.append(b)

        self._count_stage_items(len(ext_indices))
        if not ext_indices:
            return

        triples = [
            (results[b]["is_atoms"], results[b]["ts_atoms"], results[b]["fs_atoms"])
            for b in ext_indices
        ]
        tri_e = [
            (
                float(results[b]["neb_energies"][0]),
                max(
                    float(results[b]["ts_energy"]),
                    max(
                        float(results[b]["neb_energies"][0]),
                        float(results[b]["neb_energies"][-1]),
                    )
                    + 1.0,
                ),
                float(results[b]["neb_energies"][-1]),
            )
            for b in ext_indices
        ]
        tri_modes = [results[b]["mode_vector"] for b in ext_indices]
        mini_diag = self._build_mini_dimer_diag(triples, tri_e, tri_modes)
        eff_scaler = (
            self.max_memory_scaler
            if self.max_memory_scaler is not None
            else self.last_max_memory_scaler
        )
        ext_out = run_batched_improved_dimer(
            mini_diag,
            self.model,
            [results[b]["is_atoms"] for b in ext_indices],
            band_indices=list(range(len(ext_indices))),
            translation_method="lbfgs",
            max_steps=self.dimer_extend_max_steps,
            fmax=self.fmax,
            dR=self.dimer_dr,
            max_rot=self.dimer_max_rot,
            rot_f_tol=self.dimer_rot_f_tol,
            maxstep=self.dimer_maxstep,
            curvature_tol=self.curvature_tol,
            barrier_tol=self.barrier_tol,
            max_model_scaler=eff_scaler,
        )

        cand_b: list[int] = []
        cand_ts: list[Atoms] = []
        cand_modes: list[torch.Tensor] = []
        cand_e: list[float] = []
        cand_dres: list[dict[str, Any]] = []
        for loc_i, orig_b in enumerate(ext_indices):
            d_res = ext_out.get(loc_i)
            if d_res is None or bool(d_res.get("is_barrierless", False)):
                continue
            fm_new = float(d_res["final_fmax"])
            c_new = d_res["curvature"]
            if (
                math.isfinite(fm_new)
                and fm_new < self.fmax
                and c_new is not None
                and c_new < -self.curvature_tol
            ):
                ts_new = results[orig_b]["is_atoms"].copy()
                ts_new.set_positions(d_res["ts_positions"].detach().cpu().numpy())
                ts_new.calc = None
                cand_b.append(orig_b)
                cand_ts.append(ts_new)
                cand_modes.append(d_res["mode_vector"])
                cand_e.append(float(d_res["ts_energy"]))
                cand_dres.append(d_res)

        if not cand_b:
            return

        irc_list = (
            self._verify_ts_irc_batched(
                cand_ts,
                cand_modes,
                cand_e,
                [results[b]["is_atoms"] for b in cand_b],
                [results[b]["fs_atoms"] for b in cand_b],
                [is_sigs[b] for b in cand_b],
                [fs_sigs[b] for b in cand_b],
                curvatures=[d["curvature"] for d in cand_dres],
                disps_from_neb=[0.0 for _ in cand_b],
            )
            if self.verify_irc
            else [{"irc_connected": True} for _ in cand_b]
        )

        for orig_b, ts_new, mode_new, e_new, d_res, irc_new in zip(
            cand_b, cand_ts, cand_modes, cand_e, cand_dres, irc_list
        ):
            if self.verify_irc and not bool(irc_new.get("irc_connected")):
                continue
            results[orig_b]["ts_atoms"] = ts_new
            results[orig_b]["ts_energy"] = e_new
            results[orig_b]["mode_vector"] = mode_new
            neb_e = results[orig_b].get("neb_energies")
            neb_imgs = results[orig_b].get("neb_images")
            if neb_e is not None and len(neb_e) >= 3:
                pk = int(np.argmax(neb_e[1:-1])) + 1
                neb_e[pk] = e_new
                if neb_imgs is not None and len(neb_imgs) == len(neb_e):
                    neb_imgs[pk] = ts_new.copy()
            val = results[orig_b]["ts_validation"]
            val["status"] = "verified"
            val["is_verified"] = True
            val["converged"] = True
            val["fmax"] = round(float(d_res["final_fmax"]), 5)
            val["curvature"] = round(float(d_res["curvature"]), 5)
            val["dimer_lbfgs_extended"] = True
            val["failure_reasons"] = []
            if self.verify_irc:
                val["irc_connected"] = irc_new.get("irc_connected")
                val["irc_converged"] = irc_new.get("irc_converged")
                val["irc_is_rmsd_A"] = irc_new.get("irc_is_rmsd_A")
                val["irc_fs_rmsd_A"] = irc_new.get("irc_fs_rmsd_A")
                val["irc_site_shifted"] = irc_new.get("irc_site_shifted")

    @_timed_stage("bond_scan", items_from="fb_indices")
    def _run_bond_scan_fallback_batched(
        self,
        results: list[dict[str, Any]],
        valid_rxns: list[ElementaryReaction],
        fb_indices: list[int],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
        *,
        return_candidates_only: bool = False,
    ) -> dict[int, dict[str, Any]]:
        """Targeted 1D constrained bond-stretch scan -> adsorbate-axis L-BFGS Dimer + IRC.

        Directly stretches the breaking bond ``(u, v)`` from the intact joined
        state, relaxes spectator atoms with ``(u, v)`` + fixed slab constrained,
        and launches batched L-BFGS Improved Dimer with an adsorbate-only initial
        mode vector pointing along fragment separation (bypassing surface
        diffusion/rotation saddles and slab-only buckling modes).
        """
        out_cands: dict[int, dict[str, Any]] = {}
        if not fb_indices or not self.bond_scan_stretches:
            return out_cands

        scan_atoms: list[Atoms] = []
        scan_orig_constraints: list[list[Any]] = []
        scan_slices: list[tuple[int, int, int, int, int, list[int], list[int]]] = []

        for orig_b in fb_indices:
            rxn = valid_rxns[orig_b]
            meta = self._last_split_meta.get(id(rxn))
            if meta is None or "ctx" not in meta:
                continue
            ctx = meta["ctx"]
            bond_uv = ctx.get("bond_indices")
            if not bond_uv or len(bond_uv) != 2:
                continue
            u, v = int(bond_uv[0]), int(bond_uv[1])
            joined = ctx["joined_atoms"].copy()
            move_atoms = list(ctx["atoms_to_move"])
            node_B = list(ctx["node_indices_B"])
            node_C = list(ctx["node_indices_C"])
            stay_atoms = node_B if set(move_atoms) == set(node_C) else node_C
            a_stay = u if v in set(move_atoms) else v
            a_move = v if v in set(move_atoms) else u

            pos = joined.get_positions()
            dv = pos[a_move] - pos[a_stay]
            cell = joined.cell.array
            if joined.pbc.any() and abs(float(np.linalg.det(cell))) > 1e-8:
                frac = np.linalg.solve(cell.T, dv)
                frac -= np.round(frac)
                dv = frac @ cell
            norm_dv = float(np.linalg.norm(dv))
            if norm_dv < 1e-6:
                dv = np.asarray(ctx["direction"], dtype=np.float64).copy()
                norm_dv = float(np.linalg.norm(dv))
            scan_dir = dv / max(norm_dv, 1e-8)

            # Keep moving fragment near chemisorption height rather than flying into vacuum
            tags = np.asarray(ctx["atom_tags_array"])
            slab_ids = [int(i) for i, t in enumerate(tags) if int(t) == 0]
            z_max = float(np.max(pos[slab_ids, 2])) if slab_ids else 0.0
            if slab_ids and float(pos[a_move, 2]) > z_max + 2.3:
                scan_dir[2] = min(scan_dir[2], -0.25)
            else:
                scan_dir[2] = float(np.clip(scan_dir[2], -0.25, 0.35))
            scan_dir /= max(float(np.linalg.norm(scan_dir)), 1e-8)

            orig_fixed = _extract_fixed_indices(joined)
            lock_fixed = sorted(set(orig_fixed) | {u, v})
            c0 = len(scan_atoms)
            for ds in self.bond_scan_stretches:
                at = joined.copy()
                orig_c = deepcopy(at.constraints)
                at.positions[move_atoms] += float(ds) * scan_dir
                at.set_constraint(ASEFixAtoms(indices=lock_fixed))
                scan_atoms.append(at)
                scan_orig_constraints.append(orig_c)
            scan_slices.append((orig_b, c0, len(scan_atoms), a_stay, a_move, stay_atoms, move_atoms))

        if not scan_atoms:
            return out_cands

        scan_energies, _ = self._run_relax_batch(
            scan_atoms,
            max_steps_override=self.bond_scan_relax_steps,
            fmax_override=0.10,
        )
        for at, orig_c in zip(scan_atoms, scan_orig_constraints):
            at.set_constraint(orig_c)
            at.calc = None

        # Select 1-2 peak scan geometries per reaction and initialize adsorbate-only Dimer axis
        cand_orig_b: list[int] = []
        cand_scan_slice: list[tuple[int, int]] = []
        cand_pk_loc: list[int] = []
        triples: list[tuple[Atoms, Atoms, Atoms]] = []
        tri_e: list[tuple[float, float, float]] = []
        tri_modes: list[torch.Tensor] = []

        for orig_b, c0, c1, a_stay, a_move, stay_atoms, move_atoms in scan_slices:
            e_seg = [float(scan_energies[k]) for k in range(c0, c1)]
            n_seg = len(e_seg)
            pk1 = int(np.argmax(e_seg))
            pks = [pk1]
            if pk1 in (0, n_seg - 1) and n_seg >= 3:
                mid = n_seg // 2
                if mid not in pks:
                    pks.append(mid)

            e_is_b = float(results[orig_b]["neb_energies"][0])
            e_fs_b = float(results[orig_b]["neb_energies"][-1])
            e_peak_guard = max(e_is_b, e_fs_b) + 1.0

            for pk in pks:
                ts_guess = scan_atoms[c0 + pk].copy()
                pos_g = ts_guess.get_positions()
                dv_g = pos_g[a_move] - pos_g[a_stay]
                cell_g = ts_guess.cell.array
                if ts_guess.pbc.any() and abs(float(np.linalg.det(cell_g))) > 1e-8:
                    frac_g = np.linalg.solve(cell_g.T, dv_g)
                    frac_g -= np.round(frac_g)
                    dv_g = frac_g @ cell_g
                dv_g /= max(float(np.linalg.norm(dv_g)), 1e-8)

                mode_np = np.zeros((len(ts_guess), 3), dtype=np.float64)
                mode_np[move_atoms] = dv_g
                mode_np[stay_atoms] = -dv_g
                fixed = _extract_fixed_indices(ts_guess)
                if fixed:
                    mode_np[fixed] = 0.0
                mn = float(np.linalg.norm(mode_np))
                if mn > 1e-12:
                    mode_np /= mn
                mode_t = torch.tensor(mode_np, device=self._torch_device, dtype=self.dtype)

                cand_orig_b.append(orig_b)
                cand_scan_slice.append((c0, c1))
                cand_pk_loc.append(pk)
                triples.append(
                    (results[orig_b]["is_atoms"], ts_guess, results[orig_b]["fs_atoms"])
                )
                tri_e.append((e_is_b, e_peak_guard, e_fs_b))
                tri_modes.append(mode_t)

        if not cand_orig_b:
            return out_cands

        mini_diag = self._build_mini_dimer_diag(triples, tri_e, tri_modes)
        eff_scaler = (
            self.max_memory_scaler
            if self.max_memory_scaler is not None
            else self.last_max_memory_scaler
        )
        eff_dimer_steps = (
            min(self.dimer_max_steps, self.max_steps)
            if self.max_steps < 20
            else self.dimer_max_steps
        )
        dimer_out = run_batched_improved_dimer(
            mini_diag,
            self.model,
            [results[b]["is_atoms"] for b in cand_orig_b],
            band_indices=list(range(len(cand_orig_b))),
            translation_method="lbfgs",
            max_steps=eff_dimer_steps,
            fmax=self.fmax,
            dR=self.dimer_dr,
            max_rot=self.dimer_max_rot,
            rot_f_tol=self.dimer_rot_f_tol,
            maxstep=self.dimer_maxstep,
            curvature_tol=self.curvature_tol,
            barrier_tol=self.barrier_tol,
            max_model_scaler=eff_scaler,
        )

        irc_cids: list[int] = []
        cand_ts_map: dict[int, Atoms] = {}
        for cid, orig_b in enumerate(cand_orig_b):
            d_res = dimer_out.get(cid)
            if d_res is None or bool(d_res.get("is_barrierless", False)):
                continue
            fm = float(d_res["final_fmax"])
            cv = d_res["curvature"]
            if (
                math.isfinite(fm)
                and fm < self.fmax
                and cv is not None
                and math.isfinite(cv)
                and cv < -self.curvature_tol
            ):
                ts_fr = results[orig_b]["is_atoms"].copy()
                ts_fr.set_positions(d_res["ts_positions"].detach().cpu().numpy())
                ts_fr.calc = None
                cand_ts_map[cid] = ts_fr
                irc_cids.append(cid)

        if not irc_cids:
            return out_cands

        irc_map: dict[int, dict[str, Any]] = {}
        if self.verify_irc:
            irc_res = self._verify_ts_irc_batched(
                [cand_ts_map[cid] for cid in irc_cids],
                [dimer_out[cid]["mode_vector"] for cid in irc_cids],
                [float(dimer_out[cid]["ts_energy"]) for cid in irc_cids],
                [results[cand_orig_b[cid]]["is_atoms"] for cid in irc_cids],
                [results[cand_orig_b[cid]]["fs_atoms"] for cid in irc_cids],
                [is_sigs[cand_orig_b[cid]] for cid in irc_cids],
                [fs_sigs[cand_orig_b[cid]] for cid in irc_cids],
                curvatures=[dimer_out[cid]["curvature"] for cid in irc_cids],
                disps_from_neb=[0.0 for _ in irc_cids],
            )
            for cid, r_irc in zip(irc_cids, irc_res):
                irc_map[cid] = r_irc

        best_per_b: dict[int, tuple[tuple, int]] = {}
        for cid in irc_cids:
            orig_b = cand_orig_b[cid]
            d_res = dimer_out[cid]
            irc_info = irc_map.get(cid, {})
            irc_ok = True if not self.verify_irc else bool(irc_info.get("irc_connected"))
            if not irc_ok:
                continue
            e_new = float(d_res["ts_energy"])
            e_is_b = float(results[orig_b]["neb_energies"][0])
            e_fs_b = float(results[orig_b]["neb_energies"][-1])
            above_ep = e_new > max(e_is_b, e_fs_b)
            rank_key = (0 if above_ep else 1, e_new)
            if orig_b not in best_per_b or rank_key < best_per_b[orig_b][0]:
                best_per_b[orig_b] = (rank_key, cid)

        for orig_b, (_, best_cid) in best_per_b.items():
            d_res = dimer_out[best_cid]
            irc_info = irc_map.get(best_cid, {})
            ts_fr = cand_ts_map[best_cid]
            c0, c1 = cand_scan_slice[best_cid]
            pk_loc = cand_pk_loc[best_cid]
            e_is_b = float(results[orig_b]["neb_energies"][0])
            e_fs_b = float(results[orig_b]["neb_energies"][-1])
            scan_imgs = [scan_atoms[k].copy() for k in range(c0, c1)]
            scan_es = [float(scan_energies[k]) for k in range(c0, c1)]
            scan_imgs[pk_loc] = ts_fr.copy()
            scan_es[pk_loc] = float(d_res["ts_energy"])
            frames_b = [results[orig_b]["is_atoms"].copy()] + scan_imgs + [results[orig_b]["fs_atoms"].copy()]
            energies_b = [e_is_b] + scan_es + [e_fs_b]

            new_val = dict(results[orig_b]["ts_validation"])
            new_val.update(
                {
                    "status": "verified",
                    "is_verified": True,
                    "method": "bond_scan_dimer",
                    "converged": True,
                    "fmax": round(float(d_res["final_fmax"]), 5),
                    "curvature": round(float(d_res["curvature"]), 5),
                    "mode_alignment": round(float(d_res["mode_alignment"]), 4),
                    "disp_from_neb_A": round(float(d_res["disp_from_neb_A"]), 4),
                    "irc_connected": irc_info.get("irc_connected") if self.verify_irc else None,
                    "irc_is_match": irc_info.get("irc_is_match"),
                    "irc_fs_match": irc_info.get("irc_fs_match"),
                    "irc_converged": irc_info.get("irc_converged"),
                    "irc_fallback_used": irc_info.get("irc_fallback_used"),
                    "irc_precise_rescued": irc_info.get("irc_precise_rescued"),
                    "irc_e_is_side": irc_info.get("irc_e_is_side"),
                    "irc_e_fs_side": irc_info.get("irc_e_fs_side"),
                    "irc_is_rmsd_A": irc_info.get("irc_is_rmsd_A"),
                    "irc_fs_rmsd_A": irc_info.get("irc_fs_rmsd_A"),
                    "irc_site_shifted": irc_info.get("irc_site_shifted"),
                    "bond_scan_rescued": True,
                    "failure_reasons": [],
                }
            )
            cand_entry = {
                "is_atoms": results[orig_b]["is_atoms"],
                "fs_atoms": results[orig_b]["fs_atoms"],
                "neb_images": frames_b,
                "neb_energies": energies_b,
                "ts_atoms": ts_fr,
                "ts_energy": float(d_res["ts_energy"]),
                "mode_vector": d_res["mode_vector"],
                "ts_validation": new_val,
                "_irc_is_atoms": irc_info.get("_irc_is_atoms"),
                "_irc_fs_atoms": irc_info.get("_irc_fs_atoms"),
            }
            out_cands[orig_b] = cand_entry
            if not return_candidates_only:
                results[orig_b] = cand_entry

        return out_cands

    @_timed_stage("irc_restart", items_from="")
    def _run_irc_intermediate_restart_batched(
        self,
        results: list[dict[str, Any]],
        valid_rxns: list[ElementaryReaction],
        frag_groups_list: list[Optional[list[list[int]]]],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
    ) -> None:
        """Restart one-sided IRC failures from the relaxed shifted intermediate endpoint."""
        if not self.irc_intermediate_restart or self.max_steps < 20:
            return

        rs_orig_idx: list[int] = []
        rs_rxns: list[ElementaryReaction] = []
        rs_is: list[Atoms] = []
        rs_fs: list[Atoms] = []
        rs_frags: list[Optional[list[list[int]]]] = []
        rs_fs_ok: list[bool] = []
        rs_is_sigs: list[Optional[tuple]] = []
        rs_fs_sigs: list[Optional[tuple]] = []
        rs_replaced_side: list[str] = []

        for b, res in enumerate(results):
            val = res["ts_validation"]
            if val["is_verified"] or val.get("failure_reasons") != ["irc_not_connected"]:
                continue
            is_m = bool(val.get("irc_is_match"))
            fs_m = bool(val.get("irc_fs_match"))
            if is_m == fs_m:
                continue  # need strictly one-sided match to strip diffusion/conformer leg
            if is_m:
                alt_is = res.get("_irc_is_atoms")
                rmsd = val.get("irc_is_rmsd_A")
                if alt_is is None or rmsd is None or float(rmsd) <= 0.35:
                    continue
                rs_is.append(alt_is.copy())
                rs_fs.append(res["fs_atoms"].copy())
                rs_replaced_side.append("is")
            else:
                alt_fs = res.get("_irc_fs_atoms")
                rmsd = val.get("irc_fs_rmsd_A")
                if alt_fs is None or rmsd is None or float(rmsd) <= 0.35:
                    continue
                rs_is.append(res["is_atoms"].copy())
                rs_fs.append(alt_fs.copy())
                rs_replaced_side.append("fs")

            rs_orig_idx.append(b)
            rs_rxns.append(valid_rxns[b])
            rs_frags.append(frag_groups_list[b])
            rs_fs_ok.append(bool(val.get("fs_graph_valid", True)))
            rs_is_sigs.append(is_sigs[b])
            rs_fs_sigs.append(fs_sigs[b])

        self._count_stage_items(len(rs_orig_idx))
        if not rs_orig_idx:
            return

        rs_results = self._run_ts_pipeline_once(
            rs_rxns,
            rs_is,
            rs_fs,
            rs_frags,
            rs_fs_ok,
            rs_is_sigs,
            rs_fs_sigs,
            regenerated=True,
            hungarian_mode="fragment_constrained",
        )
        for orig_b, r_new, side in zip(rs_orig_idx, rs_results, rs_replaced_side):
            if r_new["ts_validation"]["is_verified"]:
                r_new["ts_validation"]["irc_restart_rescued"] = True
                results[orig_b] = r_new
                rxn = valid_rxns[orig_b]
                if side == "is":
                    rxn.is_atoms = r_new["is_atoms"].copy()
                else:
                    rxn.fs_atoms = r_new["fs_atoms"].copy()

    @_timed_stage("is_conformer_regen", items_from="")
    def _run_is_conformer_regen_batched(
        self,
        results: list[dict[str, Any]],
        valid_rxns: list[ElementaryReaction],
        is_sigs: list[Optional[tuple]],
        fs_sigs: list[Optional[tuple]],
    ) -> None:
        """Retry still-unverified reactions from alternative relaxed IS adsorption configs."""
        if (
            not self.regen_is_conformers
            or self.regen_max_is_configs <= 0
            or self.max_steps < 20
        ):
            return

        # Gather up to regen_max_is_configs distinct alternative intact IS configs per failed rxn
        alt_jobs: list[dict[str, Any]] = []
        all_cands: list[Atoms] = []
        for b, res in enumerate(results):
            if res["ts_validation"]["is_verified"]:
                continue
            rxn = valid_rxns[b]
            meta = self._last_split_meta.get(id(rxn))
            if meta is None or "joined_species" not in meta or "bond" not in meta:
                continue
            joined_sp = meta["joined_species"]
            if len(getattr(joined_sp, "ads_configs", {})) <= 1:
                continue

            tried_keys: set[Any] = set()
            if meta.get("config_key") is not None:
                tried_keys.add(meta["config_key"])

            for _ in range(self.regen_max_is_configs):
                try:
                    alt_ctx = _prepare_split_context(
                        joined_species=joined_sp,
                        target_nx_signature=meta["target_nx_signature"],
                        bond=meta["bond"],
                        evaluator=self,
                        exclude_config_keys=tried_keys,
                        max_energy_above_min=1.5,
                    )
                except Exception:
                    break
                tried_keys.add(alt_ctx["config_key"])
                cands = _generate_azimuthal_split_candidates(
                    alt_ctx, self.dx + 0.5, n_azimuths=4, azimuth_offset_deg=0.0
                )
                cands.extend(
                    _generate_surface_snapped_split_candidates(
                        alt_ctx, self.dx + 1.0, n_azimuths=2, azimuth_offset_deg=45.0
                    )
                )
                c0 = len(all_cands)
                all_cands.extend(cands)
                alt_jobs.append(
                    {
                        "orig_b": b,
                        "rxn": rxn,
                        "meta": meta,
                        "ctx": alt_ctx,
                        "c0": c0,
                        "c1": len(all_cands),
                    }
                )

        self._count_stage_items(len({job["orig_b"] for job in alt_jobs}))
        if not alt_jobs or not all_cands:
            return

        cand_energies, _ = self._run_relax_batch(all_cands)
        graph_jobs = []
        for job in alt_jobs:
            tags = job["ctx"]["atom_tags_array"]
            for idx_c in range(job["c0"], job["c1"]):
                graph_jobs.append((all_cands[idx_c], tags))
        cand_graphs = self._atoms_to_graphs_parallel(graph_jobs, filter=False)

        pipe_jobs: list[dict[str, Any]] = []
        for job in alt_jobs:
            c0, c1 = job["c0"], job["c1"]
            chosen_at, chosen_gr, gr_ok = self._select_best_split_candidate(
                job["ctx"]["joined_atoms"],
                all_cands[c0:c1],
                cand_energies[c0:c1],
                cand_graphs[c0:c1],
                job["meta"]["target_nx_signature"],
            )
            if chosen_at is None or not gr_ok:
                continue
            target_side = job["meta"]["target_side"]
            joined_at = job["ctx"]["joined_atoms"].copy()
            is_at = joined_at if target_side == "fs" else chosen_at
            fs_at = chosen_at if target_side == "fs" else joined_at
            pipe_jobs.append(
                {
                    "orig_b": job["orig_b"],
                    "rxn": job["rxn"],
                    "ctx": job["ctx"],
                    "target_side": target_side,
                    "is_atoms": is_at,
                    "fs_atoms": fs_at,
                    "chosen_gr": chosen_gr,
                    "frags": [
                        list(job["ctx"]["node_indices_B"]),
                        list(job["ctx"]["node_indices_C"]),
                    ],
                    "is_sig": (
                        job["ctx"]["is_nx_signature"]
                        if target_side == "fs"
                        else job["meta"]["target_nx_signature"]
                    ),
                    "fs_sig": (
                        job["meta"]["target_nx_signature"]
                        if target_side == "fs"
                        else job["ctx"]["is_nx_signature"]
                    ),
                }
            )

        if not pipe_jobs:
            return

        pipe_res = self._run_ts_pipeline_once(
            [j["rxn"] for j in pipe_jobs],
            [j["is_atoms"] for j in pipe_jobs],
            [j["fs_atoms"] for j in pipe_jobs],
            [j["frags"] for j in pipe_jobs],
            [True for _ in pipe_jobs],
            [j["is_sig"] for j in pipe_jobs],
            [j["fs_sig"] for j in pipe_jobs],
            regenerated=True,
            hungarian_mode="fragment_constrained",
        )

        # Pick lowest-energy verified result per original reaction
        best_per_b: dict[int, tuple[float, dict[str, Any], dict[str, Any]]] = {}
        for job, r_new in zip(pipe_jobs, pipe_res):
            if not r_new["ts_validation"]["is_verified"]:
                continue
            orig_b = job["orig_b"]
            e_ts = float(r_new["ts_energy"])
            if orig_b not in best_per_b or e_ts < best_per_b[orig_b][0]:
                best_per_b[orig_b] = (e_ts, job, r_new)

        for orig_b, (_, job, r_new) in best_per_b.items():
            r_new["ts_validation"]["is_conformer_rescued"] = True
            results[orig_b] = r_new
            rxn = job["rxn"]
            rxn.is_atoms = r_new["is_atoms"].copy()
            rxn.fs_atoms = r_new["fs_atoms"].copy()
            if job["target_side"] == "fs":
                rxn.is_graph = job["ctx"]["joined_graph"]
                rxn.fs_graph = job["chosen_gr"]
            else:
                rxn.fs_graph = job["ctx"]["joined_graph"]
                rxn.is_graph = job["chosen_gr"]
            is_sigs[orig_b] = job["is_sig"]
            fs_sigs[orig_b] = job["fs_sig"]
            self._last_split_meta[id(rxn)]["ctx"] = job["ctx"]

    @_timed_stage("reactions")
    def _eval_reaction_batch(
        self, reactions: list[ElementaryReaction], **kwargs
    ) -> None:
        if not reactions:
            return

        reuse_states = bool(kwargs.get("reuse_states", False))

        # 1. Batch evaluate any unevaluated reactant/product intermediates and surfaces
        unevaluated_species: list[Intermediate] = []
        seen_species: set[int] = set()
        surfaces: list[Surface] = []
        for rxn in reactions:
            cat = getattr(rxn, "catalyst", None)
            if isinstance(cat, Surface):
                surfaces.append(cat)
            for species in list(rxn.reactants) + list(rxn.products):
                if (
                    not isinstance(species, SurfaceSite)
                    and getattr(species, "E", None) is None
                    and id(species) not in seen_species
                ):
                    seen_species.add(id(species))
                    unevaluated_species.append(species)
        if unevaluated_species:
            self._eval_species_batch(unevaluated_species)
        if surfaces:
            self._ensure_surfaces_evaluated(surfaces)

        # 2. Prepare IS/FS endpoints for reactions requiring NEB
        ready_rxns = self._prepare_reaction_states_batch(
            reactions, reuse_states=reuse_states
        )
        if not ready_rxns:
            return

        valid_rxns: list[ElementaryReaction] = []
        raw_is_list: list[Atoms] = []
        raw_fs_list: list[Atoms] = []
        frag_groups_list: list[Optional[list[list[int]]]] = []
        fs_graph_valid_list: list[bool] = []
        is_sigs: list[Optional[tuple]] = []
        fs_sigs: list[Optional[tuple]] = []

        for rxn in ready_rxns:
            if rxn.is_atoms is None or rxn.fs_atoms is None:
                continue
            valid_rxns.append(rxn)
            raw_is_list.append(rxn.is_atoms.copy())
            raw_fs_list.append(rxn.fs_atoms.copy())
            meta = self._last_split_meta.get(id(rxn))
            if meta is not None:
                frag_groups_list.append(meta.get("fragment_groups"))
                fs_graph_valid_list.append(bool(meta.get("fs_graph_valid", True)))
                if meta.get("target_side") == "fs":
                    is_sigs.append(meta.get("is_nx_signature"))
                    fs_sigs.append(meta.get("target_nx_signature"))
                else:
                    is_sigs.append(meta.get("target_nx_signature"))
                    fs_sigs.append(meta.get("is_nx_signature"))
            else:
                frag_groups_list.append(None)
                fs_graph_valid_list.append(True)
                is_sigs.append(self._compute_adsorbate_signature(rxn.is_atoms))
                fs_sigs.append(self._compute_adsorbate_signature(rxn.fs_atoms))

        if not valid_rxns:
            return

        if not (math.isfinite(self.k) and self.k >= 0):
            raise ValueError(f"k must be finite and >= 0, got {self.k}")
        if not (math.isfinite(self.fmax) and self.fmax > 0):
            raise ValueError(f"fmax must be finite and positive, got {self.fmax}")

        # 3. Single-point NEB path evaluation when max_steps == 0 or single_point=True
        if self.single_point or self.max_steps <= 0:
            is_unw_list: list[Atoms] = []
            fs_unw_list: list[Atoms] = []
            for is_at, fs_at, frags in zip(raw_is_list, raw_fs_list, frag_groups_list):
                fs_m = (
                    match_identical_adsorbate_atoms(is_at, fs_at, fragment_groups=frags)[0]
                    if self.hungarian_matching
                    else fs_at
                )
                is_unw_list.append(is_at)
                fs_unw_list.append(_align_fixed_atoms_mic(is_at, unwrap_fs_to_is(is_at, fs_m)))
            n_images_per_band, _ = self._resolve_band_image_counts(is_unw_list, fs_unw_list)
            bands = self._build_neb_bands(
                is_unw_list, fs_unw_list, n_images_per_band=n_images_per_band
            )
            positions_np = bands.positions.detach().cpu().numpy()
            all_band_atoms: list[Atoms] = []
            atom_offset = 0
            for rxn_idx, ni in enumerate(n_images_per_band):
                template = is_unw_list[rxn_idx]
                n_atoms = len(template)
                for _ in range(ni + 2):
                    frame = template.copy()
                    frame.set_positions(positions_np[atom_offset : atom_offset + n_atoms])
                    all_band_atoms.append(frame)
                    atom_offset += n_atoms

            sp_results = self._run_static_batch(
                all_band_atoms, attach_calculator=not self.del_traj
            )
            sys_cursor = 0
            for rxn_idx, (rxn, ni) in enumerate(zip(valid_rxns, n_images_per_band)):
                n_pb = ni + 2
                frames = all_band_atoms[sys_cursor : sys_cursor + n_pb]
                energies = [float(r["energy"]) for r in sp_results[sys_cursor : sys_cursor + n_pb]]
                sys_cursor += n_pb
                rxn.neb_images = frames
                rxn.neb_energies = energies
                peak_idx = int(np.argmax(energies))
                rxn.ts_atoms = frames[peak_idx].copy()
                rxn.e_ts = self._calc_ts_energy(max(energies), rxn)
                rxn.thermo = compute_reaction_thermo(
                    E_is=energies[0],
                    E_fs=energies[-1],
                    E_ts=max(energies),
                    T=self.vib_temperature,
                    low_freq_cutoff_cm1=self.vib_low_freq_cutoff_cm1,
                    imag_tol_cm1=self.vib_imag_tol_cm1,
                    is_barrierless=False,
                )
                rxn.ts_validation = {
                    "status": "unverified",
                    "is_verified": False,
                    "method": "single_point",
                    "converged": False,
                    "fmax": None,
                    "curvature": None,
                    "irc_connected": None,
                    "fs_graph_valid": bool(fs_graph_valid_list[rxn_idx]),
                    "n_images": ni,
                    "regenerated": False,
                    "failure_reasons": ["single_point_only"],
                }
            return

        # 4. Primary TS search + curvature + IRC validation pass
        results = self._run_ts_pipeline_once(
            valid_rxns,
            raw_is_list,
            raw_fs_list,
            frag_groups_list,
            fs_graph_valid_list,
            is_sigs,
            fs_sigs,
            regenerated=False,
            hungarian_mode="fragment_constrained",
        )

        # 4.5 Adsorbate-wide same-element Hungarian fallback for reactions that failed
        # despite having a valid target FS connectivity graph (e.g. H-atom swap during relaxation)
        with self._stage("wide_hungarian"):
            if self.hungarian_matching and self.hungarian_wide_fallback:
                wide_indices: list[int] = []
                for b, res in enumerate(results):
                    val = res["ts_validation"]
                    if (
                        (not val["is_verified"])
                        and bool(val.get("fs_graph_valid", False))
                        and frag_groups_list[b] is not None
                    ):
                        _, wide_sav = match_identical_adsorbate_atoms(
                            raw_is_list[b], raw_fs_list[b], fragment_groups=None
                        )
                        if wide_sav > 0.05:
                            wide_indices.append(b)
                if wide_indices:
                    wide_results = self._run_ts_pipeline_once(
                        [valid_rxns[b] for b in wide_indices],
                        [raw_is_list[b] for b in wide_indices],
                        [raw_fs_list[b] for b in wide_indices],
                        [None for _ in wide_indices],
                        [fs_graph_valid_list[b] for b in wide_indices],
                        [is_sigs[b] for b in wide_indices],
                        [fs_sigs[b] for b in wide_indices],
                        regenerated=False,
                        hungarian_mode="adsorbate_wide_fallback",
                    )
                    for orig_b, r_new in zip(wide_indices, wide_results):
                        old_v = results[orig_b]["ts_validation"]
                        new_v = r_new["ts_validation"]
                        better = new_v["is_verified"] or (
                            len(new_v["failure_reasons"]) < len(old_v["failure_reasons"])
                        )
                        if better:
                            results[orig_b] = r_new

        # 4.6 Extend IRC-connected, negative-curvature but force-unconverged TSs via L-BFGS Dimer
        # BEFORE CI-NEB fallback so already-aligned ridges skip redundant CI-NEB runs
        self._extend_unconverged_ts_batched(results, is_sigs, fs_sigs)

        # 4.75 Two-stage variable-spring CI-NEB -> 1st/2nd-peak L-BFGS Dimer fallback
        # for reactions with valid FS graphs that failed primary Regular NEB -> Dimer
        if self.cineb_dimer_fallback and self.max_steps >= 20:
            cineb_fb_indices = [
                b
                for b, res in enumerate(results)
                if (not res["ts_validation"]["is_verified"])
                and (res["ts_validation"].get("fs_graph_valid") is not False)
            ]
            if cineb_fb_indices:
                self._run_cineb_dimer_fallback_batched(
                    results, cineb_fb_indices, is_sigs, fs_sigs
                )

        # 4.85 Targeted 1D bond-stretch scan -> adsorbate-axis L-BFGS Dimer fallback
        # bypasses surface diffusion/rotation saddles for remaining failed reactions
        if self.bond_scan_fallback and self.max_steps >= 20:
            scan_fb_indices = [
                b
                for b, res in enumerate(results)
                if (not res["ts_validation"]["is_verified"])
                and (id(valid_rxns[b]) in self._last_split_meta)
            ]
            if scan_fb_indices:
                self._run_bond_scan_fallback_batched(
                    results, valid_rxns, scan_fb_indices, is_sigs, fs_sigs
                )

        # 5. One automatic multi-azimuth (+ surface-snapped) endpoint regeneration round
        with self._stage("regen_endpoints"):
            if self.regenerate_failed_endpoints and not reuse_states:
                failed_indices = [
                    b
                    for b, res in enumerate(results)
                    if (not res["ts_validation"]["is_verified"])
                    and (id(valid_rxns[b]) in self._last_split_meta)
                ]
                if failed_indices:
                    all_cands: list[Atoms] = []
                    cand_slices: list[tuple[int, int]] = []
                    for b in failed_indices:
                        meta = self._last_split_meta[id(valid_rxns[b])]
                        cands = _generate_azimuthal_split_candidates(
                            meta["ctx"],
                            self.dx + 0.5,
                            n_azimuths=self.regen_azimuths,
                            azimuth_offset_deg=30.0,
                        )
                        if not results[b]["ts_validation"].get("fs_graph_valid", True):
                            cands.extend(
                                _generate_surface_snapped_split_candidates(
                                    meta["ctx"],
                                    self.dx + 1.0,
                                    n_azimuths=self.regen_azimuths,
                                    azimuth_offset_deg=15.0,
                                )
                            )
                        c0 = len(all_cands)
                        all_cands.extend(cands)
                        cand_slices.append((c0, len(all_cands)))

                    cand_energies, _ = self._run_relax_batch(all_cands)
                    graph_jobs = []
                    for b, (c0, c1) in zip(failed_indices, cand_slices):
                        tags = self._last_split_meta[id(valid_rxns[b])]["ctx"]["atom_tags_array"]
                        for idx_c in range(c0, c1):
                            graph_jobs.append((all_cands[idx_c], tags))
                    cand_graphs = self._atoms_to_graphs_parallel(graph_jobs, filter=False)

                    regen_orig_idx: list[int] = []
                    regen_rxns: list[ElementaryReaction] = []
                    regen_is: list[Atoms] = []
                    regen_fs: list[Atoms] = []
                    regen_frags: list[Optional[list[list[int]]]] = []
                    regen_fs_ok: list[bool] = []
                    regen_is_sigs: list[Optional[tuple]] = []
                    regen_fs_sigs: list[Optional[tuple]] = []
                    regen_graphs: list[Any] = []
                    regen_sides: list[str] = []

                    for b, (c0, c1) in zip(failed_indices, cand_slices):
                        rxn = valid_rxns[b]
                        meta = self._last_split_meta[id(rxn)]
                        target_side = meta["target_side"]
                        prev_endpoint = raw_fs_list[b] if target_side == "fs" else raw_is_list[b]
                        chosen_at, chosen_gr, gr_ok = self._select_best_split_candidate(
                            meta["ctx"]["joined_atoms"],
                            all_cands[c0:c1],
                            cand_energies[c0:c1],
                            cand_graphs[c0:c1],
                            meta["target_nx_signature"],
                            exclude_atoms=prev_endpoint,
                        )
                        if chosen_at is None or not gr_ok:
                            continue
                        regen_orig_idx.append(b)
                        regen_rxns.append(rxn)
                        if target_side == "fs":
                            regen_is.append(raw_is_list[b])
                            regen_fs.append(chosen_at)
                        else:
                            regen_is.append(chosen_at)
                            regen_fs.append(raw_fs_list[b])
                        regen_frags.append(frag_groups_list[b])
                        regen_fs_ok.append(True)
                        regen_is_sigs.append(is_sigs[b])
                        regen_fs_sigs.append(fs_sigs[b])
                        regen_graphs.append(chosen_gr)
                        regen_sides.append(target_side)

                    if regen_rxns:
                        regen_results = self._run_ts_pipeline_once(
                            regen_rxns,
                            regen_is,
                            regen_fs,
                            regen_frags,
                            regen_fs_ok,
                            regen_is_sigs,
                            regen_fs_sigs,
                            regenerated=True,
                            hungarian_mode="fragment_constrained",
                        )
                        for orig_b, r_new, gr_new, side in zip(
                            regen_orig_idx, regen_results, regen_graphs, regen_sides
                        ):
                            old_v = results[orig_b]["ts_validation"]
                            new_v = r_new["ts_validation"]
                            better = new_v["is_verified"] or (
                                len(new_v["failure_reasons"]) < len(old_v["failure_reasons"])
                            )
                            if better:
                                results[orig_b] = r_new
                                rxn = valid_rxns[orig_b]
                                if side == "fs":
                                    rxn.fs_atoms = r_new["fs_atoms"].copy()
                                    rxn.fs_graph = gr_new
                                else:
                                    rxn.is_atoms = r_new["is_atoms"].copy()
                                    rxn.is_graph = gr_new

        # 5.1 IRC intermediate endpoint restart for one-sided shifted IRC failures
        if not reuse_states:
            self._run_irc_intermediate_restart_batched(
                results, valid_rxns, frag_groups_list, is_sigs, fs_sigs
            )

        # 5.2 Alternative relaxed IS conformer regeneration for stubborn failures
        if self.regenerate_failed_endpoints and not reuse_states:
            self._run_is_conformer_regen_batched(results, valid_rxns, is_sigs, fs_sigs)

        # 5.5 Extend IRC-connected, negative-curvature but force-unconverged TSs via L-BFGS Dimer
        self._extend_unconverged_ts_batched(results, is_sigs, fs_sigs)

        # 6. Batched adsorbate vibrations, multi-stage v2-kick / bond-scan rescue, quasi-1st-order & thermo
        self._attach_vibrations_and_thermo_batched(
            results, is_sigs, fs_sigs, valid_rxns=valid_rxns
        )

        # 7. Write final verified/annotated results onto CARE reaction objects
        for rxn, res in zip(valid_rxns, results):
            rxn.neb_images = res["neb_images"]
            rxn.neb_energies = res["neb_energies"]
            rxn.ts_atoms = res["ts_atoms"]
            rxn.ts_validation = res["ts_validation"]
            rxn.thermo = res.get("thermo")
            rxn.e_ts = self._calc_ts_energy(float(res["ts_energy"]), rxn)

        self._clear_cuda_cache()


def is_reaction_ts_verified(
    rxn: ElementaryReaction, *, include_barrierless: bool = True
) -> bool:
    """Return True iff ``rxn`` is safe for downstream kinetic/CFD export."""
    if not rxn.requires_neb:
        return True
    val = getattr(rxn, "ts_validation", None)
    if not isinstance(val, dict) or not val.get("is_verified", False):
        return False
    if not include_barrierless and val.get("status") == "barrierless_candidate":
        return False
    return True


def filter_verified_reactions(
    reactions: Sequence[ElementaryReaction],
    *,
    include_barrierless: bool = True,
    include_non_neb: bool = True,
) -> list[ElementaryReaction]:
    """Filter a sequence of reactions to those with verified TS barriers."""
    out: list[ElementaryReaction] = []
    for rxn in reactions:
        if not rxn.requires_neb:
            if include_non_neb:
                out.append(rxn)
        elif is_reaction_ts_verified(rxn, include_barrierless=include_barrierless):
            out.append(rxn)
    return out


def summarize_ts_validation(reactions: Sequence[ElementaryReaction]) -> dict[str, int]:
    """Summarize TS validation status counts across a sequence of reactions."""
    neb_rxns = [r for r in reactions if r.requires_neb]
    counts = {
        "total_neb": len(neb_rxns),
        "verified": 0,
        "barrierless_candidate": 0,
        "unverified": 0,
        "failed": 0,
        "not_validated": 0,
    }
    for r in neb_rxns:
        val = getattr(r, "ts_validation", None)
        if not isinstance(val, dict):
            counts["not_validated"] += 1
        else:
            st = str(val.get("status", "unverified"))
            counts[st if st in counts else "unverified"] += 1
    return counts
