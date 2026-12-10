"""TorchSim batched evaluator interface for CARE.

Accelerates single-point calculations (``torch_sim.static``), structural
relaxations (``torch_sim.optimize``), and NEB transition-state searches
(``torch_sim.workflows.neb.run_neb``) using TorchSim's native batching and
standard AutoBatchers (``BinningAutoBatcher`` / ``InFlightAutoBatcher``).
"""

from collections.abc import Sequence
import math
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
    _prepare_split_context,
)
from care.crn.utils.graph import (
    atoms_to_graph,
    connectivity_signature,
    is_adsorbate_fragmented,
)
from care.evaluators import UniversalEvaluator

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
    from torch_sim.workflows.neb import _NEBModel, interpolate_path, run_neb

    TORCHSIM_AVAILABLE = True
except ImportError:
    TORCHSIM_AVAILABLE = False
    DEFAULT_OOM_ERROR_MESSAGES = ("out of memory", "Failed to allocate")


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
        >>> evaluator = TorchSimEvaluator(model=model, optimizer="fire", autobatch=True)
    """

    def __init__(
        self,
        model: "ModelInterface",
        optimizer: Union[str, "Optimizer"] = "fire",
        autobatch: bool = True,
        max_memory_padding: float = 0.7,
        neb_optimizer: Optional[Union[str, "Optimizer"]] = None,
        memory_scales_with: Optional[str] = None,
        cutoff: Optional[float] = None,
        max_memory_scaler: Optional[float] = None,
        memory_scaling_factor: float = 1.6,
        max_atoms_to_try: int = 500_000,
        oom_error_message: Optional[Union[str, Sequence[str]]] = None,
        steps_between_swaps: int = 5,
        neb_steps_between_swaps: int = 1,
        single_point: bool = False,
        adsorbate_domain: Optional[Sequence[str]] = None,
        surface_domain: Optional[Sequence[str]] = None,
        pbar: bool = False,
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

        opt_str = optimizer.name if isinstance(optimizer, Optimizer) else str(optimizer)
        super().__init__(optimizer=opt_str, **kwargs)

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
            _parse_ts_optimizer(neb_optimizer) if neb_optimizer is not None else None
        )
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
        self.oom_error_message = (
            DEFAULT_OOM_ERROR_MESSAGES if oom_error_message is None else oom_error_message
        )
        self.steps_between_swaps = int(steps_between_swaps)
        self.neb_steps_between_swaps = int(neb_steps_between_swaps)
        self.single_point = bool(single_point)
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

    def __repr__(self) -> str:
        return (
            f"TorchSimEvaluator({self.model.__class__.__name__}, "
            f"optimizer={self._resolve_ts_optimizer().name}, "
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

    def _resolve_neb_optimizer(self) -> "Optimizer":
        if self.neb_optimizer is not None:
            opt = self.neb_optimizer
        else:
            opt = self._resolve_ts_optimizer()
        if opt not in {Optimizer.fire, Optimizer.gradient_descent}:
            warnings.warn(
                f"TorchSim NEB supports only FIRE and gradient_descent (got '{opt.name}'); "
                "using FIRE for NEB.",
                stacklevel=3,
            )
            return Optimizer.fire
        return opt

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
            batcher = self._make_static_autobatcher(
                len(bucket_atoms),
                scaler_override=scaler_override,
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

    def _run_relax_batch(
        self,
        atoms_list: list[Atoms],
        *,
        scaler_override: Optional[float] = None,
    ) -> tuple[list[float], Optional[float]]:
        """Relax a batch of ASE Atoms in-place and return (energies, estimated_scaler)."""
        if not atoms_list:
            return [], scaler_override

        if self.single_point or self.max_steps <= 0:
            sp_results = self._run_static_batch(
                atoms_list,
                attach_calculator=not self.del_traj,
                scaler_override=scaler_override,
            )
            return [r["energy"] for r in sp_results], self.last_max_memory_scaler

        energies: list[Optional[float]] = [None] * len(atoms_list)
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

        if free_indices:
            free_atoms_all = [atoms_list[i] for i in free_indices]
            buckets = self._split_by_scaler_regime(
                free_atoms_all, scaler_override=estimated_scaler
            )
            eff_swaps = max(1, min(self.steps_between_swaps, self.max_steps))
            if self.max_steps % eff_swaps != 0 and self.max_steps < 20:
                eff_swaps = 1

            for bucket_local_indices in buckets:
                bucket_orig_indices = [free_indices[i] for i in bucket_local_indices]
                bucket_atoms = [atoms_list[i] for i in bucket_orig_indices]
                state = self._atoms_list_to_state(bucket_atoms, include_constraints=True)
                bucket_scaler_override = estimated_scaler if len(buckets) == 1 else None
                batcher = self._make_optimize_autobatcher(
                    len(bucket_atoms),
                    scaler_override=bucket_scaler_override,
                    total_atoms=state.n_atoms,
                )

                final_state = ts.optimize(
                    state,
                    self.model,
                    optimizer=self._resolve_ts_optimizer(),
                    convergence_fn=generate_force_convergence_fn(self.fmax),
                    max_steps=self.max_steps,
                    steps_between_swaps=eff_swaps,
                    autobatcher=batcher,
                    pbar=self.pbar,
                    init_kwargs=self.init_kwargs or None,
                    **self.optimizer_kwargs,
                )
                if isinstance(batcher, InFlightAutoBatcher):
                    self.last_max_memory_scaler = batcher.max_memory_scaler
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
                    if not self.del_traj:
                        sp_kw: dict[str, Any] = {"energy": e_val}
                        if forces_np is not None:
                            sp_kw["forces"] = forces_np[atom_offset : atom_offset + n_atoms]
                        atoms.calc = SinglePointCalculator(atoms, **sp_kw)
                    else:
                        atoms.calc = None
                    atom_offset += n_atoms

            self._clear_cuda_cache()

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
        slab_scaler_cache: Optional[float] = None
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
            batch_energies, slab_scaler_cache = self._run_relax_batch(
                batch_atoms, scaler_override=slab_scaler_cache
            )

            for (tracker, cand_idx, adsorption), current_energy in zip(
                pending_meta, batch_energies
            ):
                tracker["last_attempt_energy"] = current_energy
                g = atoms_to_graph(
                    adsorption,
                    atom_tags=adsorption.get_array("atom_tags"),
                    surface_order=-1,
                    filter=True,
                )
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

    def _prepare_reaction_states_batch(
        self, reactions: list[ElementaryReaction], *, reuse_states: bool = False
    ) -> list[ElementaryReaction]:
        """Prepare IS/FS endpoints for NEB reactions, batching split-state relaxations."""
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
                        rxn.get_is()
                        joined_species = [
                            inter
                            for inter in list(rxn.reactants)
                            if isinstance(inter, AdsorbedSpecies)
                        ][0]
                        target_nx = _build_fragment_nx(rxn.stoic, list(rxn.products))
                        target_side = "fs"
                    else:
                        rxn.get_fs()
                        joined_species = [
                            inter
                            for inter in list(rxn.products)
                            if isinstance(inter, AdsorbedSpecies)
                        ][0]
                        target_nx = _build_fragment_nx(rxn.stoic, list(rxn.reactants))
                        target_side = "is"

                    ctx = _prepare_split_context(
                        joined_species=joined_species,
                        target_nx_signature=connectivity_signature(target_nx),
                        bond=tuple(rxn.r_type.split("-")),
                        evaluator=self,
                    )
                    split_tasks.append(
                        {
                            "reaction": rxn,
                            "target_side": target_side,
                            "ctx": ctx,
                            "increment": 0.0,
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
        split_scaler_cache: Optional[float] = None
        while active_tasks:
            still_trying: list[dict[str, Any]] = []
            batch_atoms: list[Atoms] = []

            for task in active_tasks:
                if task["increment"] >= 3.0:
                    rxn = task["reaction"]
                    direction = task["ctx"]["direction"]
                    print(
                        f"{rxn.repr_hr}: Maximum increment reached "
                        f"({task['increment']}); displacement vector: {direction}"
                    )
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

            _, split_scaler_cache = self._run_relax_batch(
                batch_atoms, scaler_override=split_scaler_cache
            )

            next_tasks: list[dict[str, Any]] = []
            for task in still_trying:
                ctx = task["ctx"]
                split_atoms = ctx["split_atoms"]
                split_graph = atoms_to_graph(
                    split_atoms, ctx["atom_tags_array"], surface_order=-1, filter=False
                )
                if is_adsorbate_fragmented(split_graph):
                    split_atoms.calc = None
                    rxn = task["reaction"]
                    if task["target_side"] == "fs":
                        rxn.fs_atoms = split_atoms
                        rxn.fs_graph = split_graph
                    else:
                        rxn.is_atoms = split_atoms
                        rxn.is_graph = split_graph
                    ready_reactions.append(rxn)
                else:
                    task["increment"] += 0.5
                    next_tasks.append(task)
            active_tasks = next_tasks

        # Preserve original reaction order
        order_map = {id(rxn): idx for idx, rxn in enumerate(reactions)}
        ready_reactions.sort(key=lambda r: order_map[id(r)])
        return ready_reactions

    def _eval_reaction(self, reaction: ElementaryReaction, **kwargs) -> None:
        self._eval_reaction_batch([reaction], **kwargs)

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

        # Align fixed atoms under MIC so float32 wrapping never causes mismatch
        is_list: list[Atoms] = []
        fs_list: list[Atoms] = []
        valid_rxns: list[ElementaryReaction] = []
        for rxn in ready_rxns:
            if rxn.is_atoms is None or rxn.fs_atoms is None:
                continue
            is_copy = rxn.is_atoms.copy()
            fs_aligned = _align_fixed_atoms_mic(is_copy, rxn.fs_atoms)
            is_list.append(is_copy)
            fs_list.append(fs_aligned)
            valid_rxns.append(rxn)

        if not valid_rxns:
            return

        n_per_band = self.num_images + 2
        n_bands = len(valid_rxns)

        # 3. Single-point NEB path evaluation when max_steps == 0 or single_point=True
        if self.single_point or self.max_steps <= 0:
            all_band_atoms: list[Atoms] = []
            if self.interpolation_method == "linear":
                initial_state = self._atoms_list_to_state(is_list, include_constraints=True)
                final_state = self._atoms_list_to_state(fs_list, include_constraints=True)
                bands = interpolate_path(initial_state, final_state, self.num_images)
                positions_np = bands.positions.detach().cpu().numpy()
                atom_offset = 0
                for rxn_idx in range(n_bands):
                    template = is_list[rxn_idx]
                    n_atoms = len(template)
                    for _ in range(n_per_band):
                        frame = template.copy()
                        frame.set_positions(positions_np[atom_offset : atom_offset + n_atoms])
                        all_band_atoms.append(frame)
                        atom_offset += n_atoms
            else:
                for is_at, fs_at in zip(is_list, fs_list):
                    imgs = (
                        [is_at.copy()]
                        + [is_at.copy() for _ in range(self.num_images)]
                        + [fs_at.copy()]
                    )
                    neb_interp = NEB(imgs)
                    neb_interp.interpolate(
                        method=self.interpolation_method, mic=True, apply_constraint=True
                    )
                    all_band_atoms.extend(imgs)

            sp_results = self._run_static_batch(
                all_band_atoms, attach_calculator=not self.del_traj
            )
            for rxn_idx, rxn in enumerate(valid_rxns):
                start = rxn_idx * n_per_band
                end = start + n_per_band
                frames = all_band_atoms[start:end]
                energies = [float(r["energy"]) for r in sp_results[start:end]]
                rxn.neb_images = frames
                rxn.neb_energies = energies
                rxn.e_ts = self._calc_ts_energy(max(energies), rxn)
            return

        # 4. Batched TorchSim NEB optimization across all bands simultaneously
        neb_opt = self._resolve_neb_optimizer()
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

        eff_swaps = max(1, min(self.neb_steps_between_swaps, self.max_steps))

        total_band_atoms = sum(len(a) for a in is_list) * n_per_band

        if self.interpolation_method == "linear":
            initial_state = self._atoms_list_to_state(is_list, include_constraints=True)
            final_state = self._atoms_list_to_state(fs_list, include_constraints=True)
            batcher = self._make_optimize_autobatcher(
                n_bands, total_atoms=total_band_atoms
            )
            final_bands = run_neb(
                initial_state,
                final_state,
                self.model,
                n_images=self.num_images,
                spring_constant=self.k,
                climb=self.climb,
                fmax=self.fmax,
                optimizer=neb_opt,
                max_steps=self.max_steps,
                steps_between_swaps=eff_swaps,
                autobatcher=batcher,
                pbar=self.pbar,
                init_kwargs=neb_init_kw or None,
                **neb_opt_kw,
            )
        else:
            all_band_atoms = []
            for is_at, fs_at in zip(is_list, fs_list):
                imgs = (
                    [is_at.copy()]
                    + [is_at.copy() for _ in range(self.num_images)]
                    + [fs_at.copy()]
                )
                neb_interp = NEB(imgs)
                neb_interp.interpolate(
                    method=self.interpolation_method, mic=True, apply_constraint=True
                )
                all_band_atoms.extend(imgs)

            bands = self._atoms_list_to_state(all_band_atoms, include_constraints=True)
            bands.group_idx = torch.arange(
                n_bands, device=self._torch_device, dtype=torch.long
            ).repeat_interleave(n_per_band)
            neb_model = _NEBModel(
                self.model, spring_constant=self.k, climb=self.climb
            )
            batcher = self._make_optimize_autobatcher(
                n_bands, model=neb_model, total_atoms=total_band_atoms
            )
            final_bands = ts.optimize(
                bands,
                neb_model,
                optimizer=neb_opt,
                convergence_fn=generate_force_convergence_fn(self.fmax),
                max_steps=self.max_steps,
                steps_between_swaps=eff_swaps,
                autobatcher=batcher,
                pbar=self.pbar,
                init_kwargs=neb_init_kw or None,
                **neb_opt_kw,
            )

        if isinstance(batcher, InFlightAutoBatcher):
            self.last_max_memory_scaler = batcher.max_memory_scaler

        positions_np = final_bands.positions.detach().cpu().numpy()
        energies_np = final_bands.energy.detach().cpu().numpy().reshape(-1)

        atom_offset = 0
        sys_offset = 0
        for rxn_idx, rxn in enumerate(valid_rxns):
            template = is_list[rxn_idx]
            n_atoms = len(template)
            final_frames: list[Atoms] = []
            final_energies: list[float] = []
            for _ in range(n_per_band):
                frame = template.copy()
                frame.set_positions(positions_np[atom_offset : atom_offset + n_atoms])
                frame.calc = None
                final_frames.append(frame)
                final_energies.append(float(energies_np[sys_offset]))
                atom_offset += n_atoms
                sys_offset += 1

            rxn.neb_images = final_frames
            rxn.neb_energies = final_energies
            rxn.e_ts = self._calc_ts_energy(max(final_energies), rxn)

        self._clear_cuda_cache()
