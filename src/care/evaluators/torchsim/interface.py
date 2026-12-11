"""TorchSim batched evaluator interface for CARE.

Accelerates single-point calculations (``torch_sim.static``), structural
relaxations (``torch_sim.optimize``), and NEB transition-state searches
(``torch_sim.workflows.neb.run_neb``) using TorchSim's native batching and
standard AutoBatchers (``BinningAutoBatcher`` / ``InFlightAutoBatcher``).
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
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
    _prepare_split_context,
)
from care.crn.utils.graph import (
    atoms_to_graph,
    connectivity_signature,
    is_adsorbate_fragmented,
)
from care.evaluators import UniversalEvaluator
from care.evaluators.torchsim.fire2_neb import run_fire2_neb
from care.evaluators.torchsim.idpp import interpolate_idpp_batched, unwrap_fs_to_is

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
        neb_optimizer: Optional[Union[str, "Optimizer"]] = "fire",
        interpolation_method: str = "idpp",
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

        opt_str = optimizer.name if isinstance(optimizer, Optimizer) else str(optimizer)
        super().__init__(
            optimizer=opt_str,
            interpolation_method=interpolation_method,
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
        if self._disk_cache_enabled():
            self._load_disk_scaler_cache()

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
            f"optimizer={self._resolve_ts_optimizer().name}, "
            f"neb_optimizer={neb_opt_name}, "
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
            opt = self.neb_optimizer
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

            self._run_relax_batch(batch_atoms)

            split_graphs = self._atoms_to_graphs_parallel(
                [(t["ctx"]["split_atoms"], t["ctx"]["atom_tags_array"]) for t in still_trying],
                filter=False,
            )

            next_tasks: list[dict[str, Any]] = []
            for task, split_graph in zip(still_trying, split_graphs):
                ctx = task["ctx"]
                split_atoms = ctx["split_atoms"]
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

    def _build_neb_bands(
        self, is_list: list[Atoms], fs_list: list[Atoms]
    ) -> "ts.SimState":
        """Build batched NEB ``SimState`` using linear, batched GPU/CPU IDPP, or ASE fallback."""
        method = str(self.interpolation_method).strip().lower()
        n_bands = len(is_list)
        n_per_band = self.num_images + 2

        if method in {"linear", "idpp"}:
            initial_state = self._atoms_list_to_state(is_list, include_constraints=True)
            final_state = self._atoms_list_to_state(fs_list, include_constraints=True)
            bands = interpolate_path(initial_state, final_state, self.num_images)
            if method == "idpp":
                bands = interpolate_idpp_batched(
                    bands,
                    is_list,
                    self.num_images,
                    fmax=self.idpp_fmax,
                    steps=self.idpp_steps,
                )
            return bands

        all_band_atoms: list[Atoms] = []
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
        return bands

    def _resolve_fire2_model_scaler(
        self, bands: "ts.SimState", *, n_per_band: int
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

        # Unwrap ALL atoms of fs_atoms to MIC-closest image of is_atoms so non-MIC
        # NEB spring forces never see spurious periodic jumps, then snap fixed atoms
        # bit-exactly to avoid float32 wrapping discrepancies.
        is_list: list[Atoms] = []
        fs_list: list[Atoms] = []
        valid_rxns: list[ElementaryReaction] = []
        for rxn in ready_rxns:
            if rxn.is_atoms is None or rxn.fs_atoms is None:
                continue
            is_copy = rxn.is_atoms.copy()
            fs_unwrapped = unwrap_fs_to_is(is_copy, rxn.fs_atoms)
            fs_aligned = _align_fixed_atoms_mic(is_copy, fs_unwrapped)
            is_list.append(is_copy)
            fs_list.append(fs_aligned)
            valid_rxns.append(rxn)

        if not valid_rxns:
            return

        if not (math.isfinite(self.k) and self.k >= 0):
            raise ValueError(f"k must be finite and >= 0, got {self.k}")
        if not (math.isfinite(self.fmax) and self.fmax > 0):
            raise ValueError(f"fmax must be finite and positive, got {self.fmax}")
        if self.num_images < 1:
            raise ValueError(f"num_images must be >= 1, got {self.num_images}")

        n_per_band = self.num_images + 2
        n_bands = len(valid_rxns)

        # 3. Single-point NEB path evaluation when max_steps == 0 or single_point=True
        if self.single_point or self.max_steps <= 0:
            bands = self._build_neb_bands(is_list, fs_list)
            positions_np = bands.positions.detach().cpu().numpy()
            all_band_atoms: list[Atoms] = []
            atom_offset = 0
            for rxn_idx in range(n_bands):
                template = is_list[rxn_idx]
                n_atoms = len(template)
                for _ in range(n_per_band):
                    frame = template.copy()
                    frame.set_positions(positions_np[atom_offset : atom_offset + n_atoms])
                    all_band_atoms.append(frame)
                    atom_offset += n_atoms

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

        bands = self._build_neb_bands(is_list, fs_list)

        ep_energies: Optional[torch.Tensor] = None
        if self.cache_neb_endpoints:
            # Evaluate frozen IS/FS endpoints once in a single batched pass and
            # attach their energies as a per-system extra so step 0, OOM probes,
            # and all NEB steps evaluate only the movable images.
            ep_results = self._run_static_batch(
                is_list + fs_list, attach_calculator=False
            )
            ep_energies = torch.zeros(
                bands.n_systems, device=self._torch_device, dtype=self.dtype
            )
            is_energies = torch.tensor(
                [float(r["energy"]) for r in ep_results[:n_bands]],
                device=self._torch_device,
                dtype=self.dtype,
            )
            fs_energies = torch.tensor(
                [float(r["energy"]) for r in ep_results[n_bands:]],
                device=self._torch_device,
                dtype=self.dtype,
            )
            ep_energies[0::n_per_band] = is_energies
            ep_energies[n_per_band - 1 :: n_per_band] = fs_energies
            bands._system_extras[_CachedEndpointNEBModel.ENDPOINT_EXTRA_KEY] = ep_energies

        if neb_opt == "fire2":
            fire2_kw = dict(neb_opt_kw)
            two_stage_reg = fire2_kw.pop("two_stage_regular_fmax", None)
            fixed_climber = bool(fire2_kw.pop("fixed_climber", two_stage_reg is not None))
            model_scaler = self._resolve_fire2_model_scaler(bands, n_per_band=n_per_band)
            final_pos, final_e = run_fire2_neb(
                bands,
                self.model,
                is_list,
                n_images=self.num_images,
                spring_constant=self.k,
                climb=self.climb,
                fmax=self.fmax,
                max_steps=self.max_steps,
                endpoint_energies=ep_energies,
                cache_endpoints=self.cache_neb_endpoints,
                max_model_scaler=model_scaler,
                memory_scales_with=self.memory_scales_with,
                cutoff=self.cutoff,
                two_stage_regular_fmax=two_stage_reg,
                fixed_climber=fixed_climber,
                fire2_kwargs=fire2_kw,
            )
            positions_np = final_pos.detach().cpu().numpy()
            energies_np = final_e.detach().cpu().numpy().reshape(-1)
        else:
            if self.cache_neb_endpoints:
                neb_model: ModelInterface = _CachedEndpointNEBModel(
                    self.model, spring_constant=self.k, climb=self.climb
                )
                neb_op_kind: Any = ("neb_cached", self.num_images)
            else:
                neb_model = _NEBModel(
                    self.model, spring_constant=self.k, climb=self.climb
                )
                neb_op_kind = ("neb_std", self.num_images)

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
                    self._compute_batch_scaler_stats(bands, group_size=n_per_band)
                )
                cached_scaler = self._lookup_cached_scaler(
                    op_kind=neb_op_kind,
                    regime_key=regime_key,
                    max_group_scaler=max_g_scaler,
                    total_scaler=total_sc,
                    neb_num_images=self.num_images if self.cache_neb_endpoints else None,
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
                max_steps=self.max_steps,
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
