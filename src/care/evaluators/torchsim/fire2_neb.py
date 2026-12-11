"""ALCHEMI-inspired group-aware FIRE2 optimizer for batched TorchSim NEB.

Uses ``nvalchemiops.torch.fire2.fire2_step_coord`` on CUDA when available, and
falls back to an algebraically equivalent pure-PyTorch FIRE2 implementation on
CPU or when ``nvalchemiops`` is not installed. Default hyperparameters follow
NVIDIA ALCHEMI Toolkit's NEB-tuned FIRE2 settings (``maxstep=0.1``, ``dt=0.04``,
``delaystep=20``, ``tmax=0.055``, ``tmin=0.0075``, ``alpha0=0.25``).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, Optional

from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
import numpy as np
import torch
import torch_sim as ts
from torch_sim.autobatching import calculate_memory_scalers
from torch_sim.models.interface import ModelInterface


ALCHEMI_NEB_FIRE2_DEFAULTS: dict[str, Any] = {
    "dt": 0.04,
    "maxstep": 0.1,
    "delaystep": 20,
    "dtgrow": 1.1,
    "dtshrink": 0.5,
    "alphashrink": 0.99,
    "alpha0": 0.25,
    "tmax": 0.055,
    "tmin": 0.0075,
}


def _fixed_indices(atoms: Atoms) -> list[int]:
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixAtoms):
            fixed.update(int(i) for i in constraint.index)
    return sorted(fixed)


def _neb_forces_per_band_climb(
    state: "ts.SimState",
    energy: torch.Tensor,
    forces: torch.Tensor,
    *,
    spring_constant: float,
    climber_sys_idx: torch.Tensor,
    var_spring_range: Optional[tuple[float, float]] = None,
    barrierless_guard: bool = True,
    return_details: bool = False,
) -> Any:
    """Improved-tangent NEB forces with per-band climbing-image, variable springs & barrierless guard.

    ``climber_sys_idx`` has shape ``(n_groups,)``; entries ``>= 0`` select that
    system index as the climbing image, while ``< 0`` runs regular NEB.
    Supports heterogeneous image counts per band natively via ``state.group_idx``.
    """
    system_idx, group_idx = state.system_idx, state.group_idx
    n_systems, n_atoms = state.n_systems, state.n_atoms
    n_groups = int(group_idx.max().item()) + 1 if n_systems > 0 else 0
    system_range = torch.arange(n_systems, device=state.device)
    is_endpoint = torch.ones(n_systems, dtype=torch.bool, device=state.device)
    if n_systems > 2:
        is_endpoint[1:-1] = (group_idx[1:-1] != group_idx[:-2]) | (
            group_idx[1:-1] != group_idx[2:]
        )

    stride = state.n_atoms_per_system[system_idx]
    atom_range = torch.arange(n_atoms, device=state.device)
    positions = state.positions
    dr_minus = positions - positions[(atom_range - stride).clamp(min=0)]
    dr_plus = positions[(atom_range + stride).clamp(max=n_atoms - 1)] - positions
    e_prev = energy[(system_range - 1).clamp(min=0)]
    e_next = energy[(system_range + 1).clamp(max=n_systems - 1)]
    de_minus = energy - e_prev
    de_plus = e_next - energy

    def system_sum(atom_values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(n_systems, device=state.device, dtype=state.dtype).index_add(
            0, system_idx, atom_values.sum(dim=-1)
        )

    de_max = torch.maximum(de_plus.abs(), de_minus.abs())
    de_min = torch.minimum(de_plus.abs(), de_minus.abs())
    rising = (de_plus + de_minus) > 0
    uphill = (de_plus > 0) & (de_minus > 0)
    downhill = (de_plus < 0) & (de_minus < 0)
    weight_plus = torch.where(rising, de_max, de_min)
    weight_plus = weight_plus.masked_fill(uphill, 1.0).masked_fill(downhill, 0.0)
    weight_minus = torch.where(rising, de_min, de_max)
    weight_minus = weight_minus.masked_fill(downhill, 1.0).masked_fill(uphill, 0.0)

    tangent = (
        weight_plus[system_idx, None] * dr_plus
        + weight_minus[system_idx, None] * dr_minus
    )
    tangent_norm = system_sum(tangent * tangent).sqrt()
    tangent = (
        tangent / tangent_norm.clamp(min=torch.finfo(state.dtype).eps)[system_idx, None]
    )

    force_along_tangent = system_sum(forces * tangent)
    d_plus_norm = system_sum(dr_plus * dr_plus).sqrt()
    d_minus_norm = system_sum(dr_minus * dr_minus).sqrt()

    # Endpoint reference energy E_ref = max(E_IS, E_FS) and barrier presence per band
    ep_e = energy.masked_fill(~is_endpoint, -torch.inf)
    e_ref_band = torch.full(
        (n_groups,), -torch.inf, device=state.device, dtype=state.dtype
    ).scatter_reduce(0, group_idx, ep_e, reduce="amax")
    int_e = energy.masked_fill(is_endpoint, -torch.inf)
    interior_max = torch.full(
        (n_groups,), -torch.inf, device=state.device, dtype=state.dtype
    ).scatter_reduce(0, group_idx, int_e, reduce="amax")
    has_barrier = interior_max > (e_ref_band + 1e-3)

    if var_spring_range is not None:
        k_min, k_max = float(var_spring_range[0]), float(var_spring_range[1])
        e_max_band = torch.maximum(interior_max, e_ref_band)
        e_link_plus = torch.maximum(energy, e_next)
        e_link_minus = torch.maximum(energy, e_prev)
        denom = (e_max_band[group_idx] - e_ref_band[group_idx]).clamp(min=1e-4)
        alpha_p = ((e_max_band[group_idx] - e_link_plus) / denom).clamp(min=0.0, max=1.0)
        alpha_m = ((e_max_band[group_idx] - e_link_minus) / denom).clamp(min=0.0, max=1.0)
        k_plus = torch.where(
            has_barrier[group_idx] & (e_link_plus > e_ref_band[group_idx]),
            k_max - (k_max - k_min) * alpha_p,
            torch.full_like(alpha_p, k_min),
        )
        k_minus = torch.where(
            has_barrier[group_idx] & (e_link_minus > e_ref_band[group_idx]),
            k_max - (k_max - k_min) * alpha_m,
            torch.full_like(alpha_m, k_min),
        )
        spring = k_plus * d_plus_norm - k_minus * d_minus_norm
    else:
        spring = spring_constant * (d_plus_norm - d_minus_norm)

    tangent_coeff = spring - force_along_tangent

    is_climber = (climber_sys_idx[group_idx] == system_range) & (~is_endpoint)
    if barrierless_guard:
        is_climber = is_climber & has_barrier[group_idx]
    tangent_coeff = torch.where(is_climber, -2.0 * force_along_tangent, tangent_coeff)

    neb = forces + tangent_coeff[system_idx, None] * tangent
    neb = neb.masked_fill(is_endpoint[system_idx, None], 0.0)
    if return_details:
        return neb, tangent, has_barrier, is_climber
    return neb


def _fire2_step_pure_torch(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    forces: torch.Tensor,
    band_slices: list[tuple[int, int]],
    alpha_list: list[float],
    dt_list: list[float],
    nsteps_list: list[int],
    *,
    delaystep: int,
    dtgrow: float,
    dtshrink: float,
    alphashrink: float,
    alpha0: float,
    tmax: float,
    tmin: float,
    maxstep: float,
) -> None:
    """Exact pure-PyTorch FIRE2 update matching ``nvalchemiops.torch.fire2``."""
    for local_i, (a0, a1) in enumerate(band_slices):
        p = positions[a0:a1]
        v = velocities[a0:a1]
        f = forces[a0:a1]
        dt_old = dt_list[local_i]
        alpha_old = alpha_list[local_i]
        n_inc = nsteps_list[local_i]

        v_upd = v + f * dt_old
        vf = float((v_upd * f).sum().item())
        vv = float((v_upd * v_upd).sum().item())
        ff = float((f * f).sum().item())

        if vf > 0.0:
            n_inc += 1
            if n_inc > delaystep:
                dt_new = min(dtgrow * dt_old, tmax)
                alpha_new = alpha_old * alphashrink
            else:
                dt_new = dt_old
                alpha_new = alpha_old
        else:
            n_inc = 0
            dt_new = max(dtshrink * dt_old, tmin)
            alpha_new = alpha0

        ratio = math.sqrt(vv / ff) if ff > 0.0 else 0.0
        v_mix = (1.0 - alpha_new) * v_upd + (alpha_new * ratio) * f

        if vf <= 0.0:
            step = (-0.5 * dt_new) * v_mix
        else:
            step = dt_new * v_mix

        max_norm = float(torch.linalg.vector_norm(step, dim=-1).max().item())
        inv = min(1.0, maxstep / max_norm) if max_norm > 0.0 else 1.0

        positions[a0:a1] = p + step * inv
        if vf <= 0.0:
            velocities[a0:a1].zero_()
        else:
            velocities[a0:a1] = v_mix

        dt_list[local_i] = dt_new * inv
        alpha_list[local_i] = alpha_new
        nsteps_list[local_i] = n_inc


class _GroupedNEBFIRE2:
    """Group-aware FIRE2 stepper for batched NEB bands."""

    def __init__(
        self,
        n_groups: int,
        group_atom_counts: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
        use_nvalchemiops: bool = True,
        **kwargs: Any,
    ) -> None:
        cfg = dict(ALCHEMI_NEB_FIRE2_DEFAULTS)
        for k, v in kwargs.items():
            if k in cfg and v is not None:
                cfg[k] = v

        self._nvalchemi_step = None
        if use_nvalchemiops and device.type == "cuda":
            try:
                from nvalchemiops.torch.fire2 import fire2_step_coord

                self._nvalchemi_step = fire2_step_coord
            except ImportError:
                self._nvalchemi_step = None

        self.device = device
        self.dtype = dtype
        self.dt0 = float(cfg["dt"])
        self.alpha0 = float(cfg["alpha0"])
        self.params = dict(
            delaystep=int(cfg["delaystep"]),
            dtgrow=float(cfg["dtgrow"]),
            dtshrink=float(cfg["dtshrink"]),
            alphashrink=float(cfg["alphashrink"]),
            alpha0=self.alpha0,
            tmax=float(cfg["tmax"]),
            tmin=float(cfg["tmin"]),
            maxstep=float(cfg["maxstep"]),
        )
        self.states: dict[int, dict[str, Any]] = {
            g: {
                "vel": torch.zeros((group_atom_counts[g], 3), device=device, dtype=dtype),
                "alpha": self.alpha0,
                "dt": self.dt0,
                "nsteps_inc": 0,
            }
            for g in range(n_groups)
        }

    def reset_band(self, orig_band_id: int) -> None:
        st = self.states[orig_band_id]
        st["vel"].zero_()
        st["alpha"] = self.alpha0
        st["dt"] = self.dt0
        st["nsteps_inc"] = 0

    def step_bands(
        self,
        active_orig_ids: list[int],
        positions: torch.Tensor,
        forces: torch.Tensor,
        band_atom_slices: list[tuple[int, int]],
    ) -> torch.Tensor:
        new_pos = positions.clone()
        pos_sub = torch.cat([positions[a0:a1] for a0, a1 in band_atom_slices], dim=0)
        f_sub = torch.cat([forces[a0:a1] for a0, a1 in band_atom_slices], dim=0)
        vel_cat = torch.cat([self.states[g]["vel"] for g in active_orig_ids], dim=0)
        alpha_list = [self.states[g]["alpha"] for g in active_orig_ids]
        dt_list = [self.states[g]["dt"] for g in active_orig_ids]
        nsteps_list = [self.states[g]["nsteps_inc"] for g in active_orig_ids]

        if self._nvalchemi_step is not None:
            alpha_t = torch.tensor(alpha_list, device=self.device, dtype=self.dtype)
            dt_t = torch.tensor(dt_list, device=self.device, dtype=self.dtype)
            nsteps_t = torch.tensor(nsteps_list, device=self.device, dtype=torch.int32)
            batch_idx = torch.cat(
                [
                    torch.full((a1 - a0,), local_i, device=self.device, dtype=torch.int32)
                    for local_i, (a0, a1) in enumerate(band_atom_slices)
                ]
            )
            self._nvalchemi_step(
                pos_sub,
                vel_cat,
                f_sub,
                batch_idx,
                alpha_t,
                dt_t,
                nsteps_t,
                **self.params,
            )
            alpha_list = [float(x) for x in alpha_t.tolist()]
            dt_list = [float(x) for x in dt_t.tolist()]
            nsteps_list = [int(x) for x in nsteps_t.tolist()]
        else:
            sub_slices: list[tuple[int, int]] = []
            off = 0
            for a0, a1 in band_atom_slices:
                n_loc = a1 - a0
                sub_slices.append((off, off + n_loc))
                off += n_loc
            _fire2_step_pure_torch(
                pos_sub,
                vel_cat,
                f_sub,
                sub_slices,
                alpha_list,
                dt_list,
                nsteps_list,
                **self.params,
            )

        sub_off = 0
        for local_i, (orig_id, (a0, a1)) in enumerate(
            zip(active_orig_ids, band_atom_slices)
        ):
            n_loc = a1 - a0
            st = self.states[orig_id]
            new_pos[a0:a1] = pos_sub[sub_off : sub_off + n_loc]
            st["vel"] = vel_cat[sub_off : sub_off + n_loc].clone()
            st["alpha"] = alpha_list[local_i]
            st["dt"] = dt_list[local_i]
            st["nsteps_inc"] = nsteps_list[local_i]
            sub_off += n_loc
        return new_pos


class _GroupedDimerLBFGS:
    """Curvature-guarded batched L-BFGS translator for Improved Dimer (per-band history).

    Uses standard two-loop L-BFGS on each band's effective translation force
    ``F_eff = F - 2(F·n)n`` in ``float64`` for numerical stability. Whenever the
    secant curvature condition ``s·y > 0`` fails (e.g. after a large dimer-axis
    rotation or in a positive-curvature region) or the search direction is not
    aligned with ``F_eff``, that band resets its history and falls back to a
    damped steepest step bounded by ``maxstep``.
    """

    def __init__(
        self,
        n_bands: int,
        *,
        maxstep: float = 0.05,
        memory: int = 10,
        init_scale: float = 0.05,
    ) -> None:
        self.maxstep = float(maxstep)
        self.memory = max(2, int(memory))
        self.init_scale = float(init_scale)
        self.states: list[dict[str, Any]] = [
            {"prev_x": None, "prev_g": None, "s": [], "y": [], "rho": []}
            for _ in range(n_bands)
        ]

    def step_bands(
        self,
        active_orig_ids: list[int],
        pos_cat: torch.Tensor,
        f_cat: torch.Tensor,
        band_atom_slices: list[tuple[int, int]],
    ) -> torch.Tensor:
        new_pos = pos_cat.clone()
        for orig_id, (a0, a1) in zip(active_orig_ids, band_atom_slices):
            st = self.states[orig_id]
            x = pos_cat[a0:a1].detach().to(torch.float64).reshape(-1)
            g = -f_cat[a0:a1].detach().to(torch.float64).reshape(-1)

            if st["prev_x"] is not None:
                s = x - st["prev_x"]
                y = g - st["prev_g"]
                sy = float(torch.dot(s, y).item())
                sn = float(s.norm().item())
                yn = float(y.norm().item())
                if sy > 1e-10 * sn * yn and sy > 1e-14:
                    st["s"].append(s)
                    st["y"].append(y)
                    st["rho"].append(1.0 / sy)
                    if len(st["s"]) > self.memory:
                        st["s"].pop(0)
                        st["y"].pop(0)
                        st["rho"].pop(0)
                else:
                    # Non-positive curvature along effective force -> safe reset
                    st["s"].clear()
                    st["y"].clear()
                    st["rho"].clear()

            # Two-loop recursion for search direction d = -H * g
            q = g.clone()
            m = len(st["s"])
            alphas = [0.0] * m
            for i in range(m - 1, -1, -1):
                a_i = st["rho"][i] * float(torch.dot(st["s"][i], q).item())
                alphas[i] = a_i
                q = q - a_i * st["y"][i]

            if m > 0:
                yy = float(torch.dot(st["y"][-1], st["y"][-1]).item())
                sy_last = 1.0 / st["rho"][-1]
                gamma = float(np.clip(sy_last / max(yy, 1e-14), 0.005, 0.25))
            else:
                gamma = self.init_scale
            r = gamma * q

            for i in range(m):
                beta = st["rho"][i] * float(torch.dot(st["y"][i], r).item())
                r = r + st["s"][i] * (alphas[i] - beta)

            step_vec = -r  # descent along g = -F_eff
            if float(torch.dot(step_vec, -g).item()) <= 0.0:
                st["s"].clear()
                st["y"].clear()
                st["rho"].clear()
                step_vec = -self.init_scale * g

            step_atoms = step_vec.reshape(-1, 3)
            max_atom_disp = float(step_atoms.norm(dim=-1).max().item()) if len(step_atoms) else 0.0
            if max_atom_disp > self.maxstep and max_atom_disp > 1e-12:
                step_atoms = step_atoms * (self.maxstep / max_atom_disp)

            st["prev_x"] = x.clone()
            st["prev_g"] = g.clone()
            new_pos[a0:a1] = pos_cat[a0:a1] + step_atoms.to(
                device=pos_cat.device, dtype=pos_cat.dtype
            )
        return new_pos


def _eval_images_chunked(
    model: ModelInterface,
    state: "ts.SimState",
    ep_energies: Optional[torch.Tensor],
    sys_scalers: list[float],
    max_model_scaler: Optional[float],
    *,
    cache_endpoints: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate active NEB images in VRAM-safe chunks bounded by ``max_model_scaler``."""
    n_systems = state.n_systems
    is_endpoint = torch.ones(n_systems, dtype=torch.bool, device=state.device)
    if n_systems > 2:
        g = state.group_idx
        is_endpoint[1:-1] = (g[1:-1] != g[:-2]) | (g[1:-1] != g[2:])

    if cache_endpoints and ep_energies is not None:
        eval_indices = [i for i in range(n_systems) if not bool(is_endpoint[i].item())]
        full_energy = ep_energies.clone()
    else:
        eval_indices = list(range(n_systems))
        full_energy = torch.zeros(n_systems, device=state.device, dtype=state.dtype)

    full_forces = torch.zeros_like(state.positions)
    if not eval_indices:
        return full_energy, full_forces

    # Partition eval_indices greedily under max_model_scaler (always >= 1 system/chunk)
    chunks: list[list[int]] = []
    if max_model_scaler is None or max_model_scaler <= 0:
        chunks = [eval_indices]
    else:
        cur_chunk: list[int] = []
        cur_sc = 0.0
        for idx in eval_indices:
            sc = sys_scalers[idx]
            if cur_chunk and (cur_sc + sc) > max_model_scaler:
                chunks.append(cur_chunk)
                cur_chunk = [idx]
                cur_sc = sc
            else:
                cur_chunk.append(idx)
                cur_sc += sc
        if cur_chunk:
            chunks.append(cur_chunk)

    for chunk in chunks:
        chunk_mask = torch.zeros(n_systems, dtype=torch.bool, device=state.device)
        chunk_mask[chunk] = True
        atom_mask = chunk_mask[state.system_idx]
        old_to_new = torch.cumsum(chunk_mask.to(torch.long), dim=0) - 1
        sub_state = ts.SimState(
            positions=state.positions[atom_mask],
            masses=state.masses[atom_mask],
            cell=state.cell[chunk_mask],
            pbc=state.pbc[chunk_mask],
            atomic_numbers=state.atomic_numbers[atom_mask],
            system_idx=old_to_new[state.system_idx[atom_mask]],
        )
        out = model(sub_state)
        full_energy[chunk_mask] = out["energy"].to(full_energy.dtype)
        full_forces[atom_mask] = out["forces"].to(full_forces.dtype)

    return full_energy, full_forces


def _eval_plain_chunked(
    model: ModelInterface,
    state: "ts.SimState",
    sys_scalers: list[float],
    max_model_scaler: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a non-grouped ``SimState`` in VRAM-safe chunks bounded by ``max_model_scaler``."""
    n_systems = state.n_systems
    full_energy = torch.zeros(n_systems, device=state.device, dtype=state.dtype)
    full_forces = torch.zeros_like(state.positions)
    if n_systems == 0:
        return full_energy, full_forces

    chunks: list[list[int]] = []
    if max_model_scaler is None or max_model_scaler <= 0:
        chunks = [list(range(n_systems))]
    else:
        cur_chunk: list[int] = []
        cur_sc = 0.0
        for idx, sc in enumerate(sys_scalers):
            if cur_chunk and (cur_sc + sc) > max_model_scaler:
                chunks.append(cur_chunk)
                cur_chunk = [idx]
                cur_sc = sc
            else:
                cur_chunk.append(idx)
                cur_sc += sc
        if cur_chunk:
            chunks.append(cur_chunk)

    for chunk in chunks:
        if len(chunk) == n_systems:
            out = model(state)
            full_energy = out["energy"].detach().to(full_energy.dtype)
            full_forces = out["forces"].detach().to(full_forces.dtype)
        else:
            chunk_mask = torch.zeros(n_systems, dtype=torch.bool, device=state.device)
            chunk_mask[chunk] = True
            atom_mask = chunk_mask[state.system_idx]
            old_to_new = torch.cumsum(chunk_mask.to(torch.long), dim=0) - 1
            sub_state = ts.SimState(
                positions=state.positions[atom_mask],
                masses=state.masses[atom_mask],
                cell=state.cell[chunk_mask],
                pbc=state.pbc[chunk_mask],
                atomic_numbers=state.atomic_numbers[atom_mask],
                system_idx=old_to_new[state.system_idx[atom_mask]],
            )
            out = model(sub_state)
            full_energy[chunk_mask] = out["energy"].detach().to(full_energy.dtype)
            full_forces[atom_mask] = out["forces"].detach().to(full_forces.dtype)
    return full_energy, full_forces


def run_fire2_neb(
    bands: "ts.SimState",
    model: ModelInterface,
    is_list: Sequence[Atoms],
    *,
    n_images: int | Sequence[int],
    spring_constant: float = 0.5,
    climb: bool = True,
    fmax: float = 0.05,
    max_steps: int = 100,
    endpoint_energies: Optional[torch.Tensor] = None,
    cache_endpoints: bool = True,
    max_model_scaler: Optional[float] = None,
    memory_scales_with: str = "n_atoms_x_density",
    cutoff: float = 6.0,
    var_spring_range: Optional[tuple[float, float]] = None,
    barrierless_guard: bool = True,
    two_stage_regular_fmax: Optional[float] = None,
    fixed_climber: bool = False,
    fire2_kwargs: Optional[dict[str, Any]] = None,
    return_diagnostics: bool = False,
) -> Any:
    """Run batched NEB optimization using ALCHEMI-tuned group-aware FIRE2.

    Supports both uniform ``n_images: int`` and heterogeneous per-band
    ``n_images: Sequence[int]`` (e.g. from ``num_images="auto"``), energy-weighted
    variable springs (Henkelman 2000), and barrierless climbing guards.

    Returns ``(final_positions, final_energies)`` by default, or a full diagnostic
    dict when ``return_diagnostics=True``.
    """
    n_bands = len(is_list)
    if isinstance(n_images, int):
        band_n_images = [int(n_images)] * n_bands
    else:
        band_n_images = [int(v) for v in n_images]
        if len(band_n_images) != n_bands:
            raise ValueError(
                f"n_images length ({len(band_n_images)}) must match is_list ({n_bands})"
            )
    band_n_per_band = [ni + 2 for ni in band_n_images]
    device = bands.device
    dtype = bands.dtype

    # Precompute per-system scalers once for VRAM-safe chunking
    all_sys_scalers = (
        calculate_memory_scalers(
            bands, memory_scales_with=memory_scales_with, cutoff=cutoff
        )
        if max_model_scaler is not None and max_model_scaler > 0
        else [1.0] * bands.n_systems
    )
    band_sys_scalers: list[list[float]] = []
    s_cursor = 0
    for n_pb in band_n_per_band:
        band_sys_scalers.append(all_sys_scalers[s_cursor : s_cursor + n_pb])
        s_cursor += n_pb

    band_n_atoms = [len(a) for a in is_list]
    band_total_atoms = [na * n_pb for na, n_pb in zip(band_n_atoms, band_n_per_band)]
    band_fixed_masks: list[torch.Tensor] = []
    for is_at, n_pb in zip(is_list, band_n_per_band):
        na = len(is_at)
        mask = torch.zeros((n_pb, na), device=device, dtype=torch.bool)
        fixed = _fixed_indices(is_at)
        if fixed:
            mask[:, fixed] = True
        mask[0, :] = True
        mask[-1, :] = True
        band_fixed_masks.append(mask.reshape(-1))

    init_pos = bands.positions.detach().clone()
    band_pos: list[torch.Tensor] = []
    band_masses: list[torch.Tensor] = []
    band_Z: list[torch.Tensor] = []
    band_cells: list[torch.Tensor] = []
    band_pbc: list[torch.Tensor] = []
    band_ep_e: list[torch.Tensor] = []
    off = 0
    s_off_init = 0
    for b in range(n_bands):
        na_tot = band_total_atoms[b]
        n_pb = band_n_per_band[b]
        band_pos.append(init_pos[off : off + na_tot].clone())
        band_masses.append(bands.masses[off : off + na_tot].clone())
        band_Z.append(bands.atomic_numbers[off : off + na_tot].clone())
        band_cells.append(bands.cell[s_off_init : s_off_init + n_pb].clone())
        band_pbc.append(bands.pbc[s_off_init : s_off_init + n_pb].clone())
        if endpoint_energies is not None:
            band_ep_e.append(endpoint_energies[s_off_init : s_off_init + n_pb].clone())
        else:
            band_ep_e.append(torch.zeros(n_pb, device=device, dtype=dtype))
        off += na_tot
        s_off_init += n_pb

    opt = _GroupedNEBFIRE2(
        n_bands,
        band_total_atoms,
        device=device,
        dtype=dtype,
        **(fire2_kwargs or {}),
    )

    use_two_stage = climb and two_stage_regular_fmax is not None
    # stage: 0 = regular NEB, 1 = climbing NEB (or final stage when climb=False), 2 = converged
    stage = [0 if use_two_stage else 1 for _ in range(n_bands)]
    climber_local_idx = [-1 for _ in range(n_bands)]
    prev_climber_idx = [-1 for _ in range(n_bands)]
    climber_switches = [0 for _ in range(n_bands)]
    band_last_energies = [ep.clone() for ep in band_ep_e]
    band_last_tangents = [torch.zeros_like(p) for p in band_pos]
    band_final_fmax = [float("inf") for _ in range(n_bands)]
    band_conv_step = [-1 for _ in range(n_bands)]
    band_has_barrier = [True for _ in range(n_bands)]
    active_ids = list(range(n_bands))

    for step in range(max_steps + 1):
        if not active_ids:
            break

        pos_cat = torch.cat([band_pos[b] for b in active_ids], dim=0)
        mass_cat = torch.cat([band_masses[b] for b in active_ids], dim=0)
        z_cat = torch.cat([band_Z[b] for b in active_ids], dim=0)
        cell_cat = torch.cat([band_cells[b] for b in active_ids], dim=0)
        pbc_cat = torch.cat([band_pbc[b] for b in active_ids], dim=0)
        ep_cat = torch.cat([band_ep_e[b] for b in active_ids], dim=0)
        fix_cat = torch.cat([band_fixed_masks[b] for b in active_ids], dim=0)
        act_scalers: list[float] = []
        for b in active_ids:
            act_scalers.extend(band_sys_scalers[b])

        sys_idx_parts: list[torch.Tensor] = []
        grp_idx_parts: list[torch.Tensor] = []
        band_atom_slices: list[tuple[int, int]] = []
        band_sys_slices: list[tuple[int, int]] = []
        a_off = 0
        s_off = 0
        for local_i, b in enumerate(active_ids):
            na = band_n_atoms[b]
            n_pb = band_n_per_band[b]
            na_tot = band_total_atoms[b]
            band_atom_slices.append((a_off, a_off + na_tot))
            band_sys_slices.append((s_off, s_off + n_pb))
            for m in range(n_pb):
                sys_idx_parts.append(
                    torch.full((na,), s_off + m, device=device, dtype=torch.long)
                )
            grp_idx_parts.append(torch.full((n_pb,), local_i, device=device, dtype=torch.long))
            a_off += na_tot
            s_off += n_pb
        sys_idx = torch.cat(sys_idx_parts, dim=0)
        grp_idx = torch.cat(grp_idx_parts, dim=0)

        act_state = ts.SimState(
            positions=pos_cat,
            masses=mass_cat,
            cell=cell_cat,
            pbc=pbc_cat,
            atomic_numbers=z_cat,
            system_idx=sys_idx,
            group_idx=grp_idx,
        )

        full_e, raw_f = _eval_images_chunked(
            model,
            act_state,
            ep_cat if cache_endpoints and endpoint_energies is not None else None,
            act_scalers,
            max_model_scaler,
            cache_endpoints=cache_endpoints and endpoint_energies is not None,
        )
        raw_f = raw_f.masked_fill(fix_cat[:, None], 0.0)

        climber_sys_list: list[int] = []
        for local_i, b in enumerate(active_ids):
            s0, s1 = band_sys_slices[local_i]
            e_band = full_e[s0:s1]
            if climb and stage[b] == 1:
                if not fixed_climber or climber_local_idx[b] < 0:
                    climber_local_idx[b] = int(torch.argmax(e_band[1:-1]).item()) + 1
                climber_sys_list.append(s0 + climber_local_idx[b])
            else:
                climber_sys_list.append(-1)
        climber_sys_t = torch.tensor(climber_sys_list, device=device, dtype=torch.long)

        neb_f, tangents, has_barrier_t, is_climber_t = _neb_forces_per_band_climb(
            act_state,
            full_e,
            raw_f,
            spring_constant=spring_constant,
            climber_sys_idx=climber_sys_t,
            var_spring_range=var_spring_range,
            barrierless_guard=barrierless_guard,
            return_details=True,
        )
        neb_f = neb_f.masked_fill(fix_cat[:, None], 0.0)
        f_norms = torch.linalg.vector_norm(neb_f, dim=-1)

        next_active: list[int] = []
        step_ids: list[int] = []
        step_slices: list[tuple[int, int]] = []
        transitioned = False

        for local_i, b in enumerate(active_ids):
            a0, a1 = band_atom_slices[local_i]
            s0, s1 = band_sys_slices[local_i]
            e_band = full_e[s0:s1]
            band_last_energies[b] = e_band.detach().clone()
            band_last_tangents[b] = tangents[a0:a1].detach().clone()
            band_has_barrier[b] = bool(has_barrier_t[local_i].item())

            cl_band = is_climber_t[s0:s1]
            if bool(cl_band.any()):
                c_loc = int(torch.nonzero(cl_band, as_tuple=False)[0].item())
                if prev_climber_idx[b] >= 0 and prev_climber_idx[b] != c_loc:
                    climber_switches[b] += 1
                prev_climber_idx[b] = c_loc

            fm = float(f_norms[a0:a1].max().item())
            band_final_fmax[b] = fm
            if not math.isfinite(fm):
                continue

            if stage[b] == 0:
                reg_cap = min(60, max(1, max_steps // 2))
                if fm <= float(two_stage_regular_fmax) or step >= reg_cap:
                    stage[b] = 1
                    best_m = int(torch.argmax(e_band[1:-1]).item()) + 1
                    climber_local_idx[b] = best_m
                    climber_sys_t[local_i] = s0 + best_m
                    opt.reset_band(b)
                    transitioned = True
                next_active.append(b)
                step_ids.append(b)
                step_slices.append((a0, a1))
            else:
                if fm < fmax:
                    stage[b] = 2
                    band_conv_step[b] = step
                else:
                    next_active.append(b)
                    step_ids.append(b)
                    step_slices.append((a0, a1))

        if transitioned:
            neb_f, tangents, has_barrier_t, _ = _neb_forces_per_band_climb(
                act_state,
                full_e,
                raw_f,
                spring_constant=spring_constant,
                climber_sys_idx=climber_sys_t,
                var_spring_range=var_spring_range,
                barrierless_guard=barrierless_guard,
                return_details=True,
            )
            neb_f = neb_f.masked_fill(fix_cat[:, None], 0.0)
            for local_i, b in enumerate(active_ids):
                a0, a1 = band_atom_slices[local_i]
                band_last_tangents[b] = tangents[a0:a1].detach().clone()

        if step == max_steps or not step_ids:
            break

        updated_pos = opt.step_bands(step_ids, pos_cat, neb_f, step_slices)
        for b, (a0, a1) in zip(step_ids, step_slices):
            band_pos[b] = torch.where(
                band_fixed_masks[b][:, None], band_pos[b], updated_pos[a0:a1]
            )
        active_ids = next_active

    final_positions = torch.cat(band_pos, dim=0)
    final_energies = torch.cat(band_last_energies, dim=0)
    if not return_diagnostics:
        return final_positions, final_energies

    return {
        "positions": final_positions,
        "energies": final_energies,
        "band_pos": band_pos,
        "band_energies": band_last_energies,
        "band_tangents": band_last_tangents,
        "band_n_atoms": band_n_atoms,
        "band_n_images": band_n_images,
        "band_masses": band_masses,
        "band_Z": band_Z,
        "band_cells": band_cells,
        "band_pbc": band_pbc,
        "band_sys_scalers": band_sys_scalers,
        "converged": [st == 2 for st in stage],
        "conv_steps": band_conv_step,
        "final_fmax": band_final_fmax,
        "has_barrier": band_has_barrier,
        "climber_switches": climber_switches,
    }


def run_batched_improved_dimer(
    neb_diag: dict[str, Any],
    model: ModelInterface,
    is_list: Sequence[Atoms],
    *,
    band_indices: Optional[Sequence[int]] = None,
    peak_indices_override: Optional[dict[int, int]] = None,
    translation_method: str = "fire2",
    max_steps: int = 150,
    fmax: float = 0.05,
    dR: float = 0.01,
    max_rot: int = 3,
    rot_f_tol: float = 0.3,
    maxstep: float = 0.05,
    curvature_tol: float = 0.05,
    barrier_tol: float = 0.02,
    max_model_scaler: Optional[float] = None,
) -> dict[int, dict[str, Any]]:
    """Refine NEB peak images to exact first-order saddles with Batched Improved Dimer.

    Implements Henkelman & Jonsson (1999) + Kastner & Sherwood (2008) analytical
    Fourier-minimum dimer rotation with group-aware ``FIRE2`` translation across all
    requested bands simultaneously on GPU/CPU.

    Bands whose peak interior energy does not exceed ``max(E_IS, E_FS) + barrier_tol``
    are classified as ``is_barrierless=True`` without wasting Dimer evaluations.
    Convergence requires BOTH physical atomic ``fmax < fmax`` AND directly evaluated
    negative curvature ``curvature < -curvature_tol``.
    """
    n_total = len(is_list)
    selected = list(range(n_total)) if band_indices is None else [int(i) for i in band_indices]
    if not selected:
        return {}

    device = neb_diag["band_pos"][0].device
    dtype = neb_diag["band_pos"][0].dtype

    R0_list: list[torch.Tensor] = []
    R0_init_list: list[torch.Tensor] = []
    N_list: list[torch.Tensor] = []
    N_init_list: list[torch.Tensor] = []
    fixed_list: list[torch.Tensor] = []
    masses_list: list[torch.Tensor] = []
    Z_list: list[torch.Tensor] = []
    cell_list: list[torch.Tensor] = []
    pbc_list: list[torch.Tensor] = []
    scaler_list: list[float] = []
    is_barrierless: list[bool] = []
    peak_img_indices: list[int] = []
    init_energies: list[float] = []

    for orig_b in selected:
        na = neb_diag["band_n_atoms"][orig_b]
        e_b = neb_diag["band_energies"][orig_b]
        e_ref = float(max(e_b[0].item(), e_b[-1].item()))
        int_e = e_b[1:-1]
        if peak_indices_override is not None and orig_b in peak_indices_override:
            peak_img = int(peak_indices_override[orig_b])
            peak_e = float(e_b[peak_img].item())
        else:
            best_loc = int(torch.argmax(int_e).item())
            peak_img = best_loc + 1
            peak_e = float(int_e[best_loc].item())
        peak_img_indices.append(peak_img)
        init_energies.append(peak_e)
        has_bar = peak_e > (e_ref + barrier_tol)
        is_barrierless.append(not has_bar)

        a0 = peak_img * na
        a1 = a0 + na
        r0 = neb_diag["band_pos"][orig_b][a0:a1].detach().clone()
        t0 = neb_diag["band_tangents"][orig_b][a0:a1].detach().clone()
        fixed = _fixed_indices(is_list[orig_b])
        fm = torch.zeros(na, device=device, dtype=torch.bool)
        if fixed:
            fm[fixed] = True
        t0 = t0.masked_fill(fm[:, None], 0.0)
        tn = float(t0.norm().item())
        if tn < 1e-8:
            r_prev = neb_diag["band_pos"][orig_b][(peak_img - 1) * na : peak_img * na]
            r_next = neb_diag["band_pos"][orig_b][(peak_img + 1) * na : (peak_img + 2) * na]
            t0 = (r_next - r_prev).masked_fill(fm[:, None], 0.0)
            tn = max(float(t0.norm().item()), 1e-8)
        n_hat = t0 / tn

        R0_list.append(r0)
        R0_init_list.append(r0.clone())
        N_list.append(n_hat)
        N_init_list.append(n_hat.clone())
        fixed_list.append(fm)
        masses_list.append(neb_diag["band_masses"][orig_b][a0:a1].clone())
        Z_list.append(neb_diag["band_Z"][orig_b][a0:a1].clone())
        cell_list.append(neb_diag["band_cells"][orig_b][peak_img : peak_img + 1].clone())
        pbc_list.append(neb_diag["band_pbc"][orig_b][peak_img : peak_img + 1].clone())
        scaler_list.append(neb_diag["band_sys_scalers"][orig_b][peak_img])

    n_sel = len(selected)

    def eval_subset(
        ids: list[int], pos_override: list[torch.Tensor]
    ) -> tuple[list[float], list[torch.Tensor]]:
        pos_cat, m_cat, z_cat, c_cat, p_cat, s_cat, sc_sub = [], [], [], [], [], [], []
        for loc_i, (k, pos_k) in enumerate(zip(ids, pos_override)):
            na = pos_k.shape[0]
            pos_cat.append(pos_k)
            m_cat.append(masses_list[k])
            z_cat.append(Z_list[k])
            c_cat.append(cell_list[k])
            p_cat.append(pbc_list[k])
            s_cat.append(torch.full((na,), loc_i, device=device, dtype=torch.long))
            sc_sub.append(scaler_list[k])
        st = ts.SimState(
            positions=torch.cat(pos_cat, dim=0),
            masses=torch.cat(m_cat, dim=0),
            cell=torch.cat(c_cat, dim=0),
            pbc=torch.cat(p_cat, dim=0),
            atomic_numbers=torch.cat(z_cat, dim=0),
            system_idx=torch.cat(s_cat, dim=0),
        )
        e_all, f_all = _eval_plain_chunked(model, st, sc_sub, max_model_scaler)
        e_out: list[float] = []
        f_out: list[torch.Tensor] = []
        off = 0
        for loc_i, (k, pos_k) in enumerate(zip(ids, pos_override)):
            na = pos_k.shape[0]
            e_out.append(float(e_all[loc_i].item()))
            fb = f_all[off : off + na].clone().masked_fill(fixed_list[k][:, None], 0.0)
            f_out.append(fb)
            off += na
        return e_out, f_out

    trans_key = str(translation_method).strip().lower()
    if trans_key == "lbfgs":
        opt: Any = _GroupedDimerLBFGS(n_sel, maxstep=maxstep)
    else:
        opt = _GroupedNEBFIRE2(
            n_sel,
            [r.shape[0] for r in R0_list],
            device=device,
            dtype=dtype,
            maxstep=maxstep,
        )

    converged = list(is_barrierless)
    conv_step = [0 if bl else -1 for bl in is_barrierless]
    final_fmax = [0.0 if bl else float("inf") for bl in is_barrierless]
    final_curv: list[Optional[float]] = [None if bl else 0.0 for bl in is_barrierless]
    final_E = list(init_energies)

    for step in range(max_steps + 1):
        active = [k for k in range(n_sel) if not converged[k]]
        if not active:
            break

        # 1. Evaluate center R0 for all active dimers
        e0_list, f0_list = eval_subset(active, [R0_list[k] for k in active])
        f0_map = {k: f0 for k, f0 in zip(active, f0_list)}
        for k, e0 in zip(active, e0_list):
            final_E[k] = e0

        # 2. Rotation loop (Kastner & Sherwood 2008 analytical Fourier minimum)
        rot_active = list(active)
        curv_direct: dict[int, float] = {}
        curv_map: dict[int, float] = {}
        for _rot_it in range(max_rot):
            if not rot_active:
                break
            _, f1_list = eval_subset(
                rot_active, [R0_list[k] + dR * N_list[k] for k in rot_active]
            )

            need_trial: list[int] = []
            trial_pos: list[torch.Tensor] = []
            theta_map: dict[int, torch.Tensor] = {}
            phi1_map: dict[int, float] = {}
            c0_map: dict[int, float] = {}
            cp0_map: dict[int, float] = {}

            for k, f1 in zip(rot_active, f1_list):
                df = f1 - f0_map[k]
                nk = N_list[k]
                c0 = float((-(df * nk).sum() / dR).item())
                curv_direct[k] = c0
                curv_map[k] = c0
                f_rot = (2.0 / dR) * (df - (df * nk).sum() * nk)
                f_rot = f_rot.masked_fill(fixed_list[k][:, None], 0.0)
                f_rot_norm = float(f_rot.norm().item())
                if f_rot_norm < rot_f_tol:
                    continue
                th = f_rot / f_rot_norm
                cp0 = -f_rot_norm
                phi1 = float(np.clip(-0.5 * np.arctan2(cp0, 2.0 * abs(c0) + 1.0), 0.03, 0.25))
                n_trial = nk * np.cos(phi1) + th * np.sin(phi1)
                n_trial = n_trial.masked_fill(fixed_list[k][:, None], 0.0)
                n_trial = n_trial / n_trial.norm().clamp(min=1e-12)
                need_trial.append(k)
                trial_pos.append(R0_list[k] + dR * n_trial)
                theta_map[k] = th
                phi1_map[k] = phi1
                c0_map[k] = c0
                cp0_map[k] = cp0

            if not need_trial:
                break

            _, f1_tr_list = eval_subset(need_trial, trial_pos)
            next_rot_active: list[int] = []
            for k, f1_tr in zip(need_trial, f1_tr_list):
                nk = N_list[k]
                th = theta_map[k]
                phi1 = phi1_map[k]
                c0 = c0_map[k]
                cp0 = cp0_map[k]
                n_trial = nk * np.cos(phi1) + th * np.sin(phi1)
                n_trial = n_trial.masked_fill(fixed_list[k][:, None], 0.0)
                n_trial = n_trial / n_trial.norm().clamp(min=1e-12)
                c1 = float((-((f1_tr - f0_map[k]) * n_trial).sum() / dR).item())

                b1 = 0.5 * cp0
                denom = float(np.cos(2.0 * phi1) - 1.0)
                if abs(denom) > 1e-10:
                    a1 = (c1 - c0 - b1 * float(np.sin(2.0 * phi1))) / denom
                    phi_star = 0.5 * float(np.arctan2(-b1, -a1))
                else:
                    a1 = 0.0
                    phi_star = phi1
                phi_star = float(np.clip(phi_star, -0.5, 0.5))
                n_new = nk * np.cos(phi_star) + th * np.sin(phi_star)
                n_new = n_new.masked_fill(fixed_list[k][:, None], 0.0)
                n_new = n_new / n_new.norm().clamp(min=1e-12)
                N_list[k] = n_new
                c_est = (
                    c0 + a1 * (np.cos(2.0 * phi_star) - 1.0) + b1 * np.sin(2.0 * phi_star)
                    if abs(denom) > 1e-10
                    else c1
                )
                curv_map[k] = float(c_est)
                curv_direct.pop(k, None)
                if abs(phi_star) > 0.05:
                    next_rot_active.append(k)
            rot_active = next_rot_active

        # Directly measure curvature for any candidate that is near force convergence
        # whose final orientation was updated on the last rotation pass.
        need_curv_verify = [
            k
            for k in active
            if k not in curv_direct
            and (float(f0_map[k].norm(dim=-1).max().item()) < fmax or step == max_steps)
        ]
        if need_curv_verify:
            _, f1_ver = eval_subset(
                need_curv_verify, [R0_list[k] + dR * N_list[k] for k in need_curv_verify]
            )
            for k, f1 in zip(need_curv_verify, f1_ver):
                c_exact = float((-((f1 - f0_map[k]) * N_list[k]).sum() / dR).item())
                curv_direct[k] = c_exact
                curv_map[k] = c_exact

        # 3. Check convergence & build effective translation force
        still_active: list[int] = []
        f_trans_list: list[torch.Tensor] = []
        for k in active:
            f0 = f0_map[k]
            nk = N_list[k]
            c_k = curv_direct.get(k, curv_map.get(k, 0.0))
            final_curv[k] = c_k
            f_true_max = float(f0.norm(dim=-1).max().item())
            final_fmax[k] = f_true_max

            if math.isfinite(f_true_max) and f_true_max < fmax and c_k < -curvature_tol:
                converged[k] = True
                conv_step[k] = step
                continue

            if step == max_steps or not math.isfinite(f_true_max):
                continue

            f_para = (f0 * nk).sum()
            if c_k < 0.0:
                f_eff = f0 - 2.0 * f_para * nk
            else:
                f_eff = -f_para * nk
            f_eff = f_eff.masked_fill(fixed_list[k][:, None], 0.0)
            still_active.append(k)
            f_trans_list.append(f_eff)

        if step == max_steps or not still_active:
            break

        pos_cat = torch.cat([R0_list[k] for k in still_active], dim=0)
        f_cat = torch.cat(f_trans_list, dim=0)
        slices: list[tuple[int, int]] = []
        cur_o = 0
        for k in still_active:
            na = R0_list[k].shape[0]
            slices.append((cur_o, cur_o + na))
            cur_o += na
        new_pos_cat = opt.step_bands(still_active, pos_cat, f_cat, slices)
        for k, (a0, a1) in zip(still_active, slices):
            fm = fixed_list[k]
            R0_list[k] = torch.where(fm[:, None], R0_list[k], new_pos_cat[a0:a1])

    out: dict[int, dict[str, Any]] = {}
    for k, orig_b in enumerate(selected):
        align = float(abs((N_list[k] * N_init_list[k]).sum().item()))
        disp = float((R0_list[k] - R0_init_list[k]).norm().item())
        out[orig_b] = {
            "peak_img_idx": peak_img_indices[k],
            "is_barrierless": is_barrierless[k],
            "converged": converged[k],
            "conv_step": conv_step[k],
            "final_fmax": final_fmax[k],
            "curvature": final_curv[k],
            "mode_alignment": align,
            "disp_from_neb_A": disp,
            "ts_positions": R0_list[k].detach().clone(),
            "ts_energy": final_E[k],
            "mode_vector": N_list[k].detach().clone(),
        }
    return out
