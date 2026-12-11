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
) -> torch.Tensor:
    """Improved-tangent NEB forces with per-band climbing-image control.

    ``climber_sys_idx`` has shape ``(n_groups,)``; entries ``>= 0`` select that
    system index as the climbing image, while ``< 0`` runs regular NEB.
    """
    system_idx, group_idx = state.system_idx, state.group_idx
    n_systems, n_atoms = state.n_systems, state.n_atoms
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
    de_minus = energy - energy[(system_range - 1).clamp(min=0)]
    de_plus = energy[(system_range + 1).clamp(max=n_systems - 1)] - energy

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
    spring = spring_constant * (
        system_sum(dr_plus * dr_plus).sqrt() - system_sum(dr_minus * dr_minus).sqrt()
    )
    tangent_coeff = spring - force_along_tangent

    is_climber = (climber_sys_idx[group_idx] == system_range) & (~is_endpoint)
    tangent_coeff = torch.where(is_climber, -2.0 * force_along_tangent, tangent_coeff)

    neb = forces + tangent_coeff[system_idx, None] * tangent
    return neb.masked_fill(is_endpoint[system_idx, None], 0.0)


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


def run_fire2_neb(
    bands: "ts.SimState",
    model: ModelInterface,
    is_list: Sequence[Atoms],
    *,
    n_images: int,
    spring_constant: float = 0.1,
    climb: bool = True,
    fmax: float = 0.05,
    max_steps: int = 100,
    endpoint_energies: Optional[torch.Tensor] = None,
    cache_endpoints: bool = True,
    max_model_scaler: Optional[float] = None,
    memory_scales_with: str = "n_atoms_x_density",
    cutoff: float = 6.0,
    two_stage_regular_fmax: Optional[float] = None,
    fixed_climber: bool = False,
    fire2_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched NEB optimization using ALCHEMI-tuned group-aware FIRE2.

    Returns ``(final_positions [n_atoms, 3], final_energies [n_systems])`` in the
    same order as ``bands``. Converged bands retire early from GPU evaluations.
    """
    n_bands = len(is_list)
    n_per_band = n_images + 2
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
    band_sys_scalers = [
        all_sys_scalers[b * n_per_band : (b + 1) * n_per_band] for b in range(n_bands)
    ]

    band_n_atoms = [len(a) for a in is_list]
    band_total_atoms = [na * n_per_band for na in band_n_atoms]
    band_fixed_masks: list[torch.Tensor] = []
    for is_at in is_list:
        na = len(is_at)
        mask = torch.zeros((n_per_band, na), device=device, dtype=torch.bool)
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
    for b in range(n_bands):
        na_tot = band_total_atoms[b]
        band_pos.append(init_pos[off : off + na_tot].clone())
        band_masses.append(bands.masses[off : off + na_tot].clone())
        band_Z.append(bands.atomic_numbers[off : off + na_tot].clone())
        s0 = b * n_per_band
        band_cells.append(bands.cell[s0 : s0 + n_per_band].clone())
        band_pbc.append(bands.pbc[s0 : s0 + n_per_band].clone())
        if endpoint_energies is not None:
            band_ep_e.append(endpoint_energies[s0 : s0 + n_per_band].clone())
        else:
            band_ep_e.append(torch.zeros(n_per_band, device=device, dtype=dtype))
        off += na_tot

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
    band_last_energies = [ep.clone() for ep in band_ep_e]
    active_ids = list(range(n_bands))

    for step in range(max_steps + 1):
        if not active_ids:
            break

        n_act = len(active_ids)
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
        band_atom_slices: list[tuple[int, int]] = []
        a_off = 0
        s_off = 0
        for b in active_ids:
            na = band_n_atoms[b]
            na_tot = band_total_atoms[b]
            band_atom_slices.append((a_off, a_off + na_tot))
            for m in range(n_per_band):
                sys_idx_parts.append(
                    torch.full((na,), s_off + m, device=device, dtype=torch.long)
                )
            a_off += na_tot
            s_off += n_per_band
        sys_idx = torch.cat(sys_idx_parts, dim=0)
        grp_idx = torch.arange(n_act, device=device, dtype=torch.long).repeat_interleave(
            n_per_band
        )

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

        e_2d = full_e.view(n_act, n_per_band)
        climber_sys_list: list[int] = []
        for local_i, b in enumerate(active_ids):
            if climb and stage[b] == 1:
                if not fixed_climber or climber_local_idx[b] < 0:
                    climber_local_idx[b] = int(torch.argmax(e_2d[local_i, 1:-1]).item()) + 1
                climber_sys_list.append(local_i * n_per_band + climber_local_idx[b])
            else:
                climber_sys_list.append(-1)
        climber_sys_t = torch.tensor(climber_sys_list, device=device, dtype=torch.long)

        neb_f = _neb_forces_per_band_climb(
            act_state,
            full_e,
            raw_f,
            spring_constant=spring_constant,
            climber_sys_idx=climber_sys_t,
        )
        neb_f = neb_f.masked_fill(fix_cat[:, None], 0.0)
        f_norms = torch.linalg.vector_norm(neb_f, dim=-1)

        next_active: list[int] = []
        step_ids: list[int] = []
        step_slices: list[tuple[int, int]] = []
        transitioned = False

        for local_i, b in enumerate(active_ids):
            a0, a1 = band_atom_slices[local_i]
            band_last_energies[b] = e_2d[local_i].detach().clone()
            fm = float(f_norms[a0:a1].max().item())
            if not math.isfinite(fm):
                continue

            if stage[b] == 0:
                reg_cap = min(60, max(1, max_steps // 2))
                if fm <= float(two_stage_regular_fmax) or step >= reg_cap:
                    stage[b] = 1
                    best_m = int(torch.argmax(e_2d[local_i, 1:-1]).item()) + 1
                    climber_local_idx[b] = best_m
                    climber_sys_t[local_i] = local_i * n_per_band + best_m
                    opt.reset_band(b)
                    transitioned = True
                next_active.append(b)
                step_ids.append(b)
                step_slices.append((a0, a1))
            else:
                if fm < fmax:
                    stage[b] = 2
                else:
                    next_active.append(b)
                    step_ids.append(b)
                    step_slices.append((a0, a1))

        if transitioned:
            neb_f = _neb_forces_per_band_climb(
                act_state,
                full_e,
                raw_f,
                spring_constant=spring_constant,
                climber_sys_idx=climber_sys_t,
            )
            neb_f = neb_f.masked_fill(fix_cat[:, None], 0.0)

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
    return final_positions, final_energies
