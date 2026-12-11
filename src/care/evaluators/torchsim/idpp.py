"""Batched PyTorch IDPP interpolation and MIC endpoint unwrapping for TorchSim NEB.

Implements the Image Dependent Pair Potential (Smidstrup et al., J. Chem. Phys.
140, 214106, 2014) in batched PyTorch on GPU or CPU, using exact Minkowski-
reduced minimum-image pairwise distances and batched MDMin optimization.
"""

from __future__ import annotations

from collections.abc import Sequence

from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.geometry import find_mic
from ase.geometry.minkowski_reduction import minkowski_reduce
import numpy as np
import torch
import torch_sim as ts


def _fixed_indices(atoms: Atoms) -> list[int]:
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixAtoms):
            fixed.update(int(i) for i in constraint.index)
    return sorted(fixed)


def unwrap_fs_to_is(is_atoms: Atoms, fs_atoms: Atoms) -> Atoms:
    """Unwrap all atoms of ``fs_atoms`` to the MIC-closest periodic image of ``is_atoms``.

    ``torch_sim.workflows.neb.neb_forces`` computes adjacent image displacements
    without minimum-image wrapping. Unwrapping ``fs_atoms`` before interpolation
    prevents spurious lattice-vector spring jumps whenever ``fs_atoms`` wrapped
    across a periodic boundary relative to ``is_atoms``.
    """
    fs_out = fs_atoms.copy()
    pbc = np.asarray(is_atoms.pbc, dtype=bool)
    cell = is_atoms.cell.array
    if not pbc.any() or abs(float(np.linalg.det(cell))) <= 1e-12 or len(is_atoms) == 0:
        return fs_out

    p0 = is_atoms.get_positions()
    p1 = fs_out.get_positions()
    dr_mic, _ = find_mic(p1 - p0, cell, pbc)
    fs_out.set_positions(p0 + dr_mic)
    return fs_out


def _build_nonzero_shift_cart(
    cells_row: torch.Tensor, pbc_mask: torch.Tensor
) -> torch.Tensor:
    """Build non-zero Cartesian lattice shifts in ``{-1, 0, 1}^d`` for Minkowski-reduced cells."""
    device, dtype = cells_row.device, cells_row.dtype
    any_pbc = pbc_mask.any(dim=0)
    shifts_1d = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype)
    zero_1d = torch.tensor([0.0], device=device, dtype=dtype)
    grids = [shifts_1d if bool(any_pbc[axis]) else zero_1d for axis in range(3)]
    shifts = torch.cartesian_prod(*grids)
    shifts = shifts[shifts.abs().sum(dim=-1) > 0]
    if shifts.numel() == 0:
        return torch.zeros((cells_row.shape[0], 0, 3), device=device, dtype=dtype)
    shift_frac = shifts[None, :, :] * pbc_mask[:, None, :].to(dtype)
    return torch.einsum("bsk,bkl->bsl", shift_frac, cells_row)


def _batched_mic_pairwise(
    positions: torch.Tensor,
    cells_row: torch.Tensor,
    inv_cells_row: torch.Tensor,
    pbc_mask: torch.Tensor,
    shift_cart: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact MIC pairwise displacement ``D[b, i, j] = P[b, j] - P[b, i]`` and distance ``d``."""
    D = positions[:, None, :, :] - positions[:, :, None, :]  # (B, N, N, 3)
    if not bool(pbc_mask.any()):
        return D, torch.linalg.vector_norm(D, dim=-1)

    frac = torch.einsum("bijk,bkl->bijl", D, inv_cells_row)
    pbc_f = pbc_mask[:, None, None, :].to(positions.dtype)
    D = D - torch.einsum("bijk,bkl->bijl", torch.round(frac) * pbc_f, cells_row)

    best_D = D
    best_d2 = (D * D).sum(dim=-1)
    for s in range(shift_cart.shape[1]):
        cand_D = D + shift_cart[:, s, None, None, :]
        cand_d2 = (cand_D * cand_D).sum(dim=-1)
        better = cand_d2 < best_d2
        best_d2 = torch.where(better, cand_d2, best_d2)
        best_D = torch.where(better[..., None], cand_D, best_D)
    return best_D, torch.sqrt(best_d2.clamp(min=0.0))


def _idpp_energy_forces(
    positions: torch.Tensor,
    target_d: torch.Tensor,
    cells_row: torch.Tensor,
    inv_cells_row: torch.Tensor,
    pbc_mask: torch.Tensor,
    shift_cart: torch.Tensor,
    eye_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Smidstrup et al. (2014) IDPP energy ``(B,)`` and forces ``(B, N, 3)``."""
    D, d = _batched_mic_pairwise(positions, cells_row, inv_cells_row, pbc_mask, shift_cart)
    dd = d - target_d
    d_safe = torch.where(eye_mask, torch.ones_like(d), d.clamp(min=1e-12))
    dd_safe = torch.where(eye_mask, torch.zeros_like(dd), dd)
    d4 = d_safe * d_safe * d_safe * d_safe
    energy = 0.5 * ((dd_safe * dd_safe) / d4).sum(dim=(1, 2))
    coeff = dd_safe * (1.0 - 2.0 * dd_safe / d_safe) / (d4 * d_safe)
    forces = -2.0 * (coeff[..., None] * D).sum(dim=1)
    return energy, forces


def _neb_forces_uniform_band(
    pos: torch.Tensor,
    energy: torch.Tensor,
    forces: torch.Tensor,
    *,
    spring_constant: float = 0.1,
) -> torch.Tensor:
    """Improved-tangent regular NEB forces (``climb=False``) for uniform bands ``(B, M, N, 3)``."""
    out = torch.zeros_like(forces)
    if pos.shape[1] <= 2:
        return out

    dr_minus = pos[:, 1:-1] - pos[:, :-2]
    dr_plus = pos[:, 2:] - pos[:, 1:-1]
    de_minus = energy[:, 1:-1] - energy[:, :-2]
    de_plus = energy[:, 2:] - energy[:, 1:-1]

    de_max = torch.maximum(de_plus.abs(), de_minus.abs())
    de_min = torch.minimum(de_plus.abs(), de_minus.abs())
    rising = (de_plus + de_minus) > 0
    uphill = (de_plus > 0) & (de_minus > 0)
    downhill = (de_plus < 0) & (de_minus < 0)
    w_plus = torch.where(rising, de_max, de_min)
    w_plus = w_plus.masked_fill(uphill, 1.0).masked_fill(downhill, 0.0)
    w_minus = torch.where(rising, de_min, de_max)
    w_minus = w_minus.masked_fill(downhill, 1.0).masked_fill(uphill, 0.0)

    tangent = w_plus[..., None, None] * dr_plus + w_minus[..., None, None] * dr_minus
    t_norm = torch.sqrt((tangent * tangent).sum(dim=(-2, -1)).clamp(min=1e-30))
    tangent = tangent / t_norm[..., None, None]

    f_int = forces[:, 1:-1]
    f_para = (f_int * tangent).sum(dim=(-2, -1))
    d_plus = torch.sqrt((dr_plus * dr_plus).sum(dim=(-2, -1)).clamp(min=0.0))
    d_minus = torch.sqrt((dr_minus * dr_minus).sum(dim=(-2, -1)).clamp(min=0.0))
    spring = spring_constant * (d_plus - d_minus)
    coeff = spring - f_para
    out[:, 1:-1] = f_int + coeff[..., None, None] * tangent
    return out


def interpolate_idpp_batched(
    bands: "ts.SimState",
    is_list: Sequence[Atoms],
    n_images: int,
    *,
    fmax: float = 0.1,
    steps: int = 100,
    spring_constant: float = 0.1,
    dt: float = 0.2,
    maxstep: float = 0.2,
) -> "ts.SimState":
    """Refine linearly interpolated NEB bands in-place with batched PyTorch IDPP.

    ``bands`` must already be linearly interpolated with MIC-unwrapped endpoints
    (e.g. from ``torch_sim.workflows.neb.interpolate_path``). Bands are grouped by
    atom count and relaxed in float64 on ``bands.device`` via batched ``MDMin``,
    preserving ``FixAtoms`` constraints and fixed endpoints.
    """
    if n_images <= 0 or not is_list:
        return bands

    n_per_band = n_images + 2
    device = bands.device
    calc_dtype = torch.float64

    n_atoms_per_band = [len(a) for a in is_list]
    band_offsets: list[int] = []
    off = 0
    for na in n_atoms_per_band:
        band_offsets.append(off)
        off += na * n_per_band

    buckets: dict[int, list[int]] = {}
    for b_idx, na in enumerate(n_atoms_per_band):
        if na > 1:
            buckets.setdefault(na, []).append(b_idx)

    if not buckets:
        return bands

    new_positions = bands.positions.clone()

    for na, b_indices in buckets.items():
        B = len(b_indices)
        pos_b = torch.empty((B, n_per_band, na, 3), device=device, dtype=calc_dtype)
        cells_np = np.empty((B, 3, 3), dtype=np.float64)
        pbc_np = np.empty((B, 3), dtype=bool)
        fixed_mask_np = np.zeros((B, na), dtype=bool)

        for local_i, b_idx in enumerate(b_indices):
            s0 = band_offsets[b_idx]
            s1 = s0 + na * n_per_band
            pos_b[local_i] = bands.positions[s0:s1].to(calc_dtype).view(n_per_band, na, 3)
            at = is_list[b_idx]
            pbc = np.asarray(at.pbc, dtype=bool)
            pbc_np[local_i] = pbc
            if pbc.any() and abs(float(np.linalg.det(at.cell.array))) > 1e-12:
                rcell, _ = minkowski_reduce(at.cell.array, pbc)
                cells_np[local_i] = rcell
            else:
                cells_np[local_i] = np.eye(3, dtype=np.float64)
            fixed_idx = _fixed_indices(at)
            if fixed_idx:
                fixed_mask_np[local_i, fixed_idx] = True

        cells_b = torch.tensor(cells_np, device=device, dtype=calc_dtype)
        inv_cells_b = torch.linalg.inv(cells_b)
        pbc_b = torch.tensor(pbc_np, device=device, dtype=torch.bool)
        fixed_b = torch.tensor(fixed_mask_np, device=device, dtype=torch.bool)
        shift_b = _build_nonzero_shift_cart(cells_b, pbc_b)

        _, d_init = _batched_mic_pairwise(pos_b[:, 0], cells_b, inv_cells_b, pbc_b, shift_b)
        _, d_final = _batched_mic_pairwise(pos_b[:, -1], cells_b, inv_cells_b, pbc_b, shift_b)

        fracs = torch.linspace(
            1.0 / (n_images + 1),
            n_images / (n_images + 1),
            n_images,
            device=device,
            dtype=calc_dtype,
        )
        d_delta = d_final - d_init
        target_int = d_init[:, None, :, :] + fracs[None, :, None, None] * d_delta[:, None, :, :]

        BM = B * n_images
        cells_flat = cells_b[:, None].expand(B, n_images, 3, 3).reshape(BM, 3, 3)
        inv_cells_flat = inv_cells_b[:, None].expand(B, n_images, 3, 3).reshape(BM, 3, 3)
        pbc_flat = pbc_b[:, None].expand(B, n_images, 3).reshape(BM, 3)
        shift_flat = (
            shift_b[:, None]
            .expand(B, n_images, shift_b.shape[1], 3)
            .reshape(BM, shift_b.shape[1], 3)
        )
        target_flat = target_int.reshape(BM, na, na)
        eye_mask = torch.eye(na, device=device, dtype=torch.bool)[None, :, :]
        fixed_int = fixed_b[:, None, :, None]  # (B, 1, N, 1)

        vel = torch.zeros((B, n_images, na, 3), device=device, dtype=calc_dtype)
        active = torch.ones(B, device=device, dtype=torch.bool)
        initialized_vel = False

        for step in range(steps + 1):
            e_int_flat, f_int_flat = _idpp_energy_forces(
                pos_b[:, 1:-1].reshape(BM, na, 3),
                target_flat,
                cells_flat,
                inv_cells_flat,
                pbc_flat,
                shift_flat,
                eye_mask,
            )
            energies = torch.zeros((B, n_per_band), device=device, dtype=calc_dtype)
            energies[:, 1:-1] = e_int_flat.view(B, n_images)
            raw_forces = torch.zeros((B, n_per_band, na, 3), device=device, dtype=calc_dtype)
            raw_forces[:, 1:-1] = f_int_flat.view(B, n_images, na, 3)
            raw_forces[:, 1:-1] = raw_forces[:, 1:-1].masked_fill(fixed_int, 0.0)

            neb_f = _neb_forces_uniform_band(
                pos_b, energies, raw_forces, spring_constant=spring_constant
            )[:, 1:-1]
            neb_f = neb_f.masked_fill(fixed_int, 0.0)

            band_fmax = torch.linalg.vector_norm(neb_f, dim=-1).amax(dim=(1, 2))
            active = active & (band_fmax >= fmax)
            if not bool(active.any()) or step == steps:
                break

            if not initialized_vel:
                vel = 0.5 * dt * neb_f
                initialized_vel = True
            else:
                vel = vel + 0.5 * dt * neb_f
                vf = (vel * neb_f).sum(dim=(1, 2, 3))
                ff = (neb_f * neb_f).sum(dim=(1, 2, 3)).clamp(min=1e-30)
                scale_v = (vf / ff).clamp(min=0.0)
                vel = neb_f * scale_v[:, None, None, None]
                vel = vel + 0.5 * dt * neb_f

            dpos = dt * vel
            max_disp = torch.linalg.vector_norm(dpos, dim=-1).amax(dim=(1, 2))
            step_scale = (maxstep / (1e-6 + max_disp)).clamp(max=1.0)
            dpos = dpos * step_scale[:, None, None, None]
            dpos = dpos.masked_fill(~active[:, None, None, None], 0.0)
            dpos = dpos.masked_fill(fixed_int, 0.0)
            pos_b[:, 1:-1] = pos_b[:, 1:-1] + dpos

        for local_i, b_idx in enumerate(b_indices):
            s0 = band_offsets[b_idx]
            s1 = s0 + na * n_per_band
            new_positions[s0:s1] = pos_b[local_i].reshape(-1, 3).to(bands.positions.dtype)

    bands.positions = new_positions
    return bands
