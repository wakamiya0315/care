# Evaluators

This sub-library contains the interfaces to the energy evaluators that can be used to evaluate the CRNs obtained with CARE. For the moment. Besides GAME-Net-UQ, you can use MACE, Fairchem (both v1 or v2), Orb, UPET and SevenNet machine learning interatomic potentials (MLIPs). 

Important notes:
1) The current interface implementation for these external models is experimental, you have to install the dependencies declared in their original GitHub repos. 

2) Transition state search for surface steps can be done via MLIP-powered NEB simulations.

# Available interfaces

| Model   | Type  | Target | Unit | Transition State   | Note | Installation |
|------------|------------|------------|------------|------------|------------|------------|
| GAME-Net-UQ | GNN | DFT scaled adsorption energy |eV| ✅ | Direct approach | `pip install care-crn[gamenetuq]`|
| Fairchem-v1| MLIP |DFT adsorption energy |eV|  ✅  | Structural relaxation | `pip install care-crn[fairchemv1]` |
| Fairchem-v2| MLIP |DFT total energy |eV|  ✅  | Structural relaxation | `pip install care-crn[fairchemv2]` |
| MACE | MLIP | DFT total energy |eV| ✅ | Structural relaxation | `pip install care-crn[mace]` |
| UPET | MLIP | DFT total energy |eV| ✅ | Structural relaxation | `pip install care-crn[upet]` |
| Orb | MLIP | DFT total energy |eV| ✅ | Structural relaxation | `pip install care-crn[orb]` |
| SevenNet | MLIP | DFT total energy |eV| ✅ | Structural relaxation| `pip install care-crn[sevenn]` |
| Generic ASE (`ASEEvaluator`) | Any ASE Calculator | Calculator energy | eV | ✅ | Wraps arbitrary ASE Calculator | Included |
| TorchSim (`TorchSimEvaluator`) | Any TorchSim `ModelInterface` | Model energy | eV | ✅ | Batched static / relaxation / NEB with AutoBatcher (`max_memory_padding=0.7`) | Included (`torch-sim-atomistic>=0.7.0`) |

## Custom Evaluators

### Generic ASE Calculator (`ASEEvaluator`)

```python
from sevenn.calculator import SevenNetCalculator
from care.evaluators import ASEEvaluator

calc = SevenNetCalculator(model="7net-mf-ompa", modal="mpa", device="cuda")
evaluator = ASEEvaluator(calculator=calc)
```

### Batched TorchSim Evaluator (`TorchSimEvaluator`)

```python
from sevenn.torchsim import SevenNetModel
from care.evaluators import TorchSimEvaluator

torchsim_model = SevenNetModel(model="7net-omni", modal="matpes_pbe", enable_flash=True)
evaluator = TorchSimEvaluator(
    model=torchsim_model,
    ts_method="neb_dimer",          # default: Regular var-spring NEB (60) -> Batched Improved Dimer (150) + IRC
    optimizer="lbfgs",              # default for structural relaxation
    neb_optimizer="fire2",          # default for NEB ("fire" also supported)
    interpolation_method="idpp",    # default batched GPU/CPU IDPP (supports heterogeneous image counts)
    num_images="auto",              # default: spacing <= 0.8 A, clamped to odd [7, 15]
    var_spring_range=(0.5, 5.0),    # default Henkelman (2000) energy-weighted variable spring
    cineb_dimer_fallback=True,      # 2-stage CI-NEB -> 1st/2nd-peak L-BFGS Dimer rescue for failed paths
    bond_scan_fallback=True,        # 1D constrained bond-stretch scan -> adsorbate-axis L-BFGS Dimer
    irc_intermediate_restart=True,  # restart one-sided IRC failures from shifted intermediate endpoint
    regen_is_conformers=True,       # retry stubborn failures from alternative relaxed IS ads_configs
    dimer_extend_unconverged=True,  # L-BFGS Dimer extension (+150) for IRC-connected unconverged TSs
    compute_vibrations=True,        # default: batched adsorbate-only FD vibrations (delta=0.005 A) + 2-stage v2-kick
    vib_allow_quasi_first_order=True,  # allow soft frustrated mode (<100 cm^-1, <=25% of |nu_1|) via harmonic floor
    vib_states="all",               # compute IS, FS, TS vibrations for dG, dG_act, K_eq, k_fwd/k_rev
    vib_temperature=298.15,         # default reference T (K); re-evaluate at any T via rxn.get_thermodynamics(T)
    vib_low_freq_cutoff_cm1=50.0,   # quasi-harmonic low-frequency floor (None for pure harmonic)
    autobatch=True,
    max_memory_padding=0.7,
)
# Re-evaluate Gibbs free energies & TST rate constants at arbitrary temperature without re-running the MLIP:
# thermo_573 = rxn.get_thermodynamics(T=573.15)  # dE, dG, dE_act, dG_act, K_eq, k_fwd, k_rev
# Export only validated reactions for downstream MKM/CFD:
# kinetics = crn.export_verified_kinetics_dict(T=573.15, require_verified_ts=True)
```

**Python compatibility:** FairChem v1 currently supports Python 3.12 only. Its
optional dependency is skipped on Python 3.13; use a Python 3.12 environment to
install and run `care-crn[fairchemv1]`.

*GNN = Graph Neural Network; MLIP = Machine Learned Interatomic Potential; DFT = Density Funtional Theory*
