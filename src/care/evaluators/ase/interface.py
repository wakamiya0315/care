"""Generic ASE Calculator evaluator interface for CARE."""

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from typing import Optional, Union

from ase.calculators.calculator import Calculator
from ase.data import chemical_symbols

from care.evaluators import UniversalEvaluator

ASE_AVAILABLE = True


def _infer_calculator_device(calc: Calculator) -> str:
    """Infer execution device string ('cuda' or 'cpu') from an ASE Calculator."""
    dev = getattr(calc, "device", None)
    if dev is not None:
        dev_str = str(dev)
        return "cuda" if dev_str.startswith("cuda") else dev_str

    model = getattr(calc, "model", None)
    if model is not None and hasattr(model, "parameters"):
        try:
            first_param = next(model.parameters())
            return "cuda" if first_param.device.type == "cuda" else str(first_param.device)
        except StopIteration:
            pass
    return "cpu"


class ASEEvaluator(UniversalEvaluator):
    """Generic CARE evaluator wrapping any ASE Calculator or calculator factory.

    Examples:
        >>> from sevenn.calculator import SevenNetCalculator
        >>> from care.evaluators import ASEEvaluator
        >>> calc = SevenNetCalculator(model="7net-mf-ompa", modal="mpa", device="cuda")
        >>> evaluator = ASEEvaluator(calculator=calc)
    """

    def __init__(
        self,
        calculator: Union[Calculator, Callable[[], Calculator]],
        adsorbate_domain: Optional[Sequence[str]] = None,
        surface_domain: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
        allow_shared_calculator: Optional[bool] = None,
        **kwargs,
    ):
        if isinstance(calculator, Calculator):
            self._calculator_factory: Optional[Callable[[], Calculator]] = None
            calc_instance = calculator
            if allow_shared_calculator is None:
                # Sharing avoids duplicating heavy GPU MLIP weights across NEB images.
                allow_shared_calculator = True
        elif callable(calculator):
            self._calculator_factory = calculator
            calc_instance = calculator()
            if not isinstance(calc_instance, Calculator):
                raise TypeError(
                    f"calculator factory must return an ASE Calculator, got {type(calc_instance).__name__}."
                )
            if allow_shared_calculator is None:
                allow_shared_calculator = False
        else:
            raise TypeError(
                "calculator must be an ASE Calculator instance or a zero-argument "
                f"callable returning one, got {type(calculator).__name__}."
            )

        super().__init__(allow_shared_calculator=allow_shared_calculator, **kwargs)
        self.calc = calc_instance
        self.device = device if device is not None else _infer_calculator_device(calc_instance)
        self._adsorbate_domain = (
            list(adsorbate_domain) if adsorbate_domain is not None else list(chemical_symbols[1:])
        )
        self._surface_domain = (
            list(surface_domain) if surface_domain is not None else list(chemical_symbols[1:])
        )
        self.is_mlp = True
        self.supports_batching = False

    def __repr__(self) -> str:
        return f"ASEEvaluator({self.calc.__class__.__name__}, device={self.device})"

    @property
    def adsorbate_domain(self) -> list[str]:
        return self._adsorbate_domain

    @property
    def surface_domain(self) -> list[str]:
        return self._surface_domain

    def get_calculator(self) -> Calculator:
        if self._calculator_factory is not None:
            return self._calculator_factory()
        if self.allow_shared_calculator:
            return self.calc
        try:
            return deepcopy(self.calc)
        except Exception:
            return copy(self.calc)
