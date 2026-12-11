from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import warnings

CURRENT_DIR = pathlib.Path(__file__).parent.resolve()
JULIA_ENV_PATH = CURRENT_DIR / "julia_env"
if "PYTHON_JULIACALL_PROJECT" not in os.environ:
    os.environ["PYTHON_JULIACALL_PROJECT"] = str(JULIA_ENV_PATH)

def setup_julia():
    if shutil.which("julia") is None:
        raise RuntimeError(
            "Julia executable not found in PATH.\n"
            "Please install Julia 1.11: https://julialang.org/downloads/\n"
            "Or run: curl -fsSL https://install.julialang.org | sh"
        )

_SILENT_LOCK = threading.Lock()
_SILENT_STDOUT_COUNT = 0
_SILENT_LOG_COUNT = 0
_SILENT_ORIG_STDOUT = None
_SILENT_DEVNULL = None
_SILENT_PREV_LOG_LEVEL = logging.NOTSET


@contextmanager
def silent_context(suppress_stdout=True, suppress_logging=True):
    global _SILENT_STDOUT_COUNT, _SILENT_LOG_COUNT
    global _SILENT_ORIG_STDOUT, _SILENT_DEVNULL, _SILENT_PREV_LOG_LEVEL

    with _SILENT_LOCK:
        if suppress_logging:
            if _SILENT_LOG_COUNT == 0:
                _SILENT_PREV_LOG_LEVEL = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
            _SILENT_LOG_COUNT += 1
        if suppress_stdout:
            if _SILENT_STDOUT_COUNT == 0:
                _SILENT_ORIG_STDOUT = sys.stdout
                _SILENT_DEVNULL = open(os.devnull, 'w')
                sys.stdout = _SILENT_DEVNULL
            _SILENT_STDOUT_COUNT += 1

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        with _SILENT_LOCK:
            if suppress_stdout:
                _SILENT_STDOUT_COUNT -= 1
                if _SILENT_STDOUT_COUNT == 0:
                    sys.stdout = _SILENT_ORIG_STDOUT
                    if _SILENT_DEVNULL is not None:
                        _SILENT_DEVNULL.close()
                        _SILENT_DEVNULL = None
                    _SILENT_ORIG_STDOUT = None
            if suppress_logging:
                _SILENT_LOG_COUNT -= 1
                if _SILENT_LOG_COUNT == 0:
                    logging.disable(_SILENT_PREV_LOG_LEVEL)

def format_reaction(s: str) -> str:
    subscript_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    superscript_map = str.maketrans("+-", "⁺⁻")

    def handle_stoichiometry(match):
        coeff = int(match.group(1))
        molecule = match.group(2)
        return molecule if coeff == 1 else f"{coeff}{molecule}"
    s = re.sub(r"\[(\d+)\]([A-Za-z0-9*()+-]+)", handle_stoichiometry, s)
    s = re.sub(r"\(([^)]+)\)", lambda m: m.group(0).translate(subscript_map), s)

    def subscript_replacer(match):
        letters = match.group(1)
        digits = match.group(2)
        return letters + digits.translate(subscript_map)
    s = re.sub(r"([A-Za-z])(\d+)", subscript_replacer, s)
    s = re.sub(r"([A-Za-z0-9₀₁₂₃₄₅₆₇₈₉₍₎]+)([+-])", lambda m: m.group(1) + m.group(2).translate(superscript_map), s)
    return s

from care.constants import *
from care.crn.surface import Surface, load_surface
from care.crn.intermediate import Intermediate
from care.crn.elementary_reaction import ElementaryReaction, ReactionMechanism
from care.crn.reaction_network import ReactionNetwork        

__all__ = [
    "Intermediate",
    "ElementaryReaction",
    "ReactionNetwork",
    "Surface",
    "ReactionMechanism",
    "load_surface",
]

try:
    __version__ = version("care-crn")
except PackageNotFoundError:
    __version__ = "unknown"
