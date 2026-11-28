from dataclasses import dataclass
import math
from typing import cast, Literal, TypedDict, Unpack

from pint import Quantity

from neuro import constants


CELSIUS_OFFSET = 273.15
BODY_TEMP_C = 37.0
BODY_TEMP_KELVIN = BODY_TEMP_C + CELSIUS_OFFSET


class TempParams(TypedDict, total=False):
    temperature: float
    temp_unit: Literal["K", "degC"]


@dataclass(kw_only=True)
class Ion:
    """Represents an ion.
    This is to avoid confusion when calling e.g. the function evaluating the Goldman equation,
    where we need to keep track of properties for a number of ions. This is more robust if
    each ion's attributes are encapsulated in a dataclass, so nothing can get mixed up"""

    symbol: str|None=None  # e.g. 'K+'
    z: int  # Charge, e.g. +/- 1
    # Attributes below are (for now) unitless, bc they're only used for weighting and for concentration ratios
    c_in: float  # concentration inside
    c_out: float  # concentration outside
    conductance: float|None=None  # Conductance of this ion's channels
    permeability: float|None=None  # Permeability of this ion's channel

    def __post_init__(self) -> None:
        if self.z == 0:
            raise ValueError(f"An ion must have nonzero charge by definition!")

    @property
    def is_monovalent(self) -> bool:
        return self.z == +1 or self.z == -1

    @property
    def is_cation(self) -> bool:
        return self.z > 0

    @property
    def is_anion(self) -> bool:
        return not self.is_cation

    def E_rev(self, **kwargs: Unpack[TempParams]) -> Quantity[float]:
        """Calculate the Nernst potential in mV.
        This is just to simplify getting it from a given ion, rather than having
        to explicitly unpack the arguments for the nernst function"""

        res = nernst_potential(
            c_in=self.c_in,
            c_out=self.c_out,
            z=self.z,
            **kwargs
        )
        return res


def _rtf_frac(**kwargs: Unpack[TempParams]) -> Quantity[float]:
    """Computes RT/F from the input temperature + unit.
    This is just to have the calculating, including resolving defaults for the temperature,
    in a single place."""
    temperature = kwargs.get("temperature", BODY_TEMP_KELVIN)
    temp_unit = kwargs.get("temp_unit", "K")  # what, I THOUGHT THIS WAS AMERICA??
    T = constants.Q_(temperature, temp_unit).to(constants.ureg.kelvin)
    rtf = (constants.R * T) / constants.F
    return rtf



def nernst_potential(
        c_in: float,
        c_out: float,
        z: int,
        **kwargs: Unpack[TempParams]
        ) -> Quantity[float]:
    """Computes the Nernst potential, RT/Fz * ln(c_out/c_in).
    Returns the potential as a pint quantity with millivolt unit"""

    conc = math.log(c_out / c_in)    
    rtf = _rtf_frac(**kwargs)
    res = conc * rtf / float(z)

    return res.to(constants.ureg.millivolts)


def millman(*ions: Ion, **kwargs: Unpack[TempParams]) -> Quantity[float]:
    """Applies Millman's equation to ion channels arranged in parallel.
    Computes the sum over each Nernst potential, weighted by conductance"""

    # Make sure each ion has a conductance defined
    if any(ion.conductance is None for ion in ions):
        raise ValueError(f"Ion conductances must be specified for the Millman equation")

    pairs = cast(list[tuple[float, Ion]], [(ion.conductance, ion) for ion in ions])
    g_total = float(sum(g for g, _ in pairs))

    weighted = sum(g*ion.E_rev(**kwargs) for g, ion in pairs)
    if weighted == 0:
        weighted = Quantity(0.0)

    res = weighted/g_total
    
    return res.to(constants.ureg.millivolts)


def goldman(*ions: Ion, **kwargs: Unpack[TempParams]) -> Quantity[float]:
    """Computes membrane potential using the Goldman (GHK) equation"""

    if not all(ion.is_monovalent for ion in ions):
        raise NotImplementedError("Goldman equation for multivalent ions isn't implemented (yet)")

    rtf = _rtf_frac(**kwargs)
    numerator = Quantity(0.0)
    denominator = Quantity(0.0)

    for ion in ions:
        if ion.permeability is None:
            raise ValueError(f"Missing permeability for ion: {ion}")

        a = ion.c_out*ion.permeability
        b = ion.c_in*ion.permeability
        # for cations, the outside concentration term goes into the numerator and vice versa
        if ion.is_anion:
            a, b = b, a
        numerator += a
        denominator += b

    frac = numerator/denominator
    res = rtf*math.log(frac)
    return res.to(constants.ureg.millivolts)


# Typical attributes for some common electrolytes
_example_attributes = (
    ("Na+", 15, 145, +1, 0.05),
    ("K+", 140, 5, +1, 0.4),
    ("Cl-", 10, 110, -1, 0.15),
    ("Ca2+", 0.0001, 2, +2, 0.001),
)


# Dict for looking up common electrolytes by their symbols, e.g. d['K+']
example_electrolytes = {
    symbol: Ion(
        c_in=c_in,
        c_out=c_out,
        z=z,
        symbol=symbol,
        conductance=c,
        permeability=1.0
    )
    for symbol, c_in, c_out, z, c in _example_attributes
}
