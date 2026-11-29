import numpy as np
import numpy.typing as npt

from neuro.types import Randomizer, as_randomstate


def simulate_ou_process(
        tau: float,
        dt: float=0.1,
        T: float=2000.0,
        V_0: float|None=None,
        V_L: float=-70.0,
        sigma: float=1.0,
        mu: float=0.0,
        C_m: float=1.0,
        randomizer: Randomizer=None,
        ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Simulates an Ornstein-Uhlenbeck process for the given parameters.
    Defaults to initializing voltage at the rest potential, using standard noise, and unit membrane
    capacitance."""

    rs = as_randomstate(randomizer)
    t = np.arange(0.0, T, dt)
    V = np.full_like(
        t,
        fill_value=(V_L if V_0 is None else V_0)
    )

    # Calculate the factor in front of the Gaussian noise once and for all
    noise_coeff = (sigma*dt**0.5)/C_m

    for i in range(len(t)-1):
        # Contribution from the resistive current
        V_current = V[i]
        leak_contribution = -(V_current - V_L)/tau

        # Contribution from the noise
        Z = rs.randn()
        noise_term = mu + noise_coeff*Z
        dV = leak_contribution*dt + noise_term
        V[i+1] = V_current + dV

    return t, V
