"""Signed weights for a resistive complete-electrode model of transfer impedance.

J_i = dZ/dln(rho_i) in ohms. The remaining term in the baseline balance
belongs to the contact operator when it is the only non-bulk term. Do not
interpret a normalized baseline weight as a fraction of the measured pulse.
"""
import math


def baseline_balance(z_ohm, tissue_j_ohm):
    """Signed bulk fractions and residual contact term (ohm) at one geometry."""
    if not math.isfinite(z_ohm) or z_ohm == 0:
        raise ValueError("A finite nonzero transfer impedance is required")
    terms = tuple(tissue_j_ohm)
    if not all(math.isfinite(x) for x in terms):
        raise ValueError("Invalid tissue derivative")
    return [x/z_ohm for x in terms], z_ohm-math.fsum(terms)


def shared_mode(arm_j, rear_j, arm_kv, rear_kv):
    """One common tissue mode in two leads, with both volume terms retained.

    Both J values use the same tissue change and units (ohm per unit mode).
    Both volume sensitivities use the same units (e.g. mOhm/mL). The signed
    ratio transfers that tissue mode from rear to arm. The second returned
    value is the volume sensitivity of the corresponding joint constraint.
    """
    if not all(math.isfinite(x) for x in (arm_j,rear_j,arm_kv,rear_kv)):
        raise ValueError("Invalid tissue or volume sensitivity")
    if rear_j == 0:
        return None, None
    gain = arm_j/rear_j
    return gain, arm_kv-gain*rear_kv
