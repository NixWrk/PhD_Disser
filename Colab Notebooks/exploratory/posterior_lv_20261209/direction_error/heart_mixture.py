"""Geometric fractions and two limiting laws for a scalar two-component conductor."""
import math


def cardiac_fractions(blood_ml, myocardial_label_ml, whole_ml, anchor_myocardial_label_ml):
    """All measured volumes must be inside the same whole-heart contour.

    The non-blood remainder of the whole contour may contain unlabelled tissue.
    Holding the myocardial label volume fixed is a separate sensitivity test.
    """
    volumes = (blood_ml, myocardial_label_ml, whole_ml, anchor_myocardial_label_ml)
    if not all(math.isfinite(v) and v > 0 for v in volumes):
        raise ValueError("Expected finite positive compartment volumes")
    if blood_ml + myocardial_label_ml > whole_ml + 1e-8:
        raise ValueError("Blood and myocardium must form disjoint subsets of the heart")
    return {
        "labelled_blood_and_myocardium": blood_ml / (blood_ml + myocardial_label_ml),
        "full_heart_with_effective_remainder": blood_ml / whole_ml,
        "fixed_anchor_myocardial_label": blood_ml / (blood_ml + anchor_myocardial_label_ml),
    }


def mixture_rho(blood_fraction, rho_blood, rho_other, law):
    """Effective resistivity (ohm m) for ideal parallel or series arrangements."""
    if not 0 <= blood_fraction <= 1:
        raise ValueError("Blood fraction must be in [0, 1]")
    if not all(math.isfinite(rho) and rho > 0 for rho in (rho_blood, rho_other)):
        raise ValueError("Component resistivities must be finite and positive")
    if law == "parallel":
        return 1 / (blood_fraction / rho_blood + (1 - blood_fraction) / rho_other)
    if law == "series":
        return blood_fraction * rho_blood + (1 - blood_fraction) * rho_other
    raise ValueError(f"Unknown mixing law: {law}")
