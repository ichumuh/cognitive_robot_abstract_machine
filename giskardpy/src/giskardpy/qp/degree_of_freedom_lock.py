"""
Locks that keep degrees of freedom at rest within the velocity bounds of the QP.
"""

from __future__ import annotations

from dataclasses import dataclass

import krrood.symbolic_math.symbolic_math as sm
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom

# %% locks


@dataclass(kw_only=True)
class DegreeOfFreedomLock:
    """
    Brings a degree of freedom to rest and keeps it there while it is active, whatever
    the constraints ask for.
    """

    degree_of_freedom: DegreeOfFreedom
    """
    The degree of freedom that is locked.
    """

    is_active: sm.Scalar
    """
    Whether the degree of freedom has to stand still.
    """
