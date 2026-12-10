"""Physical and normalized representations of one affine magnetic actuator."""
from dataclasses import dataclass
import numpy as np
from filters.tunable_notch.squid import PHI0

@dataclass(frozen=True)
class FluxMap:
    """Map a single normalized qubit coordinate to the filter flux on the common trajectory."""
    ratio: float
    offset: float = 0.

    def __post_init__(self):
        """Allow reversed loop orientation and fixed offsets but reject nonfinite values."""
        if not np.isfinite([self.ratio,self.offset]).all():
            raise ValueError("Flux map must be finite")

    def filter_flux(self,qubit_flux):
        """Return filter flux in flux quanta given the qubit loop flux in flux quanta."""
        u=np.asarray(qubit_flux)
        if not np.isfinite(u).all():
            raise ValueError("Nonfinite normalized flux")
        return self.ratio*u+self.offset

    @classmethod
    def from_physical(cls,mq,mf,phi_q0=0.,phi_f0=0.):
        """Eliminate the one current using mutuals in H and fixed offsets in Wb."""
        if not np.isfinite([mq,mf,phi_q0,phi_f0]).all() or mq==0:
            raise ValueError("Finite parameters and nonzero qubit mutual required")
        r=mf/mq
        return cls(r,(phi_f0-r*phi_q0)/PHI0)


def physical_fluxes(current_a,mq,mf,phi_q0=0.,phi_f0=0.):
    """Evaluate both physical loop fluxes (Wb) at the same scalar or array of currents."""
    current=np.asarray(current_a)
    if not np.isfinite(current).all() or not np.isfinite([mq,mf,phi_q0,phi_f0]).all():
        raise ValueError("Physical inputs must be finite")
    return mq*current+phi_q0,mf*current+phi_f0
