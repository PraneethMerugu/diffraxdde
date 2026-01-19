"""Abstract base class for history buffers."""

import equinox as eqx
from jaxtyping import Array, Float


__all__ = ["AbstractHistory"]


class AbstractHistory(eqx.Module):
    """
    Protocol for history buffers in DDE solving.
    
    All history implementations must provide:
    - `update(t, y, dy)`: Add a new point to history
    - `evaluate(t)`: Query history at time t
    
    History buffers are immutable; `update` returns a new history instance.
    """
    
    def update(
        self, 
        t: Float[Array, ""], 
        y: Float[Array, "*state"], 
        dy: Float[Array, "*state"]
    ) -> "AbstractHistory":
        """
        Add a new point to the history buffer (immutable operation).
        
        Args:
            t: Time value
            y: State value at time t
            dy: Derivative of state at time t
            
        Returns:
            New history instance with the point added
        """
        raise NotImplementedError
    
    def evaluate(self, t: Float[Array, ""], **kwargs) -> Float[Array, "*state"]:
        """
        Evaluate history at time t using interpolation.
        
        Args:
            t: Query time
            **kwargs: Implementation-specific options
            
        Returns:
            Interpolated state value at time t
        """
        raise NotImplementedError
