"""
Typing utilities for DiffraxDDE.

Provides runtime type checking using jaxtyping + beartype with optional disabling
for production environments.
"""

import os
from beartype.typing import Callable, TypeVar
from jaxtyping import jaxtyped

try:
    from beartype import beartype as _beartype_checker
    BEARTYPE_AVAILABLE = True
except ImportError:
    BEARTYPE_AVAILABLE = False
    _beartype_checker = None


F = TypeVar('F', bound=Callable)


def _should_check_types() -> bool:
    """Check if runtime type checking should be enabled."""
    # Check environment variable
    env_var = os.environ.get('DIFFRAXDDE_TYPE_CHECK', '1').lower()
    if env_var in ('0', 'false', 'no', 'off'):
        return False
    
    # Disabled if beartype not available
    if not BEARTYPE_AVAILABLE:
        return False
    
    return True


def typechecked(func: F) -> F:
    """
    Decorator for runtime type checking using jaxtyping + beartype.
    
    Validates function arguments and return values against jaxtyping annotations
    at runtime. Provides helpful error messages for shape mismatches.
    
    Can be disabled by setting environment variable:
        DIFFRAXDDE_TYPE_CHECK=0
    
    Example:
        >>> from jaxtyping import Float, Array
        >>> @typechecked
        ... def evaluate(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        ...     return self.history.evaluate(t)
        
        >>> # This will raise a helpful error:
        >>> evaluate(jnp.array([1.0, 2.0]))  # Wrong shape!
        BeartypeCallHintParamViolation: Parameter t violates type hint 
        Float[Array, ""], as Float[Array, "2"] received instead
    
    Args:
        func: Function to decorate
        
    Returns:
        Type-checked function (or original if checking disabled)
    """
    if not _should_check_types():
        # Return original function if type checking disabled
        return func
    
    # Apply jaxtyped + beartype
    return jaxtyped(typechecker=_beartype_checker)(func)


__all__ = ['typechecked', 'BEARTYPE_AVAILABLE']
