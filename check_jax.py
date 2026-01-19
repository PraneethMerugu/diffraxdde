import jax
import sys
print(f"JAX Version: {jax.__version__}")

try:
    from jax.base import Primitive
    print("Found in jax.base")
except ImportError:
    pass

try:
    from jax.core import Primitive
    print("Found in jax.core")
except ImportError:
    pass

try:
    from jax.extend.core import Primitive
    print("Found in jax.extend.core")
except ImportError:
    pass

try:
    from jax._src.core import Primitive
    print("Found in jax._src.core")
except ImportError:
    pass
