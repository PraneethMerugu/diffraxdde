
import diffrax
from diffraxdde import RetardedWrapper

inner = diffrax.Kvaerno5()
solver = RetardedWrapper(inner)
expected_attrs = ["scan_kind", "tableau", "root_finder"]

print("Checking attributes on Wrapped(Kvaerno5):")
for attr in expected_attrs:
    if hasattr(solver, attr):
        print(f"PASS: {attr} -> {getattr(solver, attr)}")
    else:
        print(f"FAIL: {attr} not found")
