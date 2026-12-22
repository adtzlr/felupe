# SPDX-License-Identifier: GPL-3.0-or-later

import subprocess
import sys


def test_import():
    import felupe as fem

    assert hasattr(fem, "constitution")


def test_import_scipy_lazy():
    """The import of FElupe doesn't import the SciPy modules which are slow to import
    and which are only used by a few functions (#1297)."""

    code = "\n".join(
        [
            "import sys",
            "import scipy.sparse.linalg",
            "before = set(sys.modules)",
            "import felupe",
            "print(' '.join(sorted(set(sys.modules) - before)))",
        ]
    )
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    modules = output.stdout.split()

    assert "felupe" in modules

    for name in ["interpolate", "special", "constants", "optimize", "spatial", "fft"]:
        package = f"scipy.{name}"
        imported = [m for m in modules if m == package or m.startswith(package + ".")]
        assert not imported, f"import felupe imports {package}"


def test_import_without_tensortrax():
    """All names of the top-level namespace are importable without tensortrax, e.g.
    ``constitutive_material`` which doesn't depend on tensortrax (#1383, #1384)."""

    code = "\n".join(
        [
            "import sys",
            "sys.modules['tensortrax'] = None",
            "import felupe",
            "assert not hasattr(felupe, 'MaterialAD')",
            "assert hasattr(felupe, 'constitutive_material')",
            "missing = [name for name in felupe.__all__ if not hasattr(felupe, name)]",
            "assert not missing, missing",
            "from felupe import *",
        ]
    )
    subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    test_import()
    test_import_scipy_lazy()
    test_import_without_tensortrax()
