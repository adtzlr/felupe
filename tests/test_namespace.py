# SPDX-License-Identifier: GPL-3.0-or-later

import felupe as fem


def test_all_names_are_reachable():
    missing = [name for name in fem.__all__ if not hasattr(fem, name)]
    assert missing == [], f"listed in __all__ but not importable: {missing}"


def test_star_import():
    namespace = {}
    exec("from felupe import *", namespace)
    for name in fem.__all__:
        assert name in namespace


def test_constitutive_material_does_not_need_tensortrax():
    # the decorator is defined in felupe/constitution/_base.py and uses only
    # NumPy, so it must not sit behind the optional tensortrax import
    assert fem.constitutive_material is fem.constitution.constitutive_material


if __name__ == "__main__":
    test_all_names_are_reachable()
    test_star_import()
    test_constitutive_material_does_not_need_tensortrax()
