"""Tests for the helper functions of the root-level runner `run_esmfold2.py`."""

import re

from run_esmfold2 import design_name, make_input


def test_make_input_names_chains_h_then_t0_to_tn():
    """The VHH is chain H and each target is T0, T1, ... in the given order."""
    spi = make_input("EVQL", ["AAAA", "CCCC"])
    assert [c.id for c in spi.sequences] == ["H", "T0", "T1"]
    assert [c.sequence for c in spi.sequences] == ["EVQL", "AAAA", "CCCC"]


def test_design_name_format_and_determinism():
    """Name is `<prefix>_id_<6-digit row>_<12 hex>` and depends on the sequences."""
    name = design_name("pre", 3, "EVQL", ["AAAA"])
    assert re.fullmatch(r"pre_id_000003_[0-9a-f]{12}", name)
    assert name == design_name("pre", 3, "EVQL", ["AAAA"])
    assert name != design_name("pre", 3, "EVQM", ["AAAA"])
