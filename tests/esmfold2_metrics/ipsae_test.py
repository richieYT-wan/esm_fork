"""Tests for esmfold2_metrics ipSAE: parity with OpenDDE and capture of raw ESMFold2 outputs.

The parity test needs the OpenDDE repo. It looks in $OPENDDE_ROOT, then in
~/ab-develop/projects/uc_bind_pred/OpenDDE, and is skipped if neither exists.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from esm.models.esmfold2 import layers as _layers
from esm.models.esmfold2.prepare_input import encode_atom_name
from esm.models.esmfold2.types import ProteinInput, StructurePredictionInput
from esmfold2_metrics.capture import (
    CapturingBuilder,
    RawFoldOutputs,
    decode_atom_names,
    ipsae_all_samples,
    residue_arrays,
)
from esmfold2_metrics.ipsae import IPSAECalculator
from tests.conftest import CHAIN_A, CHAIN_B

OPENDDE_ROOT = Path(
    os.environ.get("OPENDDE_ROOT", "~/ab-develop/projects/uc_bind_pred/OpenDDE")
).expanduser()


@pytest.fixture(autouse=True)
def _force_reference_attention(monkeypatch):
    """flash-attn imports on a CPU box but needs a CUDA runtime to run."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(_layers, "FLASH_ATTN_AVAILABLE", False)


def load_opendde_calculator():
    """Import OpenDDE's ipsae.py by path, or skip the test if it is missing."""
    path = OPENDDE_ROOT / "opendde" / "metrics" / "ipsae.py"
    if not path.exists():
        pytest.skip(f"OpenDDE not found at {OPENDDE_ROOT}")
    spec = importlib.util.spec_from_file_location("opendde_ipsae_ref", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IPSAECalculator()


def synthetic_complex(seed: int, plddt_scale: float):
    """Three chains (H, T0, T1) placed so that H and T0 are in contact.

    Returns a biotite AtomArray plus per-token PAE, per-atom pLDDT and the
    atom-to-token map. One token is one residue with atoms N, CA, C.
    """
    from biotite.structure import AtomArray

    rng = np.random.default_rng(seed)
    lengths = {"H": 30, "T0": 40, "T1": 20}
    offsets = {"H": 0.0, "T0": 6.0, "T1": 40.0}
    n_res = sum(lengths.values())
    atoms = AtomArray(n_res * 3)
    atom_to_token = np.repeat(np.arange(n_res), 3)
    res = 0
    for chain, n in lengths.items():
        for r in range(n):
            base = np.array([3.8 * r, offsets[chain], 0.0]) + rng.normal(0, 0.8, 3)
            for k, name in enumerate(["N", "CA", "C"]):
                a = res * 3 + k
                atoms.coord[a] = base + np.array([k - 1.0, 0.0, 0.0])
                atoms.atom_name[a] = name
                atoms.res_name[a] = "ALA"
                atoms.res_id[a] = res + 1
                atoms.chain_id[a] = chain
                atoms.element[a] = name[0]
            res += 1
    pae = rng.uniform(0.5, 20.0, (n_res, n_res)).astype(np.float32)
    plddt = (rng.uniform(0.3, 0.95, n_res * 3) * plddt_scale).astype(np.float32)
    return atoms, pae, plddt, atom_to_token


@pytest.mark.parametrize("plddt_scale", [1.0, 100.0])
def test_matches_opendde_reference(plddt_scale):
    """Every metric agrees with OpenDDE on the same inputs, for both pLDDT scales."""
    reference = load_opendde_calculator()
    atoms, pae, plddt, atom_to_token = synthetic_complex(0, plddt_scale)
    expected = reference._compute(
        atoms,
        pae,
        plddt,
        atom_to_token,
        atoms.coord,
        binder_chain="H",
        target_chain="T",
    )

    # Build the residue-level inputs the way `residue_arrays` does
    ca = np.where(atoms.atom_name == "CA")[0]
    scaled = plddt * 100.0 if plddt.max() <= 1.0 else plddt
    tok = atom_to_token[ca]
    got = IPSAECalculator().compute(
        pae_res=torch.as_tensor(pae)[tok][:, tok],
        plddt_res=torch.as_tensor(scaled)[ca],
        coords_res=torch.as_tensor(atoms.coord)[ca],
        chains_res=atoms.chain_id[ca],
        binder_chain="H",
        target_chain="T",
    )
    assert set(got) == set(expected)
    for key, value in expected.items():
        np.testing.assert_allclose(
            got[key], value, rtol=1e-5, atol=1e-6, equal_nan=True
        )


def test_perfect_pae_gives_high_score_and_bad_pae_gives_zero():
    """Sanity check of the two extremes, independent of OpenDDE."""
    atoms, pae, plddt, atom_to_token = synthetic_complex(1, 100.0)
    ca = np.where(atoms.atom_name == "CA")[0]
    kwargs = dict(
        plddt_res=torch.as_tensor(plddt)[ca],
        coords_res=torch.as_tensor(atoms.coord)[ca],
        chains_res=atoms.chain_id[ca],
    )
    good = IPSAECalculator().compute(pae_res=torch.zeros(len(ca), len(ca)), **kwargs)
    bad = IPSAECalculator().compute(pae_res=torch.full((len(ca),) * 2, 30.0), **kwargs)
    assert good["ipsae_interface_max"] > 0.9
    assert bad["ipsae_interface_max"] == 0.0


def test_missing_binder_gives_error_result():
    """A complex without chain H returns NaN and sets the error flag."""
    result = IPSAECalculator().compute(
        pae_res=torch.zeros(4, 4),
        plddt_res=torch.full((4,), 90.0),
        coords_res=torch.zeros(4, 3),
        chains_res=np.array(["T0", "T0", "T1", "T1"]),
    )
    assert result["ipsae_error"] is True


def test_atom_name_round_trip():
    """`decode_atom_names` inverts `encode_atom_name`, and padding decodes to ''."""
    names = ["N", "CA", "CB", "OXT", "C1'", ""]
    chars = torch.tensor([encode_atom_name(n) for n in names])
    assert list(decode_atom_names(chars)) == names


def test_residue_arrays_select_protein_ca_atoms():
    """Only valid CA atoms of protein tokens are kept, with their own chain and pLDDT."""
    # tokens: 0,1 = protein chain H, 2 = ligand (atom named CA, like calcium), 3 = protein T0
    names = np.array(["N", "CA", "CA", "CA", "CA", "", ""], dtype=object)
    atom_to_token = torch.tensor([0, 0, 1, 2, 3, 0, 0])
    raw = RawFoldOutputs(
        pae=torch.arange(16, dtype=torch.float32).reshape(1, 4, 4),
        plddt_per_atom=torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0]]),
        coords=torch.arange(21, dtype=torch.float32).reshape(1, 7, 3),
        atom_to_token=atom_to_token,
        atom_mask=torch.tensor([1, 1, 1, 1, 1, 0, 0], dtype=torch.bool),
        atom_names=names,
        token_chain=np.array(["H", "H", "L", "T0"], dtype=object),
        token_mol_type=torch.tensor([0, 0, 3, 0]),
    )
    out = residue_arrays(raw, 0)
    assert list(out["chains_res"]) == ["H", "H", "T0"]
    # scaled from 0-1 to 0-100, CA atoms are atoms 1, 2 and 4
    np.testing.assert_allclose(out["plddt_res"], [20.0, 30.0, 50.0], rtol=1e-5)
    assert out["pae_res"].shape == (3, 3)
    assert out["pae_res"][0, 2].item() == 3.0  # token 0 -> token 3


def test_capture_and_ipsae_on_tiny_model(tiny_esmfold2, ccd_subset):
    """A real (tiny, random) fold keeps its raw outputs and yields finite ipSAE."""
    builder = CapturingBuilder()
    spi = StructurePredictionInput(
        sequences=[
            ProteinInput(id="H", sequence=CHAIN_A),
            ProteinInput(id="T0", sequence=CHAIN_B),
        ]
    )
    results = builder.fold(
        tiny_esmfold2,
        spi,
        num_loops=1,
        num_sampling_steps=2,
        num_diffusion_samples=2,
        seed=0,
        lm_dropout=None,
    )
    raw = builder.raw
    n_tokens = len(CHAIN_A) + len(CHAIN_B)
    assert len(results) == 2
    assert raw.pae.shape == (2, n_tokens, n_tokens)
    assert list(raw.token_chain) == ["H"] * len(CHAIN_A) + ["T0"] * len(CHAIN_B)

    arrays = residue_arrays(raw, 0)
    assert arrays["pae_res"].shape == (n_tokens, n_tokens)

    metrics = ipsae_all_samples(raw)
    assert len(metrics) == 2
    for m in metrics:
        assert "ipsae_error" not in m
        assert 0.0 <= m["ipsae_interface_max"] <= 1.0
        assert np.isfinite(m["pdockq2"])
