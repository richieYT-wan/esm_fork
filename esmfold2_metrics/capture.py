"""Capture the model outputs that `ESMFold2InputBuilder.fold()` drops.

`fold()` returns a `MolecularComplexResult`. That object has the token-level PAE
and a token-level pLDDT (the mean over the atoms of a token). OpenDDE computes
ipSAE with the pLDDT of the CA atom, so we also need the per-atom pLDDT, the
atom-to-token map, the atom names and the chain of each token. These exist in
the raw model output and in the feature dict, but `decode()` does not pass them
on. `CapturingBuilder` keeps a copy of them and leaves `fold()` unchanged, so
no file under `esm/` has to be edited.
"""

from dataclasses import dataclass

import numpy as np
import torch

from esm.models.esmfold2.constants import MOL_TYPE_PROTEIN
from esm.models.esmfold2.processor import ESMFold2InputBuilder
from esmfold2_metrics.ipsae import IPSAECalculator


@dataclass
class RawFoldOutputs:
    """CPU copies of the tensors needed to score a fold outside of `esm`.

    N_s = number of diffusion samples, N_a = padded atom count, L = token count.
    """

    pae: torch.Tensor  # (N_s, L, L) expected PAE in angstrom, bins 0-32
    plddt_per_atom: torch.Tensor  # (N_s, N_a) pLDDT in 0-1
    coords: torch.Tensor  # (N_s, N_a, 3) predicted atom coordinates
    atom_to_token: torch.Tensor  # (N_a,) token index of each atom
    atom_mask: torch.Tensor  # (N_a,) False for padding atoms
    atom_names: np.ndarray  # (N_a,) atom name such as "CA", "" for padding
    token_chain: np.ndarray  # (L,) chain id of each token, as given in the input
    token_mol_type: torch.Tensor  # (L,) 0 = protein


def decode_atom_names(chars: torch.Tensor) -> np.ndarray:
    """Turn the (N_a, 4) integer atom-name features back into strings.

    The features store each character as `ord(c) - 32`, with 0 for a space
    (`encode_atom_name` in `prepare_input.py`).
    """
    names = []
    for row in chars.tolist():
        names.append("".join(chr(c + 32) for c in row).strip())
    return np.array(names, dtype=object)


def raw_from_model_output(
    output: dict, features: dict, chain_infos: list
) -> RawFoldOutputs:
    """Build `RawFoldOutputs` from what `decode()` receives."""
    if output.get("pae") is None:
        raise ValueError("Model output has no PAE (row-sharded Fold-CP run?).")
    asym_to_chain = {c.asym_id: c.chain_id for c in chain_infos}
    asym_id = features["asym_id"][0].cpu().tolist()
    return RawFoldOutputs(
        pae=output["pae"].detach().float().cpu(),
        plddt_per_atom=output["plddt_per_atom"].detach().float().cpu(),
        coords=output["sample_atom_coords"].detach().float().cpu(),
        atom_to_token=features["atom_to_token"][0].cpu(),
        atom_mask=features["atom_attention_mask"][0].cpu().bool(),
        atom_names=decode_atom_names(features["ref_atom_name_chars"][0].cpu()),
        token_chain=np.array([asym_to_chain[a] for a in asym_id], dtype=object),
        token_mol_type=features["mol_type"][0].cpu(),
    )


class CapturingBuilder(ESMFold2InputBuilder):
    """`ESMFold2InputBuilder` that stores the raw outputs of the last `fold()`.

    Use it exactly like the parent class. After `fold()`, `self.raw` holds a
    `RawFoldOutputs` for all diffusion samples of that call.
    """

    raw: RawFoldOutputs | None = None

    def decode(self, output, features, chain_infos, **kwargs):
        """Save the raw outputs, then decode as usual."""
        self.raw = raw_from_model_output(output, features, chain_infos)
        return super().decode(output, features, chain_infos, **kwargs)


def residue_arrays(raw: RawFoldOutputs, sample: int):
    """Residue-level inputs for `IPSAECalculator.compute`, for one sample.

    One residue is the CA atom of a protein token. Residues of other molecule
    types (ligands, nucleic acids) are skipped, as OpenDDE skips residues
    without a CA. pLDDT is rescaled to 0-100 when all values are at most 1,
    using the same rule as OpenDDE.
    """
    tok_of_atom = raw.atom_to_token
    is_protein_atom = raw.token_mol_type[tok_of_atom] == MOL_TYPE_PROTEIN
    is_ca = torch.as_tensor(raw.atom_names == "CA") & raw.atom_mask & is_protein_atom
    ca_atoms = torch.nonzero(is_ca).squeeze(-1)
    ca_tokens = tok_of_atom[ca_atoms]

    plddt_atoms = raw.plddt_per_atom[sample]
    if plddt_atoms[raw.atom_mask].max() <= 1.0:
        plddt_atoms = plddt_atoms * 100.0

    pae = raw.pae[sample]
    return {
        "pae_res": pae.index_select(0, ca_tokens).index_select(1, ca_tokens),
        "plddt_res": plddt_atoms[ca_atoms],
        "coords_res": raw.coords[sample][ca_atoms],
        "chains_res": raw.token_chain[ca_tokens.numpy()],
    }


def ipsae_all_samples(
    raw: RawFoldOutputs,
    calculator: IPSAECalculator | None = None,
    binder_chain: str = "H",
    target_chain: str = "T",
) -> list[dict]:
    """ipSAE metrics for every diffusion sample, in sample order."""
    calculator = calculator or IPSAECalculator()
    return [
        calculator.compute(
            **residue_arrays(raw, i),
            binder_chain=binder_chain,
            target_chain=target_chain,
        )
        for i in range(raw.pae.shape[0])
    ]
