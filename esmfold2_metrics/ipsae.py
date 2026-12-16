"""ipSAE, pDockQ, pDockQ2 and LIS for one binder against all target chains.

The math is copied from OpenDDE (`opendde/metrics/ipsae.py`, adapted from the
Dunbrack ipSAE preprint). OpenDDE first builds a per-residue table from a
biotite AtomArray. Here the table is built from ESMFold2 tensors instead (see
`esmfold2_metrics/capture.py`), so the calculator takes residue-level arrays directly.
Everything after the residue table is unchanged, so both codes give the same
numbers for the same input. `tests/esmfold2_metrics/ipsae_test.py` checks this.
"""

import math
import re

import numpy as np
import torch


def match_chain_mask(chains: np.ndarray, chain_spec: str) -> np.ndarray:
    """Boolean mask of residues whose chain is `chain_spec` plus optional digits.

    `T` matches `T`, `T0`, `T1`, ... so all target chains are grouped together.
    """
    pattern = re.compile(rf"^{re.escape(chain_spec)}\d*$")
    return np.array([bool(pattern.match(str(c))) for c in chains], dtype=bool)


class IPSAECalculator:
    """Computes ipSAE, pDockQ, pDockQ2 and LIS from residue-level tensors."""

    def __init__(
        self,
        pae_cutoff: float = 10.0,
        dist_cutoff: float = 10.0,
        pdockq_cutoff: float = 8.0,
    ):
        self.pae_cutoff = pae_cutoff
        self.dist_cutoff = dist_cutoff
        self.pdockq_cutoff = pdockq_cutoff

    @staticmethod
    def _calc_d0_scalar(L, pair_type: str = "protein") -> float:
        """TM-score d0 for a length L, as a python float."""
        L = float(L)
        min_value = 2.0 if pair_type == "nucleic_acid" else 1.0
        d0 = 1.24 * (L - 15) ** (1.0 / 3.0) - 1.8 if L > 27 else min_value
        return max(min_value, d0)

    @staticmethod
    def _calc_d0_tensor(L: torch.Tensor, pair_type: str = "protein") -> torch.Tensor:
        """TM-score d0 for a tensor of lengths."""
        L = L.to(torch.float32)
        min_value = 2.0 if pair_type == "nucleic_acid" else 1.0
        d0 = torch.where(
            L > 27,
            1.24 * torch.clamp(L - 15.0, min=1e-8).pow(1.0 / 3.0) - 1.8,
            torch.full_like(L, min_value),
        )
        return torch.clamp(d0, min=min_value)

    @staticmethod
    def _ptm_func(x: torch.Tensor, d0) -> torch.Tensor:
        """TM-score term 1 / (1 + (x / d0)^2)."""
        if not isinstance(d0, torch.Tensor):
            d0 = torch.as_tensor(d0, dtype=x.dtype, device=x.device)
        return 1.0 / (1.0 + (x / d0) ** 2.0)

    @torch.no_grad()
    def compute(
        self,
        pae_res: torch.Tensor,
        plddt_res: torch.Tensor,
        coords_res: torch.Tensor,
        chains_res: np.ndarray,
        binder_chain: str = "H",
        target_chain: str = "T",
    ) -> dict:
        """Compute all metrics for one sample.

        Args:
            pae_res: (n_res, n_res) PAE in angstrom, one row per residue.
            plddt_res: (n_res,) pLDDT of the CA atom of each residue, scale 0-100.
            coords_res: (n_res, 3) CA coordinates.
            chains_res: (n_res,) chain id of each residue.
            binder_chain: exact chain id of the binder (for example `H`).
            target_chain: chain id prefix of the targets (`T` matches T0, T1, ...).

        Returns:
            Dict of python floats. On failure all values are NaN and
            `ipsae_error` is True, as in OpenDDE.
        """
        try:
            # OpenDDE runs this on CPU because of GPU memory limits
            pae_res = pae_res.to(torch.float32).cpu()
            dtype = pae_res.dtype
            plddt_res = plddt_res.to(dtype).cpu()
            coords = coords_res.to(dtype).cpu()
            device = "cpu"
            chains_np = np.asarray(chains_res)

            if len(chains_np) == 0:
                return self._empty_result()

            distances = torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0)).squeeze(0)

            c1_mask_np = match_chain_mask(chains_np, target_chain)
            c2_mask_np = chains_np == binder_chain
            if not c1_mask_np.any() or not c2_mask_np.any():
                return self._empty_result()
            c1_indices = torch.as_tensor(np.where(c1_mask_np)[0], dtype=torch.long)
            c2_indices = torch.as_tensor(np.where(c2_mask_np)[0], dtype=torch.long)

            # pDockQ and pDockQ2
            pdockq_t = torch.zeros((), dtype=dtype)
            pdockq2_t = torch.zeros((), dtype=dtype)
            mean_plddt_t = torch.zeros((), dtype=dtype)

            contact_mask = distances <= self.pdockq_cutoff
            interface_mask = contact_mask.index_select(0, c1_indices).index_select(
                1, c2_indices
            )
            npairs = int(interface_mask.sum().item())

            if npairs > 0:
                c1_in_if = interface_mask.any(dim=1)
                c2_in_if = interface_mask.any(dim=0)
                c1_if_idx = c1_indices[c1_in_if]
                c2_if_idx = c2_indices[c2_in_if]
                interface_plddts = torch.cat(
                    [plddt_res[c1_if_idx], plddt_res[c2_if_idx]]
                )
                mean_plddt_t = interface_plddts.mean()

                x_q1 = mean_plddt_t * math.log10(npairs)
                pdockq_t = 0.724 / (1.0 + torch.exp(-0.052 * (x_q1 - 152.611))) + 0.018

                pae_c1c2 = pae_res.index_select(0, c1_indices).index_select(
                    1, c2_indices
                )
                pae_contacts = pae_c1c2[interface_mask]
                mean_ptm = self._ptm_func(pae_contacts, 10.0).mean()
                x_q2 = mean_plddt_t * mean_ptm
                pdockq2_t = 1.31 / (1.0 + torch.exp(-0.075 * (x_q2 - 84.733))) + 0.005

            # LIS
            sub_pae = pae_res.index_select(0, c1_indices).index_select(1, c2_indices)
            valid_lis = sub_pae[sub_pae <= 12.0]
            lis_t = (
                ((12.0 - valid_lis) / 12.0).mean()
                if valid_lis.numel() > 0
                else torch.zeros((), dtype=dtype)
            )

            def calc_directional_scores(idxA: torch.Tensor, idxB: torch.Tensor):
                """ipSAE and ipTM for aligned residues in A, scored on B."""
                sub_pae_ab = pae_res.index_select(0, idxA).index_select(1, idxB)
                valid_mask = sub_pae_ab < self.pae_cutoff
                valid_f = valid_mask.to(dtype)
                counts = valid_f.sum(dim=1).clamp_min(1.0)
                has_any = valid_mask.any(dim=1)

                # ipTM: no PAE mask, d0 from full interchain length
                n0chn = idxA.numel() + idxB.numel()
                d0chn = self._calc_d0_scalar(n0chn)
                ptm_chn_full = self._ptm_func(sub_pae_ab, d0chn)
                row_mean_iptm = ptm_chn_full.mean(dim=1)

                # ipSAE global: same d0, masked by pae_cutoff
                row_mean_chn = (ptm_chn_full * valid_f).sum(dim=1) / counts
                row_mean_chn = torch.where(
                    has_any, row_mean_chn, torch.zeros_like(row_mean_chn)
                )

                # ipSAE interface: d0 from residues in any valid pair
                n0dom = int(valid_mask.any(dim=1).sum().item()) + int(
                    valid_mask.any(dim=0).sum().item()
                )
                d0dom = self._calc_d0_scalar(n0dom)
                ptm_dom = self._ptm_func(sub_pae_ab, d0dom)
                row_mean_dom = (ptm_dom * valid_f).sum(dim=1) / counts
                row_mean_dom = torch.where(
                    has_any, row_mean_dom, torch.zeros_like(row_mean_dom)
                )

                # ipSAE local: per-row d0 from the row's valid count
                n0res = valid_mask.sum(dim=1)
                d0res = self._calc_d0_tensor(n0res)
                ptm_res = 1.0 / (1.0 + (sub_pae_ab / d0res.unsqueeze(1)) ** 2.0)
                row_mean_res = (ptm_res * valid_f).sum(dim=1) / counts
                row_mean_res = torch.where(
                    has_any, row_mean_res, torch.zeros_like(row_mean_res)
                )

                zero = torch.zeros((), dtype=dtype, device=device)
                return {
                    "iptm": row_mean_iptm.max() if row_mean_iptm.numel() else zero,
                    "chn": row_mean_chn.max() if row_mean_chn.numel() else zero,
                    "dom": row_mean_dom.max() if row_mean_dom.numel() else zero,
                    "res": row_mean_res.max() if row_mean_res.numel() else zero,
                }

            res_AB = calc_directional_scores(c1_indices, c2_indices)
            res_BA = calc_directional_scores(c2_indices, c1_indices)
            _mx = torch.maximum
            _mn = torch.minimum

            return {
                "ipsae_local_max": _mx(res_AB["res"], res_BA["res"]).item(),
                "ipsae_interface_max": _mx(res_AB["dom"], res_BA["dom"]).item(),
                "ipsae_global_max": _mx(res_AB["chn"], res_BA["chn"]).item(),
                "iptm_global_max": _mx(res_AB["iptm"], res_BA["iptm"]).item(),
                "ipsae_local_min": _mn(res_AB["res"], res_BA["res"]).item(),
                "ipsae_interface_min": _mn(res_AB["dom"], res_BA["dom"]).item(),
                "ipsae_global_min": _mn(res_AB["chn"], res_BA["chn"]).item(),
                "iptm_global_min": _mn(res_AB["iptm"], res_BA["iptm"]).item(),
                "pdockq": float(pdockq_t.item()),
                "pdockq2": float(pdockq2_t.item()),
                "lis": float(lis_t.item()),
                "npairs_pdockq": npairs,
                "mean_plddt_interface": float(mean_plddt_t.item()),
            }
        except Exception as e:
            print(f"  [ERROR] Failed to compute IPSAE metrics: {e}")
            return self._empty_result()

    @staticmethod
    def _empty_result() -> dict:
        """All-NaN result with the error flag set."""
        nan = float("nan")
        keys = [
            "ipsae_local_max",
            "ipsae_interface_max",
            "ipsae_global_max",
            "iptm_global_max",
            "ipsae_local_min",
            "ipsae_interface_min",
            "ipsae_global_min",
            "iptm_global_min",
            "pdockq",
            "pdockq2",
            "lis",
            "mean_plddt_interface",
        ]
        out = {k: nan for k in keys}
        out["npairs_pdockq"] = 0
        out["ipsae_error"] = True
        return out
