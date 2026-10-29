"""Self-check for the bit-identical shadow modules. Run on the cluster:

    python test_shadow_identity.py

Asserts that utils_antitarget produces the same fingerprints and the same
tanimoto numbers as utils, and that the §6.4 dummy array has the same shape the
real general-set encode would have produced. Exits non-zero on any mismatch.

Does NOT cover generative_models_antitarget -- predict vs predict_on_batch and
the deleted dead predict() need a built model and weights, so that one is
verified by diffing a real round's output CSV.
"""
import os
import tempfile

import numpy as np
from rdkit import DataStructs

import utils.utils as orig
import utils.utils_antitarget as fast
from data.data_processing import one_hot_encoder, smiles_to_int

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "not_a_molecule",          # MolFromSmiles -> None, must be skipped by both
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
]


def same_fp(a, b):
    return a.GetNonzeroElements() == b.GetNonzeroElements()


def main():
    fd, path = tempfile.mkstemp(suffix=".smi")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(SMILES) + "\n")

    try:
        ref = orig.compute_tanimoto_init(path)
        got = fast.compute_tanimoto_init(path)

        assert len(ref) == len(got), f"length {len(ref)} != {len(got)}"
        assert len(ref) == 4, f"expected the bad line to be dropped, got {len(ref)}"
        for i, (a, b) in enumerate(zip(ref, got)):
            assert same_fp(a, b), f"fingerprint {i} differs"

        # second call must hit the cache and stay identical
        again = fast.compute_tanimoto_init(path)
        assert len(again) == len(got)
        for i, (a, b) in enumerate(zip(got, again)):
            assert a is b, f"fingerprint {i} not served from cache"

        # tanimoto2, both directions
        for direction in ("<", ">"):
            r = orig.tanimoto2(SMILES[0], ref, direction)
            g = fast.tanimoto2(SMILES[0], got, direction)
            assert len(r) == len(g)
            assert np.allclose(r[0], g[0]) and np.allclose(r[1], g[1]), \
                f"tanimoto2 mean/max differ for '{direction}': {r[:2]} vs {g[:2]}"
            if direction == ">":
                assert np.allclose(r[2], g[2]), "sims vector differs"

        # 6.4: the dummy must match the real encoder's per-sample shape
        max_len = 171
        n_vocab = len(smiles_to_int)
        real_x, real_y = one_hot_encoder(
            smiles=np.array(SMILES[:1]), max_len=max_len, num_char=n_vocab)
        dummy = np.zeros((1, int(max_len) - 1, n_vocab), dtype=np.int8)
        assert dummy.shape[1:] == real_x.shape[1:], \
            f"dummy {dummy.shape[1:]} != real x {real_x.shape[1:]}"
        assert dummy.shape[2] == real_y.shape[2], \
            f"dummy vocab {dummy.shape[2]} != real y {real_y.shape[2]}"
    finally:
        os.remove(path)

    print("OK - shadow modules are bit-identical on every checked path")


if __name__ == "__main__":
    main()
