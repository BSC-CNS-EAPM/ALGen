"""Prove the batched decoder is correct: B must not change the molecules.

Batched decoding produces different molecules from the serial code by design,
so there is no reference output to diff against. The property that CAN be
checked is batch invariance -- molecule i is determined by (base_seed, i) alone,
so decoding at B=1, B=7 and B=500 must give byte-identical SMILES.

If that holds, the per-sequence RNG is wired correctly, the padding of the final
partial batch is not leaking, and stateful rows are independent at the real
batch size (not just at the probe's B=8).

    python tests/check_batch_invariance.py --weights <general_weights.hdf5> --max_len 171 \
        --quant 997 --top_p 0.95

The default --quant 37 yields only about one valid molecule, which is too few to
compare; 997 gives ~30. Runs on CPU in about a minute. Exits non-zero on mismatch.
Not named test_*.py on purpose: it needs weights, so `pytest` must not collect it.
"""
import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

from data.data_processing import smiles_to_int
from models.generative_models_batched import lstm_model, generate_batch_lockstep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="an .hdf5 the driver would load")
    ap.add_argument("--max_len", required=True, type=int, help="int(length_scanner(general_set))")
    ap.add_argument("--quant", type=int, default=37, help="attempts; keep small, and NOT a multiple of any batch below")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 7, 500])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--base_seed", type=int, default=12345)
    args = ap.parse_args()

    n_vocab = len(smiles_to_int)
    dummy = np.zeros((1, args.max_len - 1, n_vocab), dtype=np.int8)

    model = lstm_model(dummy, dummy)
    model.load_weights(args.weights)

    # Same construction as model_vae() at generator:456-458.
    latent_input = Input(shape=(128,))
    latent_to_states_model = Model(
        latent_input, [model.layers[5](latent_input), model.layers[6](latent_input)])

    # Any fixed latent seed works -- we are testing invariance, not chemistry.
    latent_seed = np.random.default_rng(0).standard_normal((1, 128)).astype("float32")

    results = {}
    for B in args.batches:
        _, samples, not_valid, attempts = generate_batch_lockstep(
            model, latent_to_states_model, latent_seed,
            sampling_temp=args.temp, n_vocab=n_vocab, scale=args.scale,
            quant=args.quant, base_seed=args.base_seed, gen_batch=B,
            top_p=args.top_p, max_len=args.max_len, size=n_vocab)
        results[B] = samples
        print(f"  B={B}: {len(samples)} valid / {attempts} attempts")

    ref_B = args.batches[0]
    ref = results[ref_B]
    ok = True
    for B in args.batches[1:]:
        if results[B] == ref:
            print(f"MATCH   B={B} vs B={ref_B}")
        else:
            ok = False
            print(f"DIFFER  B={B} vs B={ref_B}")
            for i, (a, b) in enumerate(zip(ref, results[B])):
                if a != b:
                    print(f"    first difference at index {i}: {a!r} != {b!r}")
                    break
            if len(ref) != len(results[B]):
                print(f"    lengths differ: {len(ref)} vs {len(results[B])}")

    print()
    if ok:
        print("PASS - output is batch-invariant. Tune gen_batch freely for speed.")
        return 0
    print("FAIL - output depends on gen_batch. The per-sequence RNG is not")
    print("       isolating molecules; do not run a campaign on this.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
