"""Batched decoder: B molecules per model call instead of one.

This is the 10x. It REPLACES the serial decode in
``models.generative_models.sample_smiles`` -- 223,000 ``predict_on_batch``
calls on a (1,1,51) tensor per round become ~55 calls on a (B,1,51) tensor.
Same weights, same graph, same arithmetic, same distributions.

IT DOES NOT REPRODUCE THE OLD MOLECULES, and it is not supposed to. It needs
its own baseline. See "What changes" below.

Correctness rests on stateful-RNN row independence, verified on this exact
build (tf 2.15.0) by ``probe_batched_stateful.py``: seeding 0.0e+00,
advancement 0.0e+00, cross-row bleed 0.0e+00.

What changes, and what does not
-------------------------------
UNCHANGED: the weights, the latent seed molecule for the round, ``scale``, the
Gaussian perturbation and its sigma, the softmax, the temperature transform,
nucleus sampling, ``max_len``, and every downstream filter.

CHANGED: which random draws land in which molecule. Molecule *i* is now drawn
from its own ``default_rng([base_seed, i])`` instead of from a shared global
stream consumed in decode order. Same distributions, different bookkeeping.

The payoff is that generation becomes BATCH-INVARIANT: decoding at B=1 and
B=500 gives byte-identical molecules, and inserting or dropping a molecule
upstream no longer shifts every molecule after it. That invariance is the only
practical way to verify the batching is correct at all, since there is no
reference output to diff against.

Both RNG consumers are per-index, not just token sampling:
  * the latent perturbation  (generative_models.py:153 draws it globally today)
  * the nucleus sample       (utils.py:165 draws it globally today)
Seeding only the second would leave the output batch-DEPENDENT and defeat the
whole point.
"""

import gc

import numpy as np
import tensorflow as tf
from tensorflow.keras.backend import clear_session
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.models import Model

from rdkit import Chem

from data.data_processing import int_to_smiles, smiles_to_int

# Re-exported untouched.
from models.generative_models import lstm_model, generate  # noqa: F401


def build_gen_model_batched(model, size, batch):
    """Rebuild the decoder at batch_shape=(batch,1,size).

    Mirrors generator_antitarget_coldstart.py:462-467 exactly, changing only the
    batch dimension. LSTM and Dense weight shapes do not depend on batch size,
    so the weight copy is valid -- confirmed by the probe.
    """
    decoder_inputs = Input(batch_shape=(batch, 1, size))
    decoder_lstm = LSTM(256, return_sequences=True, stateful=True)(decoder_inputs)
    decoder_outputs = Dense(size, activation='softmax')(decoder_lstm)
    gen_model = Model(decoder_inputs, decoder_outputs)

    for i in range(1, 3):
        gen_model.layers[i].set_weights(model.layers[i + 6].get_weights())

    return gen_model


def nucleus_sample_rng(probs, p, rng):
    """As ``utils.utils.nucleus_sample`` (utils.py:151-165) but on a private RNG.

    Identical selection logic -- sort descending, keep while cumulative <= p,
    guarantee at least one token, renormalise. Only the draw is per-sequence.
    """
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumulative = np.cumsum(sorted_probs)
    kept = sorted_idx[cumulative <= p]
    if kept.size == 0:
        kept = sorted_idx[:1]
    top_probs = probs[kept]
    top_probs = top_probs / top_probs.sum()
    return rng.choice(kept, p=top_probs)


def _decode_chunk(gen_model_B, latent_to_states_model, latents, rngs, n_vocab,
                  sampling_temp, top_p, max_len, n_real):
    """Decode one full batch in lockstep. Returns n_real strings.

    ``latents`` is always exactly B rows -- a stateful model cannot accept a
    short final batch, so the caller pads. Only the first n_real are returned.
    """
    B = latents.shape[0]

    h, c = latent_to_states_model.predict_on_batch(latents)
    gen_model_B.layers[1].reset_states(states=[h, c])

    startidx = smiles_to_int["!"]
    x = np.zeros((B, 1, n_vocab), dtype=np.float32)
    x[:, 0, startidx] = 1

    sequences = [""] * B
    done = np.zeros(B, dtype=bool)
    done[n_real:] = True          # padding rows: decode but never read

    for _ in range(max_len):
        preds_all = gen_model_B.predict_on_batch(x)[:, -1, :]   # ONE call, all rows
        x = np.zeros((B, 1, n_vocab), dtype=np.float32)

        for i in range(n_real):
            if done[i]:
                continue
            preds = preds_all[i]

            # Identical to sample_smiles: temperature AFTER softmax via np.power.
            if sampling_temp != 1.0:
                preds = np.power(preds, 1.0 / sampling_temp)
                preds = preds / np.sum(preds)

            if top_p is not None:
                sampleidx = nucleus_sample_rng(preds, top_p, rngs[i])
            else:
                sampleidx = np.argmax(preds)

            samplechar = int_to_smiles[str(sampleidx)]
            if samplechar != "E":
                sequences[i] += samplechar
                x[i, 0, sampleidx] = 1
            else:
                done[i] = True

        if done.all():
            break

    return sequences[:n_real]


def generate_batch_lockstep(model, latent_to_states_model, latent_seed,
                            sampling_temp, n_vocab, scale, quant, base_seed,
                            gen_batch=500, top_p=None, attempt_recorder=None,
                            max_len=None, size=None):
    """Drop-in replacement for ``generate_batch`` with lockstep decoding.

    Signature differs from the original: it takes the full ``model`` (to rebuild
    the decoder at batch B) and a ``base_seed``, and drops ``protein`` -- the
    protein path is dead code in the antitarget drivers and is not worth
    carrying into a rewrite unverified.

    ``quant`` keeps its original meaning: the number of ATTEMPTS, not the number
    of valid molecules (generative_models.py:146 counts attempts).
    """
    if size is None:
        size = n_vocab

    B = int(min(gen_batch, quant))
    gen_model_B = build_gen_model_batched(model, size, B)

    # Molecule i is fully determined by (base_seed, i) -- independent of B, of
    # quant, and of anything drawn before it. This is what makes the output
    # batch-invariant.
    seeds = np.random.SeedSequence(base_seed).spawn(quant)
    rngs_all = [np.random.default_rng(s) for s in seeds]
    latents_all = np.array(
        [latent_seed[0] + scale * r.standard_normal(latent_seed.shape[1])
         for r in rngs_all],
        dtype=np.float32)

    samples, mols = [], []
    total_attempts = 0

    for start in range(0, quant, B):
        n_real = min(B, quant - start)
        chunk = latents_all[start:start + n_real]

        if n_real < B:
            # Stateful models require a fixed batch size. Pad by repeating the
            # last real row; those rows are decoded and discarded, and by the
            # probe's independence check they cannot affect the real ones.
            pad = np.repeat(chunk[-1:], B - n_real, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        print(f"Decoding batch {start}-{start + n_real} of {quant} "
              f"| valid so far: {len(mols)}")

        outs = _decode_chunk(gen_model_B, latent_to_states_model, chunk,
                             rngs_all[start:start + n_real], n_vocab,
                             sampling_temp, top_p, max_len, n_real)

        for out in outs:
            total_attempts += 1
            mol = Chem.MolFromSmiles(out)
            if mol:
                mols.append(mol)
                samples.append(out)
                is_valid = True
            else:
                is_valid = False
            if attempt_recorder is not None:
                attempt_recorder.append({'smiles': out, 'valid': is_valid})

    clear_session()
    tf.keras.backend.clear_session()
    gc.collect()

    not_valid = total_attempts - len(mols)
    print(f"\nCollected {len(mols)} valid molecules after {total_attempts} "
          f"attempts ({not_valid} invalid).")

    return mols[:quant], samples[:quant], not_valid, total_attempts
