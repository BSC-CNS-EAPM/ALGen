"""Shadow of ``utils.utils`` with a faster Tanimoto path. Same values, less work.

Re-exports everything from ``utils.utils`` unchanged and overrides two functions:

  compute_tanimoto_init  memoised, so round N only fingerprints what round N-1
                         added instead of re-fingerprinting the whole specific set.
  tanimoto2              identical, minus the Morgan generator that utils.py
                         rebuilds on every single call.

Nothing else is touched. ``utils/utils.py`` is not modified, so other people's
runs are unaffected.

utils.py:180 constructs ``GetMorganGenerator(radius=4)`` inside the reference loop
and utils.py:194 constructs another per candidate, while ``compute_tanimoto_init``
re-parses and re-fingerprints the entire growing reference set every round.

The other half of the fix is not in this file: doing the Tanimoto comparison LAST,
on the molecules that already cleared QED and SAscore, rather than on everything
that cleared the ring filters. See computing_properties_generated_set in
generator_antitarget_coldstart_batched.py.

Measured together on one real round (round 20: 3,017 new molecules against a
29,774-molecule specific set): 105.1 s -> 8.0 s, with identical output.

Self-check (values must match utils.utils exactly):
    python -m utils.utils_antitarget [specific_set.smi]
"""

import os
import multiprocessing

import numpy as np

import rdkit.Chem as Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs

from .utils import *          # noqa: F401,F403  -- shadow, keep every other symbol

# One generator for the process. It holds no per-molecule state.
# radius=4 + sparse COUNT fingerprint, matching utils.py exactly.
_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=4)

# Keyed on the raw line as read from the file, NOT stripped or canonicalised --
# the key must be the same bytes utils.py fed to MolFromSmiles. Grows to the size
# of the specific set (~65k entries at the end of a 40-round block) and dies with
# the process at the outer boundary, where the set resets to max_molecules anyway.
_FP_CACHE = {}


def compute_tanimoto_init(specific_set):
    """As ``utils.utils.compute_tanimoto_init`` (utils.py:168), memoised.

    Same silent-drop semantics: a line RDKit cannot parse is skipped rather than
    raised, so the returned list may be shorter than the file.
    """
    fps = []

    with open(specific_set, 'r') as f:
        for line in f:
            fp = _FP_CACHE.get(line)
            if fp is None:
                try:
                    fp = _FPGEN.GetSparseCountFingerprint(Chem.MolFromSmiles(line))
                except Exception:
                    continue          # matches the bare `except: pass` at utils.py:183
                _FP_CACHE[line] = fp
            fps.append(fp)

    return fps


def tanimoto2(compound, specific_set_fps, ta_direction):
    """As ``utils.utils.tanimoto2`` (utils.py:189), minus the per-call generator."""
    comp_fps = _FPGEN.GetSparseCountFingerprint(Chem.MolFromSmiles(compound))

    sims = DataStructs.BulkTanimotoSimilarity(comp_fps, specific_set_fps)

    if ta_direction == '<':
        return np.mean(sims), np.max(sims)
    elif ta_direction == '>':
        return np.mean(sims), np.max(sims), sims
    else:
        raise ValueError('Indicate the ta_direction: < or >')


# Reference fingerprints for the forked workers. Assigned just before the fork;
# children inherit it copy-on-write and never write to it.
_MP_FPS = None


def _sweep(smiles_chunk):
    """Worker body. Reads _MP_FPS inherited from the parent at fork time."""
    return [tanimoto2(s, _MP_FPS, '<') for s in smiles_chunk]


def tanimoto_many(smiles_list, specific_set_fps, ta_direction):
    """``tanimoto2`` for a whole candidate list. Same values, same order.

    ``_MP_FPS`` is a module global set immediately before the fork so children
    inherit the reference fingerprints copy-on-write. Passing them as an argument
    would pickle ~65k sparse vectors per task and cost more than it saves.

    Serial fallback (identical result) when workers==1, when the list is too
    small to be worth a fork, or for ta_direction '>' -- that branch returns the
    full per-molecule sims list, and shipping ~65k floats per molecule back from
    a worker is slower than just computing it here.

    OFF unless ALGEN_FILTER_WORKERS is set: this forks a process that has already
    initialised TensorFlow and, on --gres=gpu:1, a CUDA context. Children touch
    nothing but RDKit so it is safe in practice, but verify on the target node
    first -- the failure mode is a hung multi-hour job, not a crash.
    """
    global _MP_FPS

    # Up front, because _sweep hardcodes '<' -- without this a garbage direction
    # would be silently treated as '<' on the parallel path.
    if ta_direction not in ('<', '>'):
        raise ValueError('Indicate the ta_direction: < or >')

    workers = int(os.environ.get('ALGEN_FILTER_WORKERS') or 1)
    if workers <= 1 or ta_direction == '>' or len(smiles_list) < 500:
        return [tanimoto2(s, specific_set_fps, ta_direction) for s in smiles_list]

    _MP_FPS = specific_set_fps                       # must precede the fork
    n = len(smiles_list)
    chunks = [smiles_list[i * n // workers:(i + 1) * n // workers] for i in range(workers)]

    # fork, not spawn: spawn would re-pickle _MP_FPS into every child.
    # Pool.map preserves submission order, so concatenating contiguous chunks
    # rebuilds the serial list exactly. Do not switch to imap_unordered.
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        parts = pool.map(_sweep, chunks)

    return [r for part in parts for r in part]


def _demo():
    """Assert this module agrees with utils.utils, and show what the cache buys.

    Pass a real specific-set .smi to make the numbers representative; the
    built-in molecules are distinct but far fewer than a late-round reference.
    """
    import os, sys, tempfile, time
    from . import utils as ref

    if len(sys.argv) > 1:
        path, tmp = sys.argv[1], False
        # >500, or tanimoto_many takes its serial fallback and measures nothing.
        cands = [l.strip() for l in open(path) if l.strip()][::3][:600]
    else:
        # Distinct molecules -- repeats would let the cache score a fake win.
        # Two independent alkyl chains on one prefixable anilinopyrrolopyrimidine,
        # so every string is valid and unique.
        smis = ['{}Oc1ccc(N{}c2ncnc3[nH]ccc23)cc1'.format('C' * (1 + a), 'C' * b)
                for a in range(30) for b in range(30)]
        assert len(set(smis)) == len(smis) == 900
        with tempfile.NamedTemporaryFile('w', suffix='.smi', delete=False) as fh:
            fh.write(''.join(s + '\n' for s in smis[:700]))
            fh.write('this-is-not-a-molecule\n')   # exercise the silent-drop path
            path, tmp = fh.name, True
        cands = smis[500:]

    t = time.time(); fps_ref = ref.compute_tanimoto_init(path); t_ref = time.time() - t
    t = time.time(); fps_new = compute_tanimoto_init(path); t_cold = time.time() - t
    # The cache pays off ACROSS rounds, so the second call is the one that matters.
    t = time.time(); fps_warm = compute_tanimoto_init(path); t_warm = time.time() - t
    assert len(fps_ref) == len(fps_new) == len(fps_warm)
    print(f'compute_tanimoto_init  {len(fps_ref)} fps  ref {t_ref:.2f}s  '
          f'new cold {t_cold:.2f}s  new warm {t_warm:.2f}s')

    t = time.time(); exp = [ref.tanimoto2(s, fps_ref, '<') for s in cands]; t_ref = time.time() - t
    t = time.time(); got = [tanimoto2(s, fps_new, '<') for s in cands]; t_new = time.time() - t
    for (m0, x0), (m1, x1) in zip(exp, got):
        assert abs(m0 - m1) < 1e-12 and abs(x0 - x1) < 1e-12, (m0, m1, x0, x1)
    print(f'tanimoto2              {len(cands) * len(fps_ref):,} pairs  '
          f'ref {t_ref:.2f}s  new {t_new:.2f}s')

    # tanimoto_many must reproduce the serial list exactly, in order.
    w = int(os.environ.get('ALGEN_FILTER_WORKERS') or 1)
    t = time.time(); many = tanimoto_many(cands, fps_new, '<'); t_many = time.time() - t
    assert len(many) == len(exp)
    for (m0, x0), (m1, x1) in zip(exp, many):
        assert abs(m0 - m1) < 1e-12 and abs(x0 - x1) < 1e-12, (m0, m1, x0, x1)
    print(f'tanimoto_many          workers={w}  {t_many:.2f}s  '
          f'({t_ref / max(t_many, 1e-9):.2f}x vs utils.utils)'
          + ('   [serial - set ALGEN_FILTER_WORKERS to fork]' if w <= 1 else ''))

    if tmp:
        os.unlink(path)
    print('OK - values match utils.utils exactly')


if __name__ == '__main__':
    _demo()
