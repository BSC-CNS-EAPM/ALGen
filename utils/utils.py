import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rdkit.Chem as Chem
from rdkit.Chem import rdMolDescriptors, Descriptors, Lipinski, QED, rdFingerprintGenerator, rdmolops
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem import AllChem, DataStructs
from . import sascorer

import matplotlib.pyplot as plt
import seaborn as sns

import selfies as sf
import deepsmiles as ds

from collections import Counter

import os
import subprocess
import multiprocessing


def code_version():
    '''
    One-line description of the ALGen sources actually being executed.

    Runs are launched straight from a working tree rather than an installed
    package, so the report has to record what the code was at launch time, not
    what the remote happens to hold later. Resolution is anchored to this file
    rather than the cwd, since jobs run with --chdir set to the results dir.

    Never raises: a missing git binary, a non-repo copy of the sources or a slow
    filesystem all degrade to a plain string.
    '''
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args):
        done = subprocess.run(['git', '-C', repo] + list(args),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=30)
        if done.returncode != 0:
            raise RuntimeError('git ' + ' '.join(args) + ' failed')
        return done.stdout.decode('utf-8', 'replace').strip()

    try:
        commit = git('rev-parse', 'HEAD')
        branch = git('rev-parse', '--abbrev-ref', 'HEAD')
        # A dirty tree means the commit alone does not describe what ran.
        dirty = ' + UNCOMMITTED CHANGES' if git('status', '--porcelain') else ''
        return commit + ' (' + branch + ')' + dirty
    except Exception:
        return 'unknown - not a git checkout'


def write_report(train_size, val_size, test_size, test_loss, test_acc, epochs, batch_size, sampling_temp, top_p, 
                 quantity_requested, valid_generated, total_attempts, not_valid, name, outdir, 
                 execution_time=None, seed=None, weights_file=None, val_size_param=None, test_size_param=None,
                 qed_threshold=None, ab_mps_threshold=None, sascore_threshold=None, tanimoto_threshold=None, ta_direction=None, 
                 subset=None, mw=None, skip_third_filter=None, trifurcated=None, zw_min_dist=None, restart=None, 
                 scale=None, gen_seed=None, inner_al=None, round_num=None, general_smiles=None, specific_smiles=None):
    with open(outdir + "/report_" + name + '.out', 'w+') as r:
        r.write('#######################################\n')
        r.write('Report for generative run ' + name + '\n')
        r.write('ALGen source revision: ' + code_version() + '\n')
        r.write('#######################################\n')
        
        # Input data
        if general_smiles is not None:
            r.write('General training set file: ' + str(general_smiles) + '\n')
        if specific_smiles is not None:
            r.write('Specific training set file: ' + str(specific_smiles) + '\n')
        if weights_file is not None:
            r.write('Pretrained weights file: ' + str(weights_file) + '\n')
        r.write('#######################################\n')
        
        # Training parameters
        r.write('Model trained for: ' + str(epochs)+ ' epoch(s)\n')
        r.write('Chosen batch size: ' + str(batch_size)+ '\n')
        if val_size_param is not None:
            r.write('Validation split: ' + str(val_size_param) + '\n')
        if test_size_param is not None:
            r.write('Test split: ' + str(test_size_param) + '\n')
        r.write('#######################################\n')
        
        # Generation parameters
        r.write('Sampling temperature: ' + str(sampling_temp)+ '\n')
        r.write('Top-p (nucleus) sampling: ' + str(top_p if top_p is not None else 'Disabled')+ '\n')
        if scale is not None:
            r.write('Latent noise scale: ' + str(scale) + '\n')
        r.write('Random seed: ' + str(seed if seed is not None else 'Not set')+ '\n')
        if gen_seed is not None:
            r.write('Generation seed: ' + str(gen_seed) + '\n')
        r.write('Quantity requested: ' + str(quantity_requested) + '\n')
        r.write('#######################################\n')
        
        # Active learning parameters
        if inner_al is not None:
            r.write('Inner AL cycles: ' + str(inner_al) + '\n')
        if round_num is not None:
            r.write('Current round: ' + str(round_num) + '\n')
        if restart is not None:
            r.write('Restart mode: ' + str(restart) + '\n')
        
        # Filter thresholds
        if qed_threshold is not None:
            r.write('QED threshold: ' + str(qed_threshold) + '\n')
        if ab_mps_threshold is not None:
            r.write('AB-MPS max threshold: ' + str(ab_mps_threshold) + '\n')
        if sascore_threshold is not None:
            r.write('SAscore threshold: ' + str(sascore_threshold) + '\n')
        if tanimoto_threshold is not None:
            r.write('Tanimoto threshold: ' + str(tanimoto_threshold) + '\n')
        if ta_direction is not None:
            r.write('Tanimoto direction: ' + str(ta_direction) + '\n')
        if subset is not None:
            r.write('Subset optimizer: ' + str(subset) + '\n')
        if mw is not None:
            r.write('Molecular weight range: ' + str(mw[0]) + '-' + str(mw[1]) + '\n')
        if skip_third_filter is not None:
            r.write('Skip PAINS/Brenk/NIH/CHEMBL filter: ' + str(skip_third_filter) + '\n')
        if trifurcated is not None:
            r.write('Trifurcated filter (min branch size): ' + str(trifurcated) + '\n')
        if zw_min_dist is not None:
            r.write('Zwitterion endpoint filter (min_bonds): ' + str(zw_min_dist) + '\n')
        r.write('#######################################\n')
        
        # Dataset sizes
        r.write('Train size: ' + str(train_size)+ '\n')
        r.write('Validation size: ' + str(val_size)+ '\n')
        r.write('Test size: ' + str(test_size)+ '\n')
        r.write('#######################################\n')
        
        # Model performance
        r.write('Test loss: ' + str(test_loss)+ '\n')
        r.write('Test accuracy: ' + str(test_acc)+ '\n')
        r.write('#######################################\n')
        
        # Generation results
        r.write('Tried to generate ' + str(total_attempts) + ' compounds and ' + str(not_valid) + ' were not valid\n')
        r.write('Valid molecules generated: ' + str(valid_generated) + '\n')
        if total_attempts > 0:
            success_rate = (float(valid_generated) / float(total_attempts)) * 100
        else:
            success_rate = 0.0
        r.write('Success rate: ' + str(success_rate) + '%\n')
        r.write('#######################################\n')
        
        # Execution time
        if execution_time is not None:
            r.write('Total execution time (s): ' + str(execution_time) + '\n')
            import time
            r.write('Total execution time (human): ' + time.strftime("%H:%M:%S", time.gmtime(execution_time)) + '\n')

def to_gpu():
    try:
        print('Num GPUs available {}'.format(tf.config.experimental.list_physical_devices('GPU')))

    except:
        print('Tensorflow did not find any NVIDIA GPU or Tensorflow-GPU is not installed.')

def plot_acc_loss(history, name, output_dir):
    fig, (axis1, axis2) = plt.subplots(nrows=1, ncols=2, figsize=(16,6))

    axis1.plot(history.history["acc"], label='Train', linewidth=3)
    axis1.plot(history.history["val_acc"], label='Validation', linewidth=3)
    axis1.set_title('Model accuracy', fontsize=16, color="white")
    axis1.set_ylabel('accuracy')
    axis1.set_xlabel('epoch')
    axis1.legend(loc='lower right')

    axis2.plot(history.history["loss"], label='Train', linewidth=3)
    axis2.plot(history.history["val_loss"], label='Validation', linewidth=3)
    axis2.set_title('Model loss', fontsize=16, color="white")
    axis2.set_ylabel('loss')
    axis2.set_xlabel('epoch')
    axis2.legend(loc='upper right')

    plt.savefig(output_dir + '/' + name + "_accuracy_loss.png", format='png')

    return 0


def sample_with_temp(preds, sampling_temp):

    streched = np.log(preds) / sampling_temp
    streched_probs = np.exp(streched) / np.sum(np.exp(streched))

    return np.random.choice(range(len(streched)), p=streched_probs)

# Nucleus (top-p) sampling helper
def nucleus_sample(probs, p=0.9):
    # probs: numpy array of probabilities
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumulative = np.cumsum(sorted_probs)
    # keep tokens until cumulative probability > p
    cutoff = cumulative <= p
    # ensure at least one token
    kept = sorted_idx[cutoff]
    if kept.size == 0:
        kept = sorted_idx[:1]
    top_probs = probs[kept]
    top_probs = top_probs / top_probs.sum()
    return np.random.choice(kept, p=top_probs)


# One Morgan generator for the process; it holds no per-molecule state. The
# previous code built a fresh one inside the reference loop and again per
# candidate, which dominated the Tanimoto cost.
# radius=4 + sparse COUNT fingerprint.
_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=4)

# Keyed on the raw line as read from the file, NOT stripped or canonicalised:
# the key must be the same bytes that were fed to MolFromSmiles. Grows to the
# size of the specific set and dies with the process at the outer boundary,
# where the set resets anyway.
_FP_CACHE = {}


def compute_tanimoto_init(specific_set):
    """Fingerprint the specific set, memoised across inner cycles.

    Round N only fingerprints what round N-1 added instead of re-fingerprinting
    the whole growing set. Measured on one antitarget round (3,017 new molecules
    against a 29,774-molecule specific set), this plus the shared generator took
    the Tanimoto stage from 105.1 s to 8.0 s with identical output.

    Silent-drop semantics are preserved: a line RDKit cannot parse is skipped
    rather than raised, so the returned list may be shorter than the file.
    """
    fps = []

    with open(specific_set, 'r') as f:
        for line in f:
            fp = _FP_CACHE.get(line)
            if fp is None:
                try:
                    fp = _FPGEN.GetSparseCountFingerprint(Chem.MolFromSmiles(line))
                except Exception:
                    continue          # was a bare `except: pass`
                _FP_CACHE[line] = fp
            fps.append(fp)

    return fps


def tanimoto2(compound, specific_set_fps, ta_direction):
    """Similarity of one candidate against the reference fingerprints."""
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
    inherit the reference fingerprints copy-on-write. Passing them as an
    argument would pickle the whole sparse set per task and cost more than it
    saves.

    Serial fallback (identical result) when workers==1, when the list is too
    small to be worth a fork, or for ta_direction '>' -- that branch returns the
    full per-molecule sims list, and shipping it back from a worker is slower
    than computing it here.

    OFF unless ALGEN_FILTER_WORKERS is set: this forks a process that has
    already initialised TensorFlow and, on --gres=gpu:1, a CUDA context.
    Children touch nothing but RDKit so it is safe in practice, but verify on
    the target node first -- the failure mode is a hung multi-hour job, not a
    crash. Measured to saturate around 20 workers; beyond that fork overhead
    exceeds the work.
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
    chunks = [smiles_list[i * n // workers:(i + 1) * n // workers]
              for i in range(workers)]

    # fork, not spawn: spawn would re-pickle _MP_FPS into every child.
    # Pool.map preserves submission order, so concatenating contiguous chunks
    # rebuilds the serial list exactly. Do not switch to imap_unordered.
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        parts = pool.map(_sweep, chunks)

    return [r for part in parts for r in part]

def compute_properties(smi, qed_weights=None):
    '''
    '''
    print('smiles: ', smi)
    mol = Chem.MolFromSmiles(smi)

    sa = sascorer.calculateScore(mol)
    
    if qed_weights is not None:
        # Custom QED with specified weights.
        # The default mean weights are: 0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95 (MW, logP, HBD, HBA, PSA, RotB, AROM, ALARMS).
        qed = round(QED.qed(mol, qed_weights), 2) 
    else:
        # Default max weights
        qed = round(QED.weights_max(mol), 2)
        
    mw = Descriptors.ExactMolWt(mol)
    logp = round(Descriptors.MolLogP(mol), 2)
    tpsa = round(Descriptors.TPSA(mol), 2)
    nhd = Lipinski.NumHDonors(mol)
    nha = Lipinski.NumHAcceptors(mol)
    nrb = Lipinski.NumRotatableBonds(mol)
    nar = rdMolDescriptors.CalcNumAromaticRings(mol)
    # AB-MPS (AbbVie MPO for bRo5): |logD - 3| + nAR + nRB.
    # Here we use cLogP as a practical proxy for logD when logD is unavailable.
    ab_mps = round(abs(logp - 3.0) + nar + nrb, 2)

    return smi, sa, qed, mw, logp, tpsa, nhd, nha, nrb, nar, ab_mps

def apply_thresholds(df_gen_props, property_thresholds, mw=None, ta_direction=None):
    '''
    '''

    df_gen_props_t = df_gen_props.copy()

    qed_t, ab_mps_t, sascore_t, tanimoto_t = property_thresholds

    if qed_t is not None:
        df_gen_props_t = df_gen_props_t[df_gen_props_t['QED'] >= qed_t]
        print('  - Compounds after QED:', len(df_gen_props_t))
    else:
        print('  - Skipping QED filter (disabled).')

    if sascore_t is not None:
        df_gen_props_t = df_gen_props_t[df_gen_props_t['SAscore'] <= sascore_t]
        print('  - Compounds after SAscore:', len(df_gen_props_t))
    else:
        print('  - Skipping SAscore filter (disabled).')

    if ab_mps_t is not None:
        df_gen_props_t = df_gen_props_t[df_gen_props_t['AB_MPS'] <= ab_mps_t]
        print('  - Compounds after AB-MPS:', len(df_gen_props_t))
    else:
        print('  - Skipping AB-MPS filter (disabled).')

    if tanimoto_t is not None:
        if ta_direction == '<':
            df_gen_props_t = df_gen_props_t[df_gen_props_t['tan_max'] <= tanimoto_t]
        elif ta_direction == '>':
            df_gen_props_t = df_gen_props_t[df_gen_props_t['sims'].apply(lambda x: any(i >= tanimoto_t for i in x))]
        else:
            raise ValueError('Indicate the ta_direction: < or >')
        print('  - Compounds after tanimoto:', len(df_gen_props_t))
    else:
        print('  - Skipping tanimoto filter (disabled).')

    if mw:
        df_gen_props_t = df_gen_props_t[(df_gen_props_t['mw'] >= mw[0]) & (df_gen_props_t['mw'] <= mw[1])]
        print('  - Compounds after mw filter:', len(df_gen_props_t))
    else:
        print('  - Skipping mw filter (disabled).')

    selected_cols = ['smiles', 'SAscore', 'QED', 'mw', 'logp', 'tpsa', 'nHD', 'nHA', 'nRB', 'nAR', 'AB_MPS']
    for optional_col in ['tan_mean', 'tan_max']:
        if optional_col in df_gen_props_t.columns:
            selected_cols.append(optional_col)

    return df_gen_props_t[selected_cols]

def histogram_properties(df_initial, df_generated, property, out_dir):
    '''
    '''

    plt.figure(figsize=(15,10))
    sns.histplot(data=df_initial, x=property, color='gray', kde=True)
    sns.histplot(data=df_generated, x=property, color='lightgreen', kde=True)

    plt.title('{} Distributions'.format(property))
    plt.suptitle('Run: {}'.format(out_dir.split('/')[-1]))
    plt.legend(['Initial', 'Generated'])

    plt.savefig('{}/{}_{}_hist.png'.format(out_dir, out_dir.format('/')[-1], property), format='png')

def smiles2selfies(smiles_file):
    '''
    '''

    selfies_set = {}

    with open(smiles_file, 'r') as f:
        for smile in f:
            selfies_set[smile.strip()] = sf.encoder(smile.strip())
    
    char_alphabet =  sf.get_alphabet_from_selfies(selfies_set.values())
    char_alphabet.add("[nop]")
    char_alphabet = list(sorted(char_alphabet)) 

    return selfies_set, char_alphabet

def selfies_one_hot_encoder(selfies_set, char_alphabet):
    '''
    '''
    discard = 0

    one_hot_selfies = []
    labels = []

    pad_to_len = max(sf.len_selfies(s) for s in selfies_set)  # 5
    symbol_to_idx = {s: i for i, s in enumerate(char_alphabet)}

    for selfie in selfies_set:
        try:
            label, one_hot = sf.selfies_to_encoding(
            selfies=selfie,
            vocab_stoi=symbol_to_idx,
            pad_to_len=pad_to_len,
            enc_type="both"
            )

            one_hot_selfies.append(one_hot)
            labels.append(label)
        except:
            discard += 1
        
    print(discard)

    return np.array(one_hot_selfies)[:,0:-1,:], labels, np.array(one_hot_selfies)[:,1:,:]
    
def selfies_one_hot_decoder(one_hot_selfies, alphabet_char):
    '''
    '''
    
    selfies = []

    for one_hot_encoding in one_hot_selfies:
        selfie = sf.encoding_to_selfies(encoding=one_hot_encoding,
        vocab_itos=alphabet_char,
        enc_type='both'
        )

        selfies.append(selfie)
    
    return selfies

def remove_duplicates_tanimoto(set1, set2, threshold=1):
    """Remove duplicates molecules from set2 based on tanimoto similarity to
       to molecules in set1."""
    
    fingerprints_set1 = [AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048) for mol in set1]

    # Compute similarity and apply the threshold
    unique_molecules_set2 = []
    for mol in set2:
        fp_mol = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        similarities = DataStructs.BulkTanimotoSimilarity(fp_mol, fingerprints_set1)
        
        if not any(sim >= threshold for sim in similarities):
            unique_molecules_set2.append(mol)
    
    return unique_molecules_set2
    
def filter_unique_molecules(df1, df2, threshold=1):
    """Remove duplicates from the second dataframe it they already existed in
       the first df. It is applied when merging dfs between inners."""
       
    set1 = [Chem.MolFromSmiles(smi) for smi in df1['smiles']]
    set2 = [Chem.MolFromSmiles(smi) for smi in df2['smiles']]
    
    # Ensure no NoneType molecules (invalid SMILES)
    set1 = [mol for mol in set1 if mol is not None]
    set2_valid = [(mol, idx) for idx, mol in enumerate(set2) if mol is not None]
    
    # Apply remove duplicates
    set2_mols, set2_indices = zip(*set2_valid) if set2_valid else ([], [])
    unique_molecules_set2 = remove_duplicates_tanimoto(set1, set2_mols, threshold=threshold)
    
    # Get the indices of unique molecules and filter the second dataframe
    unique_indices = [set2_indices[i] for i, mol in enumerate(set2_mols) if mol in unique_molecules_set2]
    filtered_df2 = df2.iloc[unique_indices].reset_index(drop=True)
    
    return df1, filtered_df2

def filter_rings_8_atoms(mol):
    """Filter the molecules that have rings with 8 or more atoms"""
    try:
        rings = mol.GetRingInfo().AtomRings()
        #print(mol.GetRingInfo().NumRings())
        for ring in rings:        
            if len(ring) >= 8:
                try:
                    smiles = Chem.MolToSmiles(mol)
                    print('Ring with 8 or more atoms found on molecule with SMILES:', smiles)
                except RuntimeError as e:
                    print(f'Invalid molecule structure (could not generate SMILES): {e}')
                return None
        return mol
    except RuntimeError as e:
        print(f'Error processing molecule ring info: {e}')
        return None

def filter_3_more_fused_rings(mol):
    """Filter the molecules that have 3 or more fused rings"""
    rings = mol.GetRingInfo().AtomRings()
    # Flatten the list and count occurrences, then get items with count > 1
    fused_rings_idxs =  [idx for idx, count in Counter([i for t in rings for i in t]).items() if count > 1]
    if len(fused_rings_idxs) >= 4:
        # Check if these idxs are in the same ring to be considered all fused together
        intersected_rings = []
        for i, ring1 in enumerate(rings):
            for j, ring2 in enumerate(rings):
                if i < j:
                    intersection =  set(ring1).intersection(set(ring2))
                    if len(intersection) > 1:
                        intersected_rings.append([i, j])
        intersected_rings_idxs = [i for t in intersected_rings for i in t]
        unique = set(intersected_rings_idxs)
        if len(unique) < len(intersected_rings_idxs):
            print('3 or more fused rings found on molecule with SMILES:', Chem.MolToSmiles(mol))
            return None
        else:
            return mol
    else:
        return mol

def filter_n_more_fused_or_partitioned_rings(mol, min_cycles=4):
    """
    Keep the molecule (return mol) unless any fused ring system
    has min_cycles or more independent cycles (min_cycles=3 rejects
    tricyclic or higher, min_cycles=4 tetracyclic or higher).
    This function removes composite/perimeter rings before analysis.
    """
    from itertools import combinations

    ring_info = mol.GetRingInfo()
    raw_rings = [set(r) for r in ring_info.AtomRings()]
    if not raw_rings:
        return mol

    # --- 1) Remove composite/perimeter rings that are exactly the union of two smaller rings
    rings = list(raw_rings)
    is_composite = [False] * len(rings)
    for r_idx, R in enumerate(rings):
        for a_idx, b_idx in combinations(range(len(rings)), 2):
            if a_idx == r_idx or b_idx == r_idx:
                continue
            A = rings[a_idx]
            B = rings[b_idx]
            # only consider strictly-smaller contributors
            if len(A) >= len(R) or len(B) >= len(R):
                continue
            if len(A & B) >= 2 and (A | B) == R:
                is_composite[r_idx] = True
                break
    filtered_rings = [rings[i] for i in range(len(rings)) if not is_composite[i]]
    if not filtered_rings:
        filtered_rings = rings  # fallback

    # --- 2) Build fused ring adjacency (rings fused if they share >=2 atoms)
    fused_graph = {i: set() for i in range(len(filtered_rings))}
    for i, r1 in enumerate(filtered_rings):
        for j, r2 in enumerate(filtered_rings):
            if i < j and len(r1 & r2) > 1:
                fused_graph[i].add(j)
                fused_graph[j].add(i)

    # --- 3) Find connected components of the fused-ring graph
    visited = set()
    components = []
    for i in fused_graph:
        if i not in visited:
            stack = [i]
            comp = set()
            while stack:
                n = stack.pop()
                if n not in visited:
                    visited.add(n)
                    comp.add(n)
                    stack.extend(fused_graph[n])
            components.append(comp)

    # --- 4) For each fused component compute the cycle rank (true independent cycles)
    # If any component has cycle_rank >= min_cycles, reject molecule.
    for comp in components:
        union_atoms = set().union(*[filtered_rings[i] for i in comp])

        # Count edges in the induced subgraph over union_atoms
        edges = set()
        for bond in mol.GetBonds():
            a = bond.GetBeginAtomIdx(); b = bond.GetEndAtomIdx()
            if a in union_atoms and b in union_atoms:
                edges.add(tuple(sorted((a, b))))
        V = len(union_atoms)
        E = len(edges)

        # compute connected components count C of the induced subgraph (usually 1)
        adj = {a: set() for a in union_atoms}
        for a, b in edges:
            adj[a].add(b); adj[b].add(a)
        visited_atoms = set()
        C = 0
        for node in adj:
            if node not in visited_atoms:
                C += 1
                stack = [node]
                while stack:
                    n = stack.pop()
                    if n not in visited_atoms:
                        visited_atoms.add(n)
                        stack.extend(adj[n] - visited_atoms)

        cycle_rank = E - V + C
        if cycle_rank >= min_cycles:
            return None

    # If we got here, no fused component has >=min_cycles independent cycles -> keep
    return mol

def filter_3_4_rings_fused(mol):
    """Filter the molecules that have 3 or 4-atom rings fused with other rings"""
    rings = mol.GetRingInfo().AtomRings()
    for ring in rings:
        if len(ring) == 3 or len(ring) == 4:
            other_rings = [r for r in rings if r != ring]
            other_rings = set([i for t in other_rings for i in t])
            fused_rings_idxs = set(ring).intersection(other_rings)
            if len(fused_rings_idxs) > 1:
                print('Fused 3-4-atom rings found on molecule with SMILES:', Chem.MolToSmiles(mol))
                return None
    return mol

def filter_4_ring_with_substitutions(mol):
    """Filter the molecules that have 4-atom rings with more than 2 substitutions"""
    if not mol: return None
    rings = mol.GetRingInfo().AtomRings()
    for ring in rings:
        if len(ring) == 4:
            atoms = [mol.GetAtomWithIdx(i) for i in ring]
            bonds = [len(atom.GetNeighbors()) for atom in atoms]
            if sum([1 for b in bonds if b > 2]) > 2:
                print('4-atom ring with more than 2 substitutions found on molecule with SMILES:', Chem.MolToSmiles(mol))
                return None
    return mol

def filter_more_than_2_7rings(mol):
    """Filter the molecules that have 2 or more 7-membered rings"""
    rings = mol.GetRingInfo().AtomRings()
    count = 0
    for ring in rings:
        if len(ring) >= 7:
            count += 1
    if count >= 2:
        print('2 or more 7-membered rings found on molecules with SMILES:', Chem.MolToSmiles(mol))
        return None
    return mol

def filter_consecutive_nitrogens_ring(mol):
    """Filter the molecules that have consecutive nitrogens in a ring"""
    rings = mol.GetRingInfo().AtomRings()
    for ring in rings:
        atoms = [mol.GetAtomWithIdx(i).GetSymbol() for i in ring]
        if 'N' not in atoms: continue
        for i in range(len(ring)-1):
            if mol.GetAtomWithIdx(ring[i]).GetAtomicNum() == 7 and mol.GetAtomWithIdx(ring[i+1]).GetAtomicNum() == 7:
                print('Consecutive nitrogens in a ring found on molecule with SMILES:', Chem.MolToSmiles(mol))
                return None
        if mol.GetAtomWithIdx(ring[0]).GetAtomicNum() == 7 and mol.GetAtomWithIdx(ring[-1]).GetAtomicNum() == 7:
            print('Consecutive nitrogens in a ring found on molecule with SMILES:', Chem.MolToSmiles(mol))
            return None
    return mol

def filter_more_than_4_chiral_centers(mol):
    """Filter the molecules that have more than 4 chiral centers"""
    chiral = Chem.FindMolChiralCenters(mol)
    if len(chiral) > 4:
        print('More than 4 chiral centers found on molecule with SMILES:', Chem.MolToSmiles(mol))
        return None
    return mol

def filter_manual_SMARTS_pattens(mol):
    """Filter the molecules that have manual SMARTS patterns"""
    patterns = ['[C-]']
    for pattern in patterns:
        if mol.HasSubstructMatch(Chem.MolFromSmarts(pattern)):
            print('Manual SMARTS pattern found on molecule with SMILES:', Chem.MolToSmiles(mol), ' --> ', pattern)
            return None
    return mol

def filter_PAINS(mol):
    params_pains = FilterCatalogParams()
    params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    catalog_pains = FilterCatalog(params_pains)
    flag = catalog_pains.HasMatch(mol) # Check if there is a matching PAINS
    if flag:
        description = [entry.GetDescription() for entry in catalog_pains.GetMatches(mol)]
        print('PAINS found on molecule with SMILES:', Chem.MolToSmiles(mol), ' --> ', description)
        return None
    else:
        return mol

def filter_Brenk(mol):
    params_unwanted = FilterCatalogParams()
    params_unwanted.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    catalog_unwanted = FilterCatalog(params_unwanted)
    flag = catalog_unwanted.HasMatch(mol) # Check if there is a matching unwanted substructure
    if flag:
        description = [entry.GetDescription() for entry in catalog_unwanted.GetMatches(mol)]
        print('Brenk found on molecule with SMILES:', Chem.MolToSmiles(mol), ' --> ', description)
        return None
    else:
        return mol

def filter_NIH(mol):
    params_nih = FilterCatalogParams()
    params_nih.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)
    catalog_nih = FilterCatalog(params_nih)
    flag = catalog_nih.HasMatch(mol) # Check if there is a matching NIH
    if flag:
        description = [entry.GetDescription() for entry in catalog_nih.GetMatches(mol)]
        print('NIH found on molecule with SMILES:', Chem.MolToSmiles(mol), ' --> ', description)
        return None
    else:
        return mol
    
def filter_REOS(mol):
    """Adds Pat Walter's Chembl Filters.
        The filters are based on the REOS (Rapid Elimination Of Swill).
        The Catalog CHEMBL contains all these filters:
        CHEMBL = CHEMBL_Glaxo | CHEMBL_Dundee | CHEMBL_BMS | CHEMBL_SureChEMBL |
        CHEMBL_MLSMR | CHEMBL_Inpharmatica | CHEMBL_LINT"""
        
    params_reos = FilterCatalogParams()
    params_reos.AddCatalog(FilterCatalogParams.FilterCatalogs.CHEMBL)
    catalog_reos = FilterCatalog(params_reos)
    flag = catalog_reos.HasMatch(mol) # Check if there is a matching REOS
    if flag:
        description = [entry.GetDescription() for entry in catalog_reos.GetMatches(mol)]
        print('REOS found on molecule with SMILES:', Chem.MolToSmiles(mol), ' --> ', description)
        return None
    else:
        return mol

def is_trifurcated(
    mol,
    min_branch_size=3,
    exclude_rings=True
    ):
    """
    Returns the mol object if it contains a valid trifurcation center,
    otherwise returns None.

    Parameters
    ----------
    mol : RDKit Mol
        Molecule to analyze.
    min_branch_size : int
        Minimum branch size (including branch-start).
    exclude_rings : bool
        Whether to ignore trifurcations where the center is in a ring.
    """
    # SMARTS pattern for trifurcation (heavy atom connected to 3 branching atoms)
    TRIFURCATION_SMARTS = "[*;!H0]([$([*])])([$([*])])([$([*])])"
    TRIFURCATION_PATTERN = Chem.MolFromSmarts(TRIFURCATION_SMARTS)

    if mol is None:
        return None

    matches = mol.GetSubstructMatches(TRIFURCATION_PATTERN)
    if not matches:
        return None

    # DFS helper function to count branch size
    def count_branch_atoms(mol, start_idx, forbidden):
        visited = set(forbidden)
        stack = [start_idx]
        visited.add(start_idx)
        count = 0

        while stack:
            idx = stack.pop()
            count += 1
            atom = mol.GetAtomWithIdx(idx)
            for nbr in atom.GetNeighbors():
                nidx = nbr.GetIdx()
                if nidx not in visited:
                    visited.add(nidx)
                    stack.append(nidx)

        return count

    # Evaluate each match
    for match in matches:
        center_idx = match[0]
        branch_idxs = match[1:]
        center_atom = mol.GetAtomWithIdx(center_idx)

        # Skip rings if required
        if exclude_rings and center_atom.IsInRing():
            continue

        # Center must have at least 3 heavy neighbors
        heavy_neighbors = [
            a for a in center_atom.GetNeighbors()
            if a.GetAtomicNum() != 1
        ]
        if len(heavy_neighbors) < 3:
            continue

        # Branches must be distinct
        if len(set(branch_idxs)) != 3:
            continue

        # Check branches independently
        valid = True
        for i, bidx in enumerate(branch_idxs):
            forbidden = {center_idx} | set(branch_idxs[:i] + branch_idxs[i+1:])
            size = count_branch_atoms(mol, bidx, forbidden)

            if size < min_branch_size:
                valid = False
                break

        if valid:
            return mol  # It IS trifurcated

    return None  # No valid trifurcation found

def apply_structural_filters(df):
    """Apply structural filters of unwanted ring substructures"""

    df.dropna(subset=['mols'], inplace=True)  
    df['mols'] = df['mols'].apply(filter_rings_8_atoms)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_n_more_fused_or_partitioned_rings, min_cycles=4)
    df.dropna(subset=['mols'], inplace=True)
    # df['mols'] = df['mols'].apply(filter_3_4_rings_fused)
    # df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_4_ring_with_substitutions)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_more_than_2_7rings)
    df.dropna(subset=['mols'], inplace=True)
    # df['mols'] = df['mols'].apply(filter_consecutive_nitrogens_ring)
    # df.dropna(subset=['mols'], inplace=True)
    # df['mols'] = df['mols'].apply(filter_more_than_4_chiral_centers) 
    # df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_manual_SMARTS_pattens)
    df.dropna(subset=['mols'], inplace=True)
    
    return df

def apply_unwanted_substruct_filters(df):
    """Apply structural filters of PAINS, Brenk, and NIH"""

    df['mols'] = df['smiles'].apply(lambda smile: Chem.MolFromSmiles(smile) if pd.notna(smile) else None)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_PAINS)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_Brenk)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_NIH)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(filter_REOS)
    df.dropna(subset=['mols'], inplace=True)

    return df

def apply_trifurcated_filter(df, min_branch_size=3, exclude_rings=True):
    """Apply trifurcated center filter"""

    df['mols'] = df['smiles'].apply(lambda smile: Chem.MolFromSmiles(smile) if pd.notna(smile) else None)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(lambda mol: is_trifurcated(mol, min_branch_size, exclude_rings))
    df.dropna(subset=['mols'], inplace=True)

    return df


# ── Zwitterion endpoint filter ────────────────────────────────────────────────

_ZW_ACIDIC_PATS = [
    # FIXED 2026-11-17. Was "[CX3](=O)[OX2H1,OX1-]", which does not require the
    # carbonyl carbon to be carbon-bound, so it also matched a carbamic acid
    # anion N-C(=O)[O-]. The v3 campaign optimised into that loophole: of
    # rep2 s 53 unique molecules at docking score <= -10, 50 had NO carboxylic
    # acid, tetrazole or sulfonate -- their only acidic match was a carbamate on
    # a piperazine nitrogen. A free carbamate on a secondary amine decarboxylates
    # to the amine + CO2 in water, so those are not stable species at pH 7.4.
    # Carbamate ESTERS (R-O-C(=O)-NR2) never matched and are unaffected.
    # The exclusion keeps real acids including amino acids and dicarboxylates,
    # whose carboxyl carbon is bound to carbon, not nitrogen. Index stays 2:
    # a recursive SMARTS adds no atoms.
    (Chem.MolFromSmarts("[CX3;!$([CX3][#7])](=O)[OX2H1,OX1-]"), 2),  # carboxyl / carboxylate
    (Chem.MolFromSmarts("c1[nH,n-]nnn1"), 1),                     # tetrazole / tetrazolate
    (Chem.MolFromSmarts("S(=O)(=O)[OX2H1,OX1-]"), 3),             # sulfonic / sulfonate
    (Chem.MolFromSmarts("[CX3](=O)[NX3H1,NX2-]S(=O)=O"), 2),      # acylsulfonamide, pKa ~4.5
    # (Chem.MolFromSmarts("S(=O)(=O)[NH]"), 3),                     # sulfonamide
    # (Chem.MolFromSmarts("[NX3H][CX3](=O)[#6][CX3](=O)"), 0),      # imide
]

_ZW_BASIC_PATS = [
    # FIXED 2026-11-24. The three patterns below ended in "!n]", which does not
    # constrain bond order, and NX3 counts CONNECTIONS -- so each matched the
    # corresponding iminium as if it were an amine: [NH2+]=CH- as a primary
    # amine, C[NH+]=C as a secondary, C[N+](C)=C as a tertiary. That matters
    # because the molecule set is classified on Glide's Epik-ionised SMILES
    # (compare_corrected_candidates.py), and Epik protonates a primary aldimine
    # R-CH=NH to R-CH=[NH2+]. A primary aldimine hydrolyses to the aldehyde plus
    # ammonia in water, so it is not a stable species at pH 7.4 and cannot be the
    # cationic end of a zwitterion -- the same objection as the carbamate
    # loophole fixed above on 2026-11-17. Measured on the corrected v3 pools,
    # 5.0% of rep1 and 2.0% of rep2 reached the pool only through this match
    # (sampled 4000 each), rising to 14.7% of a top-50-per-replicate selection,
    # because these molecules dock well. !$([NX3]=*) rejects all three iminiums
    # and keeps amines; amidines and guanidines are unaffected, both because
    # they have their own patterns below and because an amidinium still matches
    # through its neutral NH2. [NX4+] at index 3 already covers genuinely
    # protonated amines, which are NX4 and never matched these three.
    (Chem.MolFromSmarts("[NX3;H2;!$(NC=O);!$(NS=O);!$(N~[a]);!n;!$([NX3]=*)]"), 0),        # primary amine
    (Chem.MolFromSmarts("[NX3;H1;!$(NC=O);!$(NS=O);!$(N~[a]);!n;!$([NX3]=*)]"), 0),        # secondary amine
    (Chem.MolFromSmarts("[NX3;H0;!$(NC=O);!$(NS=O);!$(N~[a]);!n;!$([NX3]=*)]"), 0),        # tertiary amine
    (Chem.MolFromSmarts("[NX4+;!$([N+]C=O);!$([N+]~[a])]"), 0),                # already protonated
    (Chem.MolFromSmarts("[NX3,NX4+;!$(NC=O)][CX3]=[NX2,NX3+]"), 0),            # amidine
    (Chem.MolFromSmarts("[NX3,NX4+;!$(NC=O)][CX3](=[NX2,NX3+])[NX3]"), 0),     # guanidine
    (Chem.MolFromSmarts("[NX3;H1,H2;!$(NC=O)]c1ncc[nH,nX2]1"), 0),             # 2-aminoimidazole
    # (Chem.MolFromSmarts("[nX2;$(n1ccccc1)]"), 0),   # pyridine -- 0.6% protonated at pH 7.4
    # Removed, with the fraction protonated at pH 7.4 in brackets:
    #   piperidine / morpholine / pyrrolidine / piperazine ring SMARTS -- no
    #     exclusions, so they matched N-acyl and N-aryl nitrogen. Redundant:
    #     all four rings are still matched, by the guarded amine patterns above.
    #   [n;!H] -- bare H means EXACTLY one H, so it admitted every
    #     N-substituted aromatic nitrogen, tetrazole's own included.
    #   imidazole (28%) and pyridine (0.6%) -- too weakly basic to be the
    #     cationic centre of a zwitterion at pH 7.4.
]

def _is_endpoint_zwitterion(mol, min_bonds, max_tip_dist, min_frac_reach=None):
    """Return True if mol has an acidic group and a basic group that are:
    - at least min_bonds apart from each other
    - if min_frac_reach is given, separated by at least that fraction of the
      molecule's longest topological path
    - if max_tip_dist is given, each centre within that many bonds of a
      terminal (degree-1) atom

    min_frac_reach is the endpoint criterion proper. The six zwitterionic IL-2
    reference binders have separation EQUAL to their longest path (25/25, 26/26,
    27/27): their charges sit at the two extreme ends. An absolute bond count
    cannot capture that -- it penalises a small molecule for being small, and
    admits a large branched one whose charges span only part of it.

    max_tip_dist now defaults to None (no constraint). It was 2, which turned
    out to be near-vestigial once the fraction is enforced: among molecules that
    passed, the matched acid centre was itself a degree-1 atom in 54/54 cases
    and the basic centre in 49/54, because a carboxylate oxygen and a primary
    amine nitrogen are terminal by construction. What it actually did was reject
    ring-embedded tertiary amines -- a piperidine or pyrrolidine nitrogen of
    degree 3 sitting at the molecular extremity -- which is a topological
    artifact rather than chemistry, and cost ~59% of the yield. It is also how
    cetirizine and ciprofloxacin, genuine zwitterionic drugs, failed the test."""
    # both computed only when the corresponding criterion is active
    reach = int(Chem.GetDistanceMatrix(mol).max()) if min_frac_reach else None
    if max_tip_dist is None:
        def near_tip(idx):
            return True
    else:
        tips = set(a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() == 1)

        def near_tip(idx):
            if idx in tips:
                return True
            return any(len(rdmolops.GetShortestPath(mol, idx, t)) - 1 <= max_tip_dist
                       for t in tips)

    for ap, ar in _ZW_ACIDIC_PATS:
        if ap is None:
            continue
        for am in mol.GetSubstructMatches(ap):
            a_idx = am[ar] if ar < len(am) else am[0]
            if not near_tip(a_idx):
                continue
            for bp, br in _ZW_BASIC_PATS:
                if bp is None:
                    continue
                for bm in mol.GetSubstructMatches(bp):
                    b_idx = bm[br] if br < len(bm) else bm[0]
                    if a_idx == b_idx:
                        continue
                    if not near_tip(b_idx):
                        continue
                    d = len(rdmolops.GetShortestPath(mol, a_idx, b_idx)) - 1
                    if d < min_bonds:
                        continue
                    if reach is not None and d < min_frac_reach * reach:
                        continue
                    return True
    return False

def apply_zwitterion_filter(df, min_bonds=8, max_tip_dist=None, min_frac_reach=None):
    """Keep only molecules that are endpoint zwitterions at pH 7.4:
    an acidic group (COOH/SO3H/PO3H/tetrazole) and an aliphatic amine both
    within max_tip_dist bonds of a terminal atom and min_bonds apart."""
    df['mols'] = df['smiles'].apply(lambda smi: Chem.MolFromSmiles(smi) if pd.notna(smi) else None)
    df.dropna(subset=['mols'], inplace=True)
    df['mols'] = df['mols'].apply(
        lambda mol: mol if _is_endpoint_zwitterion(mol, min_bonds, max_tip_dist,
                                                   min_frac_reach) else None)
    df.dropna(subset=['mols'], inplace=True)
    return df
