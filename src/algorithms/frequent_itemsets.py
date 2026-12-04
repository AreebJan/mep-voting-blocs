"""A-priori and PCY, our own implementations (course topic: frequent itemsets).

Both take a list of baskets (sets of item names) and return
(frequent, stats): frequent = {frozenset(itemset): count} for all frequent itemsets of
size 1..max_size; stats = candidates counted, frequent itemsets and memory per pass.
They are checked against brute_force in tests/test_frequent_items.py:
    python tests/test_frequent_items.py

Implementation notes
- Items are mapped to integer ids (sorted by name, so the ids and the PCY hash are the
  same on every machine).
- Counting a pass = one pass over the baskets. Baskets are processed in chunks as 0/1
  matrices so numpy does the inner loop; the logic is the same as a basket-by-basket loop.
- Building baskets from the votes, lift and the analyses live in
  analysis/itemset_mining.py.
"""
from itertools import combinations
from collections import Counter
import time
import numpy as np


# --- Reference implementation (for TESTS on small data only) ---------------------------
def brute_force(baskets, min_support, max_size=3):
    """Counts every itemset up to max_size in every basket. Only for testing apriori/pcy
    on small data, since it's exponential."""
    threshold = _threshold(min_support, len(baskets))
    counts = Counter()
    for b in baskets:
        b = sorted(b)
        for k in range(1, max_size + 1):
            counts.update(frozenset(c) for c in combinations(b, k))
    return {s: c for s, c in counts.items() if c >= threshold}


def _threshold(min_support, n_baskets):
    return min_support * n_baskets if min_support < 1 else min_support


# --- Shared building blocks ------------------------------------------------------------
def _encode(baskets):
    """Item names -> integer ids 0..n-1 (sorted by name), baskets -> arrays of ids."""
    items = sorted(set().union(*baskets))
    index = {name: i for i, name in enumerate(items)}
    encoded = [np.array(sorted(index[x] for x in b), dtype=np.int64) for b in baskets]
    return items, encoded


def _count_items(encoded, n_items):
    """Pass 1 of both algorithms: one counter per item."""
    if not encoded:
        return np.zeros(n_items, dtype=np.int64)
    return np.bincount(np.concatenate(encoded), minlength=n_items)


def _count_candidates(encoded, candidates, n_items, chunk=256):
    """One pass over the baskets, counting how many baskets contain each candidate.
    Baskets are handled in chunks as a 0/1 matrix M (baskets x items); a basket contains
    a candidate if M is 1 in all of the candidate's columns."""
    counts = np.zeros(len(candidates), dtype=np.int64)
    if len(candidates) == 0:
        return counts
    for start in range(0, len(encoded), chunk):
        part = encoded[start:start + chunk]
        M = np.zeros((len(part), n_items), dtype=bool)
        for r, ids in enumerate(part):
            M[r, ids] = True
        contains = M[:, candidates[:, 0]]
        for col in range(1, candidates.shape[1]):
            contains &= M[:, candidates[:, col]]
        counts += contains.sum(axis=0)
    return counts


def _next_candidates(frequent_prev):
    """Candidates of size k from the frequent itemsets of size k-1.
    Join two (k-1)-sets that share their first k-2 items, e.g. (a,b) + (a,c) -> (a,b,c),
    then keep it only if all its (k-1)-subsets are frequent."""
    prev = sorted(frequent_prev)
    prev_set = set(prev)
    by_prefix = {}
    for t in prev:
        by_prefix.setdefault(t[:-1], []).append(t[-1])
    out = []
    for prefix, lasts in by_prefix.items():
        for a, b in combinations(lasts, 2):          # lasts are sorted, so a < b
            cand = prefix + (a, b)
            if all(sub in prev_set for sub in combinations(cand, len(cand) - 1)):
                out.append(cand)
    return out


def _levels_from(frequent_k, k, encoded, n_items, threshold, max_size, stats, result):
    """A-priori passes k+1, k+2, ... starting from the frequent itemsets of size k."""
    while k < max_size and frequent_k:
        k += 1
        cands = _next_candidates(frequent_k)
        stats["candidates"][k] = len(cands)
        stats["memory_bytes"][k] = 4 * len(cands) * (k + 1)
        if not cands:
            break
        arr = np.array(cands, dtype=np.int64)
        counts = _count_candidates(encoded, arr, n_items)
        frequent_k = []
        for cand, c in zip(cands, counts):
            if c >= threshold:
                frequent_k.append(cand)
                result[cand] = int(c)
        stats["frequent"][k] = len(frequent_k)
        stats["passes"] += 1


def _decode(result, items):
    return {frozenset(items[i] for i in ids): c for ids, c in result.items()}


# --- A-priori ---------------------------------------------------------------------------
def apriori(baskets, min_support, max_size=3):
    """A-priori. min_support is a fraction (0-1) or an absolute count.
    Returns (frequent, stats), where frequent is {frozenset(itemset): count}.

    Pass 1: count single items, keep the frequent ones.
    Pass 2: every pair of frequent items (triangular matrix, 4 bytes per pair).
    Pass k: k-sets whose (k-1)-subsets are all frequent.
    """
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1)

    item_counts = _count_items(encoded, n_items)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items

    if max_size >= 2:
        cands = list(combinations(frequent_items, 2))
        stats["candidates"][2] = len(cands)
        stats["memory_bytes"][2] = 4 * len(cands)
        counts = _count_candidates(encoded, np.array(cands, dtype=np.int64).reshape(-1, 2),
                                   n_items)
        frequent_pairs = [c for c, n in zip(cands, counts) if n >= threshold]
        result.update({c: int(n) for c, n in zip(cands, counts) if n >= threshold})
        stats["frequent"][2] = len(frequent_pairs)
        stats["passes"] += 1
        _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)

    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats


# --- PCY --------------------------------------------------------------------------------
def _hash_pairs(i, j, n_buckets):
    """Hashes item-id pairs to a bucket."""
    return (i * 1_000_003 + j * 999_983) % n_buckets


def pcy(baskets, min_support, n_buckets=100_003, max_size=2):
    """PCY (Park-Chen-Yu). Same return format as apriori.

    Pass 1: count single items and hash every pair of every basket into a bucket,
            using the memory A-priori leaves idle in pass 1.
    Between passes: turn the bucket counts into a bitmap (1 = frequent bucket).
            A pair in a bucket that isn't frequent can't be frequent itself.
    Pass 2: count only pairs where both items are frequent and the bucket is frequent,
            stored as triples (12 bytes per pair) instead of a triangular matrix.
    Pass 3+: same as A-priori.
    """
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1,
                 n_buckets=n_buckets)

    item_counts = _count_items(encoded, n_items)
    buckets = np.zeros(n_buckets, dtype=np.int64)
    for ids in encoded:
        if len(ids) < 2:
            continue
        a, b = np.triu_indices(len(ids), k=1)
        np.add.at(buckets, _hash_pairs(ids[a], ids[b], n_buckets), 1)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items + 4 * n_buckets
    stats["bucket_counts_bytes"] = 4 * n_buckets

    if max_size >= 2:
        bitmap = buckets >= threshold
        stats["frequent_bucket_share"] = float(bitmap.mean())
        stats["bitmap_bytes"] = int(np.ceil(n_buckets / 8))

        all_pairs = np.array(list(combinations(frequent_items, 2)), dtype=np.int64).reshape(-1, 2)
        keep = bitmap[_hash_pairs(all_pairs[:, 0], all_pairs[:, 1], n_buckets)]
        cands = all_pairs[keep]
        stats["pairs_of_frequent_items"] = len(all_pairs)
        stats["candidates"][2] = len(cands)
        stats["memory_bytes"][2] = stats["bitmap_bytes"] + 12 * len(cands)
        counts = _count_candidates(encoded, cands, n_items)
        frequent_pairs = []
        for (i, j), n in zip(cands, counts):
            if n >= threshold:
                frequent_pairs.append((int(i), int(j)))
                result[(int(i), int(j))] = int(n)
        stats["frequent"][2] = len(frequent_pairs)
        stats["passes"] += 1
        _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)

    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats


# --- Multistage PCY (our modification) -----------------------------------------------------
# PCY lets a pair through whenever its bucket is frequent; many rare pairs share a bucket
# with frequent ones and are counted for nothing (false candidates). Multistage PCY adds a
# pass: pairs that survived the first table are rehashed, with an independent hash, into a
# second full-size table, and a pair is counted only if its bucket is frequent in both.
# Same itemsets as A-priori and PCY (tests/test_frequent_items.py); analysis/
# modifications.py measures how many false candidates it removes.
def _hash_pairs_2(i, j, n_buckets):
    """Second, independent hash for multistage PCY."""
    return (i * 2_000_003 + j * 1_999_993 + 11) % n_buckets


def _pcy_pass2(encoded, frequent_items, keep_fn, n_items, threshold, max_size,
               stats, result, extra_bytes):
    all_pairs = np.array(list(combinations(frequent_items, 2)), dtype=np.int64).reshape(-1, 2)
    cands = all_pairs[keep_fn(all_pairs[:, 0], all_pairs[:, 1])]
    stats["pairs_of_frequent_items"] = len(all_pairs)
    stats["candidates"][2] = len(cands)
    stats["memory_bytes"][2] = extra_bytes + 12 * len(cands)
    counts = _count_candidates(encoded, cands, n_items)
    frequent_pairs = []
    for (i, j), n in zip(cands, counts):
        if n >= threshold:
            frequent_pairs.append((int(i), int(j)))
            result[(int(i), int(j))] = int(n)
    stats["frequent"][2] = len(frequent_pairs)
    stats["passes"] += 1
    _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)


def pcy_multistage(baskets, min_support, n_buckets=100_003, max_size=2):
    """PCY plus an extra pass: pairs of frequent items whose first-table bucket is
    frequent are rehashed into a second full-size table with another hash; a candidate
    must be frequent in both bitmaps."""
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1, n_buckets=n_buckets)
    item_counts = _count_items(encoded, n_items)
    b1 = np.zeros(n_buckets, dtype=np.int64)
    for ids in encoded:
        if len(ids) < 2:
            continue
        a, b = np.triu_indices(len(ids), k=1)
        np.add.at(b1, _hash_pairs(ids[a], ids[b], n_buckets), 1)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    is_freq = np.zeros(n_items, bool); is_freq[frequent_items] = True
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items + 4 * n_buckets
    if max_size >= 2:
        m1 = b1 >= threshold
        # extra pass: rehash surviving pairs into a second table
        b2 = np.zeros(n_buckets, dtype=np.int64)
        for ids in encoded:
            ids = ids[is_freq[ids]]
            if len(ids) < 2:
                continue
            a, b = np.triu_indices(len(ids), k=1)
            i, j = ids[a], ids[b]
            ok = m1[_hash_pairs(i, j, n_buckets)]
            np.add.at(b2, _hash_pairs_2(i[ok], j[ok], n_buckets), 1)
        stats["passes"] += 1
        stats["memory_bytes"]["rehash"] = int(np.ceil(n_buckets / 8)) + 4 * n_buckets
        m2 = b2 >= threshold
        stats["frequent_bucket_share"] = float(m1.mean())
        stats["frequent_bucket_share_stage2"] = float(m2.mean())
        keep = lambda i, j: m1[_hash_pairs(i, j, n_buckets)] & m2[_hash_pairs_2(i, j, n_buckets)]
        _pcy_pass2(encoded, frequent_items, keep, n_items, threshold, max_size, stats,
                   result, 2 * int(np.ceil(n_buckets / 8)))
    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats
