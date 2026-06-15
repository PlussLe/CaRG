import csv
import json
import os
import glob
from collections import defaultdict

# ── Path Configuration ────────────────────────────────────────────────────────
DATA_DIR = ''
OUTPUT_DIR = ''

OUT_QUERY_ID_TO_INFO = os.path.join(OUTPUT_DIR, 'query_id_to_info.json')


def load_all_csv(data_dir: str):
    """Traverse all CSVs under data_dir and return a merged list of rows."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
    print(f'[INFO] Found {len(csv_files)} CSV files, starting to read...')
    rows = []
    for i, fpath in enumerate(csv_files):
        with open(fpath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        if (i + 1) % 50 == 0:
            print(f'  Read {i + 1}/{len(csv_files)} files, current total rows: {len(rows)}')
    print(f'[INFO] All files read, total {len(rows)} records')
    return rows


def pick_most_common(counter: dict, first_seen: str) -> str:
    """Return the value with the highest count; on tie, prefer the first-seen value."""
    best_val, best_cnt = None, -1
    for val, cnt in counter.items():
        if cnt > best_cnt:
            best_val, best_cnt = val, cnt
    # If the first-seen value has the same highest count, prefer it
    if first_seen and counter.get(first_seen, 0) == best_cnt:
        best_val = first_seen
    return best_val or ''


def build_query_id_to_info(rows: list) -> dict:
    """
    Build a query_id -> {keyword, first_cate, second_cate, third_cate} mapping.
    For the same query_id, a field may have multiple different values; take the
    most frequent one; on tie, take the first-seen value.
    """
    # { query_id: { field: { value: count } } }
    cnt = defaultdict(lambda: {
        'keyword':  defaultdict(int),
        'first_cate':  defaultdict(int),
        'second_cate': defaultdict(int),
        'third_cate':  defaultdict(int),
    })
    # { query_id: { field: first_seen_value } }
    first_seen = defaultdict(dict)

    fields_map = {
        'keyword':     'keyword',
        'first_cate':  'dp_shop_first_cate_name',
        'second_cate': 'dp_shop_second_cate_name',
        'third_cate':  'dp_shop_third_cate_name',
    }

    for row in rows:
        qid = row.get('query_id', '').strip()
        if not qid:
            continue
        for field, col in fields_map.items():
            val = row.get(col, '').strip()
            if val:
                cnt[qid][field][val] += 1
                if field not in first_seen[qid]:
                    first_seen[qid][field] = val

    print('[INFO] Building query_id_to_info mapping...')
    result = {}
    for qid, field_cnt in cnt.items():
        result[qid] = {
            field: pick_most_common(field_cnt[field], first_seen[qid].get(field, ''))
            for field in ('keyword', 'first_cate', 'second_cate', 'third_cate')
        }
    return result


def print_cate_stats(query_id_to_info: dict):
    """
    Count the number of queries per first / second / third category,
    and print in descending order of count.
    """
    first_cnt   = defaultdict(int)   # first_cate  -> query count
    second_cnt  = defaultdict(int)   # (first, second) -> query count
    third_cnt   = defaultdict(int)   # (first, second, third) -> query count

    for info in query_id_to_info.values():
        f = info.get('first_cate',  '') or '(empty)'
        s = info.get('second_cate', '') or '(empty)'
        t = info.get('third_cate',  '') or '(empty)'
        first_cnt[f] += 1
        second_cnt[(f, s)] += 1
        third_cnt[(f, s, t)] += 1

    # ── First-level categories ──
    print('\n=== First-level category query count (descending) ===')
    for cate, n in sorted(first_cnt.items(), key=lambda x: -x[1]):
        print(f'  {cate:<20s} : {n}')

    # ── Second-level categories ──
    print('\n=== Second-level category query count (descending) ===')
    for (f, s), n in sorted(second_cnt.items(), key=lambda x: -x[1]):
        print(f'  {f:<15s} > {s:<20s} : {n}')

    # ── Third-level categories ──
    print('\n=== Third-level category query count (descending) ===')
    for (f, s, t), n in sorted(third_cnt.items(), key=lambda x: -x[1]):
        print(f'  {f:<15s} > {s:<15s} > {t:<20s} : {n}')


def sample_queries(query_id_to_info: dict, total: int = 5000) -> dict:
    """
    Uniformly sample by second-level category, total not exceeding `total` records.

    Strategy:
    1. Use (first_cate, second_cate) as leaf buckets; count the number of queries per bucket.
    2. Quota allocation iteration: each round gives each non-full bucket 1 slot, until
       total quota is used up or all buckets are full.
       Equivalent to: per-bucket quota = floor(total / num_buckets), remainder goes to
       larger buckets in descending order.
    3. Within each bucket, sort by query_id lexicographically then perform systematic
       (interval) sampling to ensure reproducibility.
    4. If a bucket's actual count < quota, take all.

    Returns: { query_id: info } sampled subset.
    """
    import math

    # 1. Bucket by second-level category
    bucket: dict[tuple, list] = defaultdict(list)
    for qid, info in query_id_to_info.items():
        f = info.get('first_cate',  '') or '(empty)'
        s = info.get('second_cate', '') or '(empty)'
        bucket[(f, s)].append(qid)

    # Sort within each bucket by query_id for reproducibility
    for key in bucket:
        bucket[key].sort()

    n_buckets = len(bucket)
    print(f'[SAMPLE] {n_buckets} second-level category buckets, target sample size: {total}')

    # 2. Compute per-bucket quota (proportional, remainder to larger buckets)
    base_quota = total // n_buckets          # base quota per bucket
    remainder  = total - base_quota * n_buckets

    # Sort keys by bucket size descending; first `remainder` buckets get +1
    sorted_keys = sorted(bucket.keys(), key=lambda k: -len(bucket[k]))
    quota: dict[tuple, int] = {}
    for i, key in enumerate(sorted_keys):
        q = base_quota + (1 if i < remainder else 0)
        quota[key] = min(q, len(bucket[key]))  # do not exceed actual bucket size

    # 3. Systematic interval sampling within each bucket
    sampled_ids = []
    sample_stats = []
    for key in sorted_keys:
        ids   = bucket[key]
        q     = quota[key]
        n     = len(ids)
        if q <= 0:
            continue
        if q >= n:
            chosen = ids
        else:
            # Systematic sampling: step = n/q, starting from 0
            step = n / q
            chosen = [ids[int(i * step)] for i in range(q)]
        sampled_ids.extend(chosen)
        sample_stats.append((key, n, q))

    # 4. Print sampling statistics
    print(f'\n[SAMPLE] Sampling results (by second-level category, descending):')
    print(f'  {"Level1":<15s}  {"Level2":<20s}  {"Original":>8s}  {"Sampled":>8s}')
    print(f'  {"-"*55}')
    for (f, s), orig, sampled in sorted(sample_stats, key=lambda x: -x[2]):
        print(f'  {f:<15s}  {s:<20s}  {orig:>8d}  {sampled:>8d}')
    print(f'\n  Total sampled: {len(sampled_ids)} / {len(query_id_to_info)}')

    return {qid: query_id_to_info[qid] for qid in sampled_ids}


def main():
    rows = load_all_csv(DATA_DIR)
    query_id_to_info = build_query_id_to_info(rows)

    # ── Basic statistics ──
    print(f'\n=== Statistics ===')
    print(f'  Total records       : {len(rows)}')
    print(f'  Deduplicated query_id: {len(query_id_to_info)}')
    print('\n  query_id_to_info sample (first 5):')
    for qid, info in list(query_id_to_info.items())[:5]:
        print(f'    {qid}: {info}')

    # ── Category statistics ──
    print_cate_stats(query_id_to_info)

    # ── Uniform sampling ──
    sampled = sample_queries(query_id_to_info, total=5000)

    # ── Save ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUT_QUERY_ID_TO_INFO, 'w', encoding='utf-8') as f:
        json.dump(query_id_to_info, f, ensure_ascii=False, indent=2)
    print(f'\n[SAVE] {OUT_QUERY_ID_TO_INFO}  ({len(query_id_to_info)} records)')

    out_sampled = os.path.join(OUTPUT_DIR, 'sampled_query_ids.json')
    with open(out_sampled, 'w', encoding='utf-8') as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)
    print(f'[SAVE] {out_sampled}  ({len(sampled)} records)')
    print('[DONE]')


if __name__ == '__main__':
    main()
