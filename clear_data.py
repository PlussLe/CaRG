import csv
import json
import os
import glob
from collections import defaultdict

# ── 路径配置 ──────────────────────────────────────────────────────────────────
DATA_DIR = ''
OUTPUT_DIR = ''

OUT_QUERY_ID_TO_INFO = os.path.join(OUTPUT_DIR, 'query_id_to_info.json')


def load_all_csv(data_dir: str):
    """遍历 data_dir 下所有 CSV，返回合并后的行列表。"""
    csv_files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
    print(f'[INFO] 找到 {len(csv_files)} 个 CSV 文件，开始读取...')
    rows = []
    for i, fpath in enumerate(csv_files):
        with open(fpath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        if (i + 1) % 50 == 0:
            print(f'  已读取 {i + 1}/{len(csv_files)} 个文件，当前总行数: {len(rows)}')
    print(f'[INFO] 全部读取完毕，共 {len(rows)} 条记录')
    return rows


def pick_most_common(counter: dict, first_seen: str) -> str:
    """取出现次数最多的值；次数相同时取首次出现的。"""
    best_val, best_cnt = None, -1
    for val, cnt in counter.items():
        if cnt > best_cnt:
            best_val, best_cnt = val, cnt
    # 若首次出现的值与最高次数相同，优先取首次出现
    if first_seen and counter.get(first_seen, 0) == best_cnt:
        best_val = first_seen
    return best_val or ''


def build_query_id_to_info(rows: list) -> dict:
    """
    构建 query_id → {keyword, first_cate, second_cate, third_cate} 映射。
    同一 query_id 下同字段可能出现多个不同值，取出现次数最多的；次数相同取首次出现的。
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

    print('[INFO] 构建 query_id_to_info 映射中...')
    result = {}
    for qid, field_cnt in cnt.items():
        result[qid] = {
            field: pick_most_common(field_cnt[field], first_seen[qid].get(field, ''))
            for field in ('keyword', 'first_cate', 'second_cate', 'third_cate')
        }
    return result


def print_cate_stats(query_id_to_info: dict):
    """
    统计每个一级 / 二级 / 三级分类下的 query 个数，并按数量降序打印。
    """
    first_cnt   = defaultdict(int)   # first_cate  → query 数
    second_cnt  = defaultdict(int)   # (first, second) → query 数
    third_cnt   = defaultdict(int)   # (first, second, third) → query 数

    for info in query_id_to_info.values():
        f = info.get('first_cate',  '') or '(空)'
        s = info.get('second_cate', '') or '(空)'
        t = info.get('third_cate',  '') or '(空)'
        first_cnt[f] += 1
        second_cnt[(f, s)] += 1
        third_cnt[(f, s, t)] += 1

    # ── 一级分类 ──
    print('\n=== 一级分类 query 数（降序）===')
    for cate, n in sorted(first_cnt.items(), key=lambda x: -x[1]):
        print(f'  {cate:<20s} : {n}')

    # ── 二级分类 ──
    print('\n=== 二级分类 query 数（降序）===')
    for (f, s), n in sorted(second_cnt.items(), key=lambda x: -x[1]):
        print(f'  {f:<15s} > {s:<20s} : {n}')

    # ── 三级分类 ──
    print('\n=== 三级分类 query 数（降序）===')
    for (f, s, t), n in sorted(third_cnt.items(), key=lambda x: -x[1]):
        print(f'  {f:<15s} > {s:<15s} > {t:<20s} : {n}')


def sample_queries(query_id_to_info: dict, total: int = 5000) -> dict:
    """
    按二级分类均匀采样，总量不超过 total 条。

    策略：
    1. 以 (first_cate, second_cate) 为叶子桶，统计每桶 query 数。
    2. 按"配额分配"迭代：每轮给每个未满桶分配 1 个名额，直到总配额用完或所有桶都满。
       等效于：每桶配额 = floor(total / 桶数)，余量按桶大小降序补充。
    3. 每桶内部按 query_id 字典序排列后等间隔抽取（系统抽样），保证可复现。
    4. 若某桶实际数量 < 配额，则全取。

    返回：{ query_id: info } 的采样子集。
    """
    import math

    # 1. 按二级分类分桶
    bucket: dict[tuple, list] = defaultdict(list)
    for qid, info in query_id_to_info.items():
        f = info.get('first_cate',  '') or '(空)'
        s = info.get('second_cate', '') or '(空)'
        bucket[(f, s)].append(qid)

    # 桶内按 query_id 排序，保证可复现
    for key in bucket:
        bucket[key].sort()

    n_buckets = len(bucket)
    print(f'[SAMPLE] 共 {n_buckets} 个二级分类桶，目标采样 {total} 条')

    # 2. 计算每桶配额（按比例均分，余量补给较大的桶）
    base_quota = total // n_buckets          # 每桶基础配额
    remainder  = total - base_quota * n_buckets

    # 按桶大小降序排列，前 remainder 个桶多分 1 个名额
    sorted_keys = sorted(bucket.keys(), key=lambda k: -len(bucket[k]))
    quota: dict[tuple, int] = {}
    for i, key in enumerate(sorted_keys):
        q = base_quota + (1 if i < remainder else 0)
        quota[key] = min(q, len(bucket[key]))  # 不超过桶的实际大小

    # 3. 每桶等间隔系统抽样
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
            # 系统抽样：步长 = n/q，从 0 开始取
            step = n / q
            chosen = [ids[int(i * step)] for i in range(q)]
        sampled_ids.extend(chosen)
        sample_stats.append((key, n, q))

    # 4. 打印采样统计
    print(f'\n[SAMPLE] 采样结果（按二级分类，降序）:')
    print(f'  {"一级":<15s}  {"二级":<20s}  {"原始":>6s}  {"采样":>6s}')
    print(f'  {"-"*55}')
    for (f, s), orig, sampled in sorted(sample_stats, key=lambda x: -x[2]):
        print(f'  {f:<15s}  {s:<20s}  {orig:>6d}  {sampled:>6d}')
    print(f'\n  总采样量: {len(sampled_ids)} / {len(query_id_to_info)}')

    return {qid: query_id_to_info[qid] for qid in sampled_ids}


def main():
    rows = load_all_csv(DATA_DIR)
    query_id_to_info = build_query_id_to_info(rows)

    # ── 基本统计 ──
    print(f'\n=== 统计信息 ===')
    print(f'  总记录数      : {len(rows)}')
    print(f'  去重 query_id : {len(query_id_to_info)}')
    print('\n  query_id_to_info 示例（前5条）:')
    for qid, info in list(query_id_to_info.items())[:5]:
        print(f'    {qid}: {info}')

    # ── 分类统计 ──
    print_cate_stats(query_id_to_info)

    # ── 均匀采样 ──
    sampled = sample_queries(query_id_to_info, total=5000)

    # ── 保存 ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUT_QUERY_ID_TO_INFO, 'w', encoding='utf-8') as f:
        json.dump(query_id_to_info, f, ensure_ascii=False, indent=2)
    print(f'\n[SAVE] {OUT_QUERY_ID_TO_INFO}  ({len(query_id_to_info)} 条)')

    out_sampled = os.path.join(OUTPUT_DIR, 'sampled_query_ids.json')
    with open(out_sampled, 'w', encoding='utf-8') as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)
    print(f'[SAVE] {out_sampled}  ({len(sampled)} 条)')
    print('[DONE]')


if __name__ == '__main__':
    main()
