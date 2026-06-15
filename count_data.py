import json

common = json.load(open('', encoding='utf-8'))
specific = json.load(open('', encoding='utf-8'))

print('=== common_cluster_processed.json ===')
print(f'Total records: {len(common)}')
print()
print('=== specific_cluster_processed.json ===')
total = 0
for cate, items in specific.items():
    print(f'  {cate}: {len(items)} records')
    total += len(items)
print(f'  --------')
print(f'  Total categories: {len(specific)}, Total dimensions: {total}')
