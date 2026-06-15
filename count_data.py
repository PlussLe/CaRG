import json

common = json.load(open('', encoding='utf-8'))
specific = json.load(open('', encoding='utf-8'))

print('=== common_cluster_processed.json ===')
print(f'总条数: {len(common)}')
print()
print('=== specific_cluster_processed.json ===')
total = 0
for cate, items in specific.items():
    print(f'  {cate}: {len(items)} 条')
    total += len(items)
print(f'  --------')
print(f'  类目总数: {len(specific)}，维度总条数: {total}')
