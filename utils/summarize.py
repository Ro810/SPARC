"""Average test MSE/MAE per dataset and variant (over horizons and seeds).

    python utils/summarize.py                       # results of the paper
    python utils/summarize.py results/runs.jsonl    # your own runs
"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Solar', 'Electricity', 'Traffic',
         'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'paper_results', 'runs.jsonl')
    groups = collections.defaultdict(list)
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                run = json.loads(line)
                groups[(run['dataset'], run['variant'])].append((run['mse'], run['mae']))
    print('{:<12} {:<20} {:>4} {:>8} {:>8}'.format('dataset', 'variant', 'runs', 'MSE', 'MAE'))
    for dataset, variant in sorted(groups, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, k[1])):
        runs = groups[(dataset, variant)]
        mse = sum(r[0] for r in runs) / len(runs)
        mae = sum(r[1] for r in runs) / len(runs)
        print('{:<12} {:<20} {:>4} {:>8.4f} {:>8.4f}'.format(dataset, variant, len(runs), mse, mae))


if __name__ == '__main__':
    main()
