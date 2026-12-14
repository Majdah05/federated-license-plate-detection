"""Print the headline results table from the saved per-group test CSVs.

Every number in the README's results table comes from this script. Metrics are
plate-weighted (micro) over all 30 test groups at IoU >= 0.5:
recall = TP / ground-truth plates, precision = TP / predicted boxes, F1 = 2PR / (P + R).

Usage:  python scripts/summarize_results.py
"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent / 'results'
FED = RES / '04_fedavg_experiments'
ENC = RES / '06_fedavg_ckks_encrypted'


def micro(paths):
    """Plate-weighted recall, precision and F1; several paths are averaged (e.g. seeds or sites)."""
    rows = []
    for p in paths:
        d = pd.read_csv(p)
        tp, gt, pred = d['tp50'].sum(), d['gt'].sum(), d['pred'].sum()
        r, pr = tp / gt, tp / pred
        rows.append((r, pr, 2 * pr * r / (pr + r)))
    return [sum(x[i] for x in rows) / len(rows) for i in range(3)]


TABLE = [
    ('Pretrained YOLOv11n (no training)', [FED / 'reference/test_pretrained.csv']),
    ('Each site alone (mean of 5)', sorted((FED / 'runs/0_R10xE2').glob('test_local_*.csv'))),
    ('Centralized fine-tuning (all images pooled)', [FED / 'reference/test_central_v3.csv']),
    ('FedAvg, 10 rounds x 2 epochs (mean of 3 seeds)',
     [FED / f'runs/{r}/test_fedavg_noniid.csv' for r in ('0_R10xE2', 'D_R10xE2_seed1', 'D_R10xE2_seed2')]),
    ('FedAvg, IID control split (seed 0)', [FED / 'runs/0_R10xE2/test_fedavg_iid.csv']),
    ('FedAvg 5 x 4, plaintext', [FED / 'runs/A_R5xE4/test_fedavg_noniid.csv']),
    ('FedAvg 5 x 4, CKKS-encrypted', [ENC / 'runs/G_R5xE4_he-minimal/test_fedavg_noniid.csv']),
    ('FedAvg 5 x 4, neck + head only, plaintext', [FED / 'runs/F_R5xE4_freeze-backbone/test_fedavg_noniid.csv']),
    ('FedAvg 5 x 4, neck + head only, CKKS-encrypted',
     [ENC / 'runs/G_R5xE4_freeze-backbone_he-minimal/test_fedavg_noniid.csv']),
]

if __name__ == '__main__':
    print(f"{'Method':50s} {'Recall':>7s} {'Precision':>10s} {'F1':>7s}")
    for name, paths in TABLE:
        r, p, f1 = micro(paths)
        print(f'{name:50s} {100 * r:6.1f}% {100 * p:9.1f}% {100 * f1:6.1f}%')
