"""Figure 1 of the SPARC paper: sensor correlation in two frequency bands.

Run from the repository root (needs only the data, no trained model):

    python utils/make_figures.py --dataset PEMS08

It writes fig_corr_<dataset>.pdf and .png to --out.  The training split is cut
into non-overlapping windows of the look-back length, every window is split
into the SPARC frequency bands, and the Pearson correlation between sensors is
computed in the lowest and in the highest band, on the same sensor order.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_provider.data_factory import data_provider  # noqa: E402
from models.SPARC import band_edges, split_bands  # noqa: E402
from utils.run_experiments import DATA  # noqa: E402


def build_args(dataset, num_bands):
    """run.py arguments for the training split of one dataset."""
    src = open(os.path.join(ROOT, 'run.py'), encoding='utf-8').read()
    scope = {'__name__': 'figures'}
    exec(src[:src.index('if __name__ == "__main__":')], scope)
    cfg = DATA[dataset]
    line = ('--is_training 0 --data_path {path} --model_id fig --model SPARC '
            '--data {data} --features M --seq_len 96 --pred_len 12 --enc_in {enc} '
            '--cycle {cycle} {extra} --sparc_bands {bands} --num_workers 0').format(
        path=cfg['path'], data=cfg['data'], enc=cfg['enc'], cycle=cfg['cycle'],
        extra=cfg['extra'], bands=num_bands)
    # The root path may contain spaces, so it is passed as one argument.
    return scope['parser'].parse_args(line.split() + ['--root_path', os.path.join(ROOT, 'dataset') + os.sep])


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, name + '.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.join(out, name + '.pdf'))


def fig_corr(args, dataset, out, max_sensors):
    train, _ = data_provider(args, 'train')
    data = torch.as_tensor(np.asarray(train.data_x)[:, :max_sensors].T, dtype=torch.float32)
    num = data.shape[1] // args.seq_len
    windows = data[:, :num * args.seq_len].reshape(data.shape[0], num, args.seq_len).transpose(0, 1)
    parts = split_bands(windows, band_edges(args.seq_len, args.sparc_bands))  # (N, C, M, T)
    bands = [(0, 'Lowest frequency band'), (parts.shape[2] - 1, 'Highest frequency band')]
    corrs = [np.corrcoef(parts[:, :, m, :].transpose(0, 1).reshape(parts.shape[1], -1).numpy())
             for m, _ in bands]
    # Order sensors by the leading eigenvectors of the low band.
    _, vecs = np.linalg.eigh(corrs[0])
    order = np.argsort(np.arctan2(vecs[:, -2], vecs[:, -1]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, corr, (_, title) in zip(axes, corrs, bands):
        im = ax.imshow(corr[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(title)
        ax.set_xlabel('Sensor')
    axes[0].set_ylabel('Sensor')
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label='Pearson correlation')
    save(fig, out, 'fig_corr_' + dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='PEMS08')
    parser.add_argument('--bands', type=int, default=4)
    parser.add_argument('--max_sensors', type=int, default=60)
    parser.add_argument('--out', default=os.path.join(ROOT, 'figures'))
    opt = parser.parse_args()
    fig_corr(build_args(opt.dataset, opt.bands), opt.dataset, opt.out, opt.max_sensors)


if __name__ == '__main__':
    main()
