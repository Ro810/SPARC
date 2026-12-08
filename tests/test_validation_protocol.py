from types import SimpleNamespace

import torch
from torch.utils.data import Dataset

import data_provider.data_factory as data_factory
import utils.run_experiments as runner


class CountingDataset(Dataset):
    """Ten samples whose value is their index."""

    def __init__(self, **kwargs):
        pass

    def __len__(self):
        return 10

    def __getitem__(self, index):
        return torch.tensor(index)


def loader_indices(monkeypatch, flag, val_fixed):
    monkeypatch.setitem(data_factory.data_dict, 'ETTh1', CountingDataset)
    args = SimpleNamespace(data='ETTh1', embed='timeF', batch_size=4, freq='h',
                           root_path='', data_path='', seq_len=4, label_len=0,
                           pred_len=2, features='M', target='OT', cycle=24,
                           num_workers=0, val_fixed=val_fixed)
    _, loader = data_factory.data_provider(args, flag)
    return [int(x) for batch in loader for x in batch]


def test_fixed_validation_sees_every_sample_in_order(monkeypatch):
    first = loader_indices(monkeypatch, 'val', 1)
    assert first == list(range(10))
    assert loader_indices(monkeypatch, 'val', 1) == first


def test_original_validation_drops_the_last_batch(monkeypatch):
    assert len(loader_indices(monkeypatch, 'val', 0)) == 8


def test_training_loader_is_unchanged_by_the_validation_flag(monkeypatch):
    assert len(loader_indices(monkeypatch, 'train', 1)) == 8


def test_sparc_warm_starts_from_the_gtr_trained_with_the_same_loss():
    assert runner.WARM_BASES['SPARC'] == 'GTR-FDL1'
    assert runner.WARM_BASES['SPARC-MSE'] == 'GTR'
    for variant, base in runner.WARM_BASES.items():
        flags = runner.VARIANTS[variant]
        assert '--init_from auto --freeze_base_epochs 3' in flags
        # Same loss as the GTR checkpoint it starts from.
        assert ('--loss mae' in flags) == ('--loss mae' in runner.VARIANTS[base])
    path = runner.checkpoint_path('ETTh1', 96, 'GTR-FDL1', 2024).replace('\\', '/')
    assert path.split('/')[-2].startswith('SPARC_ETTh1_96_GTR-FDL1_s2024_GTR_ETTh1')
