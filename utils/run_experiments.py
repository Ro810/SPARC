"""Run the experiments of the SPARC paper (resumable).

Examples, from the repository root:

    # main results: GTR (Stage 1) and SPARC (Stage 2) trained with FD-L1
    python utils/run_experiments.py --variants GTR-FDL1,SPARC --only ETTh1,PEMS08
    # GTR rerun and GTA, trained with MSE
    python utils/run_experiments.py --variants GTR,GTA
    # SPARC trained with MSE (Table 5)
    python utils/run_experiments.py --variants SPARC-MSE
    # plug-in study (Table 7): GTR and SPARC on other backbones, seed 2024
    python utils/run_experiments.py --variants GTR-DLinear,SPARC-DLinear,GTR-iTransformer,SPARC-iTransformer \
        --only PEMS03,PEMS04 --seeds 2024

A SPARC variant warm-starts from the trained checkpoint of its GTR variant
(same dataset, horizon and seed); a missing GTR checkpoint is trained first.
Results go to results/runs.jsonl (one JSON line per run), logs to
results/logs/.  Set SPARC_OUT to use another output folder.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, os.environ.get('SPARC_OUT', 'results'))
LOG = os.path.join(OUT, 'logs')
PREFIX = 'SPARC'

LONG = [96, 192, 336, 720]
SHORT = [12, 24, 48, 96]
SEEDS = [2024, 2025, 2026]

# GTR hyperparameters of the official GTR code, unchanged for every model.
DATA = {
    'ETTh1': dict(data='ETTh1', path='ETTh1.csv', enc=7, cycle=24, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTh2': dict(data='ETTh2', path='ETTh2.csv', enc=7, cycle=24, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTm1': dict(data='ETTm1', path='ETTm1.csv', enc=7, cycle=96, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTm2': dict(data='ETTm2', path='ETTm2.csv', enc=7, cycle=96, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'Electricity': dict(data='custom', path='electricity.csv', enc=321, cycle=168, horizons=LONG,
                        extra='--batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Traffic': dict(data='custom', path='traffic.csv', enc=862, cycle=168, horizons=LONG,
                    extra='--individual 1 --batch_size 16 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Solar': dict(data='Solar', path='solar_AL.txt', enc=137, cycle=144, horizons=LONG,
                  extra='--use_revin 0 --batch_size 64 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Weather': dict(data='custom', path='weather.csv', enc=21, cycle=144, horizons=LONG,
                    extra='--batch_size 64 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'PEMS03': dict(data='PEMS', path='PEMS03.npz', enc=358, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS04': dict(data='PEMS', path='PEMS04.npz', enc=307, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS07': dict(data='PEMS', path='PEMS07.npz', enc=883, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS08': dict(data='PEMS', path='PEMS08.npz', enc=170, cycle=288, horizons=SHORT,
                   extra='--use_revin 1 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
}

FDL1 = '--loss mae --loss_freq 0.5'
# Stage 2 of SPARC: load the trained GTR, freeze it for 3 epochs, then train
# everything at the same learning rate.  'auto' is replaced by the checkpoint
# of the variant given in WARM_BASES.
STAGE2 = '--init_from auto --freeze_base_epochs 3'
HOST_ARGS = '--e_layers 3 --d_model 512 --d_ff 512'

VARIANTS = {
    'GTR': '--model GTR',
    'GTR-FDL1': '--model GTR ' + FDL1,
    # GTA: the cross-channel variant proposed by the GTR authors.
    'GTA': '--model GTR --gtr_agg 1',
    'SPARC-MSE': '--model SPARC ' + STAGE2,
    'SPARC': '--model SPARC {} {}'.format(FDL1, STAGE2),
    # Plug-in study: other backbones with the GTR module, then with SPARC.
    'GTR-DLinear': '--model GTRDLinear ' + HOST_ARGS,
    'SPARC-DLinear': '--model GTRDLinear {} --host_sparc 1 {}'.format(HOST_ARGS, STAGE2),
    'GTR-iTransformer': '--model GTRiTransformer ' + HOST_ARGS,
    'SPARC-iTransformer': '--model GTRiTransformer {} --host_sparc 1 {}'.format(HOST_ARGS, STAGE2),
}
WARM_BASES = {
    'SPARC-MSE': 'GTR',
    'SPARC': 'GTR-FDL1',
    'SPARC-DLinear': 'GTR-DLinear',
    'SPARC-iTransformer': 'GTR-iTransformer',
}
# Learning rates of the GTR code for the other backbones (scripts of the GTR
# repository), appended last so they override the dataset default.
HOST_LR = {
    ('GTRDLinear', 'PEMS03'): '0.005', ('GTRDLinear', 'PEMS04'): '0.001',
    ('GTRiTransformer', 'PEMS03'): '0.001', ('GTRiTransformer', 'PEMS04'): '0.001',
}


def model_name(variant):
    return re.search(r'--model (\S+)', VARIANTS[variant]).group(1)


def host_flags(dataset, variant):
    rate = HOST_LR.get((model_name(variant), dataset))
    return ' --learning_rate ' + rate if rate else ''


def job_key(dataset, horizon, variant, seed):
    return '{}_{}_{}_s{}'.format(dataset, horizon, variant, seed)


def checkpoint_path(dataset, horizon, variant, seed):
    """Checkpoint written by run.py for one job, relative to ROOT."""
    cfg = DATA[dataset]
    setting = '{}_{}_{}_{}_ftM_sl96_pl{}_cycle{}_seed{}'.format(
        PREFIX, job_key(dataset, horizon, variant, seed), model_name(variant), cfg['data'],
        horizon, cfg['cycle'], seed)
    return os.path.join('checkpoints', setting, 'checkpoint.pth')


def parse_run_output(output):
    """Test metrics and validation metrics of the selected checkpoint."""
    test_metrics = re.findall(r'mse:([\d.eE+-]+), mae:([\d.eE+-]+)', output)
    selected = re.findall(
        r'Best checkpoint \| Vali Loss: ([\d.eE+-]+) '
        r'Vali MSE: ([\d.eE+-]+) Vali MAE: ([\d.eE+-]+)', output)
    if not test_metrics or not selected:
        return None
    vali_loss, vali_mse, vali_mae = map(float, selected[-1])
    parsed = {
        'mse': float(test_metrics[-1][0]),
        'mae': float(test_metrics[-1][1]),
        'best_vali_loss': vali_loss,
        'best_vali_mse': vali_mse,
        'best_vali_mae': vali_mae,
    }
    # Validation MSE of the warm-started model before any update (= GTR).
    warm = re.findall(r'Warm start \| Vali Loss: [\d.eE+-]+ Vali MSE: ([\d.eE+-]+)', output)
    if warm:
        parsed['init_vali_mse'] = float(warm[-1])
    return parsed


def completed_keys():
    path = os.path.join(OUT, 'runs.jsonl')
    if not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as handle:
        return {json.loads(line)['key'] for line in handle if line.strip()}


def build_jobs(only, variants, seeds, pred_lens):
    selected = list(DATA) if not only else [x for x in only.split(',') if x]
    unknown = sorted(set(selected) - set(DATA))
    if unknown:
        raise ValueError('Unknown datasets: {}'.format(', '.join(unknown)))
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise ValueError('Unknown variants: {}'.format(', '.join(unknown)))
    return [(ds, horizon, variant, seed)
            for ds in selected
            for horizon in DATA[ds]['horizons'] if not pred_lens or horizon in pred_lens
            for variant in variants
            for seed in seeds]


def run_one(dataset, horizon, variant, seed, threads):
    cfg = DATA[dataset]
    key = job_key(dataset, horizon, variant, seed)
    model_args = VARIANTS[variant] + host_flags(dataset, variant)
    if variant in WARM_BASES:
        base = checkpoint_path(dataset, horizon, WARM_BASES[variant], seed)
        if not os.path.exists(os.path.join(ROOT, base)):
            raise FileNotFoundError(base)
        model_args = model_args.replace('--init_from auto', '--init_from ' + base.replace(os.sep, '/'))
    args = (
        '-u run.py --is_training 1 --root_path ./dataset/ --data_path {path} '
        '--model_id {prefix}_{key} --data {data} --features M --seq_len 96 '
        '--pred_len {horizon} --enc_in {enc} --cycle {cycle} {extra} {model_args} '
        '--val_fixed 1 --itr 1 --random_seed {seed} --num_workers 0'
    ).format(path=cfg['path'], prefix=PREFIX, key=key, data=cfg['data'],
             horizon=horizon, enc=cfg['enc'], cycle=cfg['cycle'], extra=cfg['extra'],
             model_args=model_args, seed=seed)

    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PYTHONIOENCODING='utf-8')
    started = time.time()
    # Stream the run into its log and echo epoch lines as progress.
    lines = []
    with open(os.path.join(LOG, key + '.log'), 'w', encoding='utf-8') as handle:
        handle.write(args + '\n')
        process = subprocess.Popen([sys.executable] + args.split(), cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8')
        for line in process.stdout:
            lines.append(line)
            handle.write(line)
            handle.flush()
            if line.startswith(('Epoch:', 'Warm start', 'Use GPU', 'Use CPU')):
                print('  {} | {}'.format(key, line.rstrip()), flush=True)
        process.wait()
    output = ''.join(lines)

    parsed = parse_run_output(output)
    if process.returncode != 0 or parsed is None:
        return key, None
    return key, {
        'key': key,
        'dataset': dataset,
        'pred_len': horizon,
        'variant': variant,
        'seed': seed,
        **parsed,
        'epochs': len(re.findall(r'Epoch: \d+ cost time', output)),
        'seconds': round(time.time() - started, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='comma-separated datasets; default: all')
    parser.add_argument('--variants', default='GTR-FDL1,SPARC',
                        help='comma-separated variants: ' + ', '.join(VARIANTS))
    parser.add_argument('--seeds', default='2024,2025,2026')
    parser.add_argument('--pred_lens', default='', help='optional comma-separated horizons')
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()

    variants = [x for x in args.variants.split(',') if x]
    seeds = [int(x) for x in args.seeds.split(',') if x]
    pred_lens = [int(x) for x in args.pred_lens.split(',') if x]
    jobs = build_jobs(args.only, variants, seeds, pred_lens)
    os.makedirs(LOG, exist_ok=True)
    done = completed_keys()
    jobs = [job for job in jobs if job_key(*job) not in done]
    print('{} jobs to run (results are resumable)'.format(len(jobs)), flush=True)

    def record(result):
        with open(os.path.join(OUT, 'runs.jsonl'), 'a', encoding='utf-8', newline='') as handle:
            handle.write(json.dumps(result) + '\n')
        done.add(result['key'])

    for index, job in enumerate(jobs, 1):
        dataset, horizon, variant, seed = job
        base_variant = WARM_BASES.get(variant)
        if base_variant and not os.path.exists(
                os.path.join(ROOT, checkpoint_path(dataset, horizon, base_variant, seed))):
            # Stage 1 first: SPARC needs the trained GTR checkpoint.
            print('[{}/{}] training the missing {} checkpoint first'.format(
                index, len(jobs), base_variant), flush=True)
            base_key, base_result = run_one(dataset, horizon, base_variant, seed, args.threads)
            if base_result is None:
                print('[{}/{}] FAILED {} (see log)'.format(index, len(jobs), base_key), flush=True)
                continue
            if base_key in done:
                # A retrained baseline may differ slightly from the recorded
                # one; keep both, the pair must use the loaded checkpoint.
                base_result['key'] = base_key + '_ckpt'
                base_result['variant'] = base_variant + '-ckpt'
            record(base_result)
        key, result = run_one(*job, args.threads)
        if result is None:
            print('[{}/{}] FAILED {} (see log)'.format(index, len(jobs), key), flush=True)
            continue
        record(result)
        print('[{}/{}] {} mse={:.4f} mae={:.4f}'.format(
            index, len(jobs), key, result['mse'], result['mae']), flush=True)


if __name__ == '__main__':
    main()
