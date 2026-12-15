# evaluation script — kaggle test set + figshare sensitivity check
# computes: accuracy, macro f1, precision, recall, auroc, ece, confusion matrix, per-class f1
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, confusion_matrix
)

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from src.data import (
    CLASS_NAMES as KAGGLE_CLASSES,
    KaggleTestDataset,
    FigshareDataset,
    get_val_test_transforms,
)
from src.models import build_model

MODELS_LIST = ['resnet50', 'efficientnet_b0', 'vit_b16', 'hybrid']
SEEDS       = [42, 1337, 2026]
METRIC_KEYS = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'auroc', 'ece']


class FigshareWrapper(nn.Module):
    """slice 4-class kaggle logits to 3 figshare classes [glioma, meningioma, pituitary]."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        # kaggle indices: glioma=0, meningioma=1, notumor=2, pituitary=3
        self.keep = [0, 1, 3]

    def forward(self, x):
        return self.base(x)[:, self.keep]


def expected_calibration_error(probs, labels, n_bins=15):
    """computes ece: weighted average gap between confidence and accuracy per bin."""
    confs   = probs.max(axis=1)
    preds   = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)
    bins    = np.linspace(0, 1, n_bins + 1)
    ece     = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() * abs(correct[mask].mean() - confs[mask].mean())
    return float(ece / len(labels))


def evaluate_model(model, loader, class_names, device, n_bins=15):
    """run inference and return discrimination, calibration, and confusion metrics."""
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            logits = model(imgs)
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())

    all_probs   = np.array(all_probs)
    all_preds   = np.array(all_preds)
    all_targets = np.array(all_targets)

    n_classes = len(class_names)

    try:
        auroc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='macro')
    except Exception:
        auroc = None

    ece = expected_calibration_error(all_probs, all_targets, n_bins=n_bins)
    per_class_f1 = f1_score(all_targets, all_preds, average=None, zero_division=0).tolist()

    return {
        'accuracy':         float(accuracy_score(all_targets, all_preds)),
        'macro_f1':         float(f1_score(all_targets, all_preds, average='macro', zero_division=0)),
        'macro_precision':  float(precision_score(all_targets, all_preds, average='macro', zero_division=0)),
        'macro_recall':     float(recall_score(all_targets, all_preds, average='macro', zero_division=0)),
        'auroc':            float(auroc) if auroc is not None else None,
        'ece':              float(ece),
        'per_class_f1':     {class_names[i]: round(per_class_f1[i], 4) for i in range(n_classes)},
        'confusion_matrix': confusion_matrix(all_targets, all_preds).tolist(),
        'n_samples':        int(len(all_targets)),
    }


def aggregate_split(all_results, split_key, class_names):
    """aggregate scalar and per-class metrics (mean, std) across seeds."""
    summary = {}
    for model_name in MODELS_LIST:
        metrics_list = {k: [] for k in METRIC_KEYS}
        per_class_list = {c: [] for c in class_names}

        for seed in SEEDS:
            run_data = all_results[model_name].get(f'seed_{seed}', {})
            m = run_data.get(split_key)
            if not m:
                continue
            for k in METRIC_KEYS:
                if m.get(k) is not None:
                    metrics_list[k].append(m[k])
            for c in class_names:
                if c in m.get('per_class_f1', {}):
                    per_class_list[c].append(m['per_class_f1'][c])

        agg = {}
        for k, vals in metrics_list.items():
            if vals:
                agg[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
        if any(per_class_list.values()):
            agg['per_class_f1'] = {
                c: {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
                for c, vals in per_class_list.items() if vals
            }
        summary[model_name] = agg
    return summary


def load_checkpoint_weights(ckpt_path, model_name, device):
    """load model weights safely from checkpoint."""
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    model = build_model(model_name, num_classes=len(KAGGLE_CLASSES), pretrained=False)
    model.load_state_dict(ckpt['model_state'])
    return model.to(device), ckpt


def main():
    parser = argparse.ArgumentParser(description='evaluate trained checkpoints on kaggle test and figshare')
    parser.add_argument('--kaggle-test', default=os.path.join(PROJECT, 'data', 'kaggle', 'Testing'))
    parser.add_argument('--figshare', default=os.path.join(PROJECT, 'data', 'figshare', 'processed'))
    parser.add_argument('--runs-dir', default=os.path.join(PROJECT, 'results', 'kaggle_runs'))
    parser.add_argument('--out-dir', default=os.path.join(PROJECT, 'results', 'test_eval'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--n-bins', type=int, default=15)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pin = torch.cuda.is_available()
    val_tf = get_val_test_transforms()
    os.makedirs(args.out_dir, exist_ok=True)

    test_loader = None
    if args.kaggle_test and os.path.isdir(args.kaggle_test):
        test_ds = KaggleTestDataset(args.kaggle_test, transform=val_tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=pin)

    fig_loader = None
    if args.figshare and os.path.isdir(args.figshare):
        fig_ds = FigshareDataset(args.figshare, transform=val_tf)
        fig_loader = DataLoader(fig_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=pin)

    if test_loader is None and fig_loader is None:
        raise RuntimeError('no valid kaggle test or figshare directory found')

    all_results = {}
    for model_name in MODELS_LIST:
        print(f'\n{"="*60}')
        print(f'model: {model_name}   device: {device}')
        print(f'{"="*60}')
        all_results[model_name] = {}

        for seed in SEEDS:
            ckpt_path = os.path.join(args.runs_dir, model_name, f'seed_{seed}', 'best.pt')
            print(f'\n  seed={seed}  loading checkpoint...')
            model, ckpt = load_checkpoint_weights(ckpt_path, model_name, device)
            print(f'  checkpoint loaded (trained epoch {ckpt["epoch"]}, val_f1={ckpt["best_f1"]:.4f})')

            seed_results = {}

            if test_loader is not None:
                print('  evaluating on kaggle test set...')
                kaggle_m = evaluate_model(model, test_loader, KAGGLE_CLASSES, device, n_bins=args.n_bins)
                seed_results['kaggle_test'] = kaggle_m
                print(f'    acc={kaggle_m["accuracy"]:.4f}  f1={kaggle_m["macro_f1"]:.4f}  '
                      f'auroc={kaggle_m["auroc"]:.4f}  ece={kaggle_m["ece"]:.4f}')

            if fig_loader is not None:
                print('  evaluating on figshare (sensitivity check)...')
                fig_model = FigshareWrapper(model).to(device)
                fig_m = evaluate_model(fig_model, fig_loader, FigshareDataset.FIGSHARE_CLASSES,
                                       device, n_bins=args.n_bins)
                seed_results['figshare_sensitivity'] = fig_m
                print(f'    acc={fig_m["accuracy"]:.4f}  f1={fig_m["macro_f1"]:.4f}  '
                      f'auroc={fig_m["auroc"]:.4f}  ece={fig_m["ece"]:.4f}')

            all_results[model_name][f'seed_{seed}'] = seed_results

            run_out = os.path.join(args.out_dir, model_name, f'seed_{seed}')
            os.makedirs(run_out, exist_ok=True)
            with open(os.path.join(run_out, 'eval.json'), 'w') as f:
                json.dump(seed_results, f, indent=2)

    summary_kaggle = aggregate_split(all_results, 'kaggle_test', KAGGLE_CLASSES) if test_loader else {}
    summary_figshare = aggregate_split(all_results, 'figshare_sensitivity', FigshareDataset.FIGSHARE_CLASSES) if fig_loader else {}

    for title, summary in [('KAGGLE TEST SET', summary_kaggle), ('FIGSHARE SENSITIVITY', summary_figshare)]:
        if not summary:
            continue
        print(f'\n\n{"="*60}')
        print(f'FINAL RESULTS — {title} (mean ± std across {len(SEEDS)} seeds)')
        print(f'{"="*60}')
        for model_name in MODELS_LIST:
            agg = summary[model_name]
            print(f'\n  {model_name}:')
            for k in METRIC_KEYS:
                if k in agg:
                    print(f'    {k:20s}: {agg[k]["mean"]:.4f} ± {agg[k]["std"]:.4f}')

    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump({
            'n_bins': args.n_bins,
            'per_run': all_results,
            'aggregated': summary_kaggle,
            'aggregated_figshare': summary_figshare,
        }, f, indent=2)

    print(f'\n\nresults saved to {args.out_dir}')


if __name__ == '__main__':
    main()