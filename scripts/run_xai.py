# chunk 19 — run full xai analysis
# for each model's best seed: 10 images/class (40 total)
# generates overlays, del-auc, stab — saves to results/xai/
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from PIL import Image

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from src.data import CLASS_NAMES, get_val_test_transforms
from src.models import build_model
from src.utils import set_seed
from src.explainability import (
    get_saliency_map, overlay_heatmap, deletion_auc, perturbation_stability
)

# best checkpoint per model (by test macro f1)
BEST_SEEDS = {
    'resnet50':        1337,
    'efficientnet_b0': 2026,
    'vit_b16':         1337,
    'hybrid':          42,
}


def load_model(model_name, seed, runs_dir, device):
    """instantiate architecture and load checkpoint weights."""
    ckpt_path = os.path.join(runs_dir, model_name, f'seed_{seed}', 'best.pt')
    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model


def sample_test_images(test_dir, n_per_class=10):
    """return deterministic list of (img_path, class_name, class_idx) from test set."""
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    samples = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(test_dir, cls)
        files = sorted(
            f for f in os.listdir(cls_dir)
            if os.path.isfile(os.path.join(cls_dir, f))
        )
        for fname in files[:n_per_class]:
            samples.append((os.path.join(cls_dir, fname), cls, cls_to_idx[cls]))
    return samples


def main():
    parser = argparse.ArgumentParser(description='run xai faithfulness and stability analysis')
    parser.add_argument('--test-dir', default=os.path.join(PROJECT, 'data', 'kaggle', 'Testing'))
    parser.add_argument('--runs-dir', default=os.path.join(PROJECT, 'results', 'kaggle_runs'))
    parser.add_argument('--out-dir', default=os.path.join(PROJECT, 'results', 'xai'))
    parser.add_argument('--n-per-class', type=int, default=10)
    parser.add_argument('--del-steps', type=int, default=10)
    parser.add_argument('--stab-trials', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_tf = get_val_test_transforms()

    os.makedirs(args.out_dir, exist_ok=True)
    all_model_metrics = {}
    samples = sample_test_images(args.test_dir, args.n_per_class)
    print(f'device: {device}   images per model: {len(samples)} ({args.n_per_class}/class)')
    print(f'del-auc steps: {args.del_steps}   stab trials: {args.stab_trials}')

    for model_name, seed in BEST_SEEDS.items():
        t_start = time.time()
        print(f'\n{"="*60}')
        print(f'model: {model_name}  seed={seed}')
        print(f'{"="*60}')

        overlay_base = os.path.join(args.out_dir, model_name, 'overlays')
        for cls in CLASS_NAMES:
            os.makedirs(os.path.join(overlay_base, cls), exist_ok=True)
        metrics_path = os.path.join(args.out_dir, model_name, 'per_image_metrics.json')

        model = load_model(model_name, seed, args.runs_dir, device)
        per_image = []

        for i, (img_path, cls_name, cls_idx) in enumerate(samples):
            t0 = time.time()

            img_pil = Image.open(img_path).convert('RGB')
            img_tensor = val_tf(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(img_tensor)
                pred_class = logits.argmax(1).item()

            hmap = get_saliency_map(model, model_name, img_tensor, class_idx=pred_class)

            overlay = overlay_heatmap(img_tensor, hmap)
            fname = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(overlay_base, cls_name, f'{fname}_overlay.png')
            Image.fromarray(overlay).save(out_path)

            dauc = deletion_auc(
                model, img_tensor, hmap, pred_class,
                steps=args.del_steps, device=device,
            )
            stab = perturbation_stability(
                model, model_name, img_tensor,
                n_trials=args.stab_trials, sigma=0.02,
                device=device, class_idx=pred_class,
            )

            elapsed = time.time() - t0
            per_image.append({
                'image':     os.path.basename(img_path),
                'class':     cls_name,
                'class_idx': cls_idx,
                'pred':      pred_class,
                'correct':   int(pred_class == cls_idx),
                'del_auc':   round(dauc, 4),
                'stab':      round(stab, 4) if not (stab != stab) else None,
                'elapsed_s': round(elapsed, 1),
            })
            print(f'  [{i+1:02d}/{len(samples)}] {cls_name}/{fname}  '
                  f'del_auc={dauc:.4f}  stab={stab:.4f}  ({elapsed:.1f}s)')

        with open(metrics_path, 'w') as f:
            json.dump(per_image, f, indent=2)

        dauc_vals = [r['del_auc'] for r in per_image]
        stab_vals = [r['stab'] for r in per_image if r['stab'] is not None]

        agg = {
            'model':      model_name,
            'seed':       seed,
            'n_images':   len(per_image),
            'del_auc': {
                'mean': round(float(np.mean(dauc_vals)), 4),
                'std':  round(float(np.std(dauc_vals)),  4),
            },
            'stab': {
                'mean':    round(float(np.mean(stab_vals)), 4) if stab_vals else None,
                'std':     round(float(np.std(stab_vals)),  4) if stab_vals else None,
                'n_valid': len(stab_vals),
            },
            'total_time_min': round((time.time() - t_start) / 60, 1),
        }
        all_model_metrics[model_name] = agg

        print(f'\n  del_auc: {agg["del_auc"]["mean"]:.4f} +/- {agg["del_auc"]["std"]:.4f}')
        if stab_vals:
            print(f'  stab:    {agg["stab"]["mean"]:.4f} +/- {agg["stab"]["std"]:.4f} (n={len(stab_vals)})')
        print(f'  time:    {agg["total_time_min"]:.1f} min')

    summary_path = os.path.join(args.out_dir, 'xai_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_model_metrics, f, indent=2)

    print(f'\n\n{"="*60}')
    print('XAI ANALYSIS COMPLETE')
    print(f'{"="*60}')
    for name, m in all_model_metrics.items():
        da = m['del_auc']
        st = m['stab']
        if st['mean'] is not None:
            print(f'  {name:20s}  del_auc={da["mean"]:.4f}+/-{da["std"]:.4f}  '
                  f'stab={st["mean"]:.4f}+/-{st["std"]:.4f} (n={st["n_valid"]})')
        else:
            print(f'  {name:20s}  del_auc={da["mean"]:.4f}+/-{da["std"]:.4f}  stab=N/A')

    print(f'\nresults saved to {args.out_dir}')


if __name__ == '__main__':
    main()