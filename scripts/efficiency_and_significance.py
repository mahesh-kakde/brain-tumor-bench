# efficiency metrics and statistical significance
# computes: params, flops (fvcore), inference time, paired t-tests
import os
import sys
import json
import time
import platform
import warnings
import argparse
import numpy as np
import torch
from PIL import Image
from scipy.stats import ttest_rel

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from src.data import CLASS_NAMES, get_val_test_transforms
from src.models import build_model

MODELS_LIST = ['resnet50', 'efficientnet_b0', 'vit_b16', 'hybrid']
SEEDS = [42, 1337, 2026]
BEST_SEEDS = {'resnet50': 1337, 'efficientnet_b0': 2026, 'vit_b16': 1337, 'hybrid': 42}


def load_checkpoint_weights(ckpt_path, model_name, device):
    """load model weights safely from checkpoint."""
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt['model_state'])
    return model.to(device).eval()


def compute_params(model_names):
    """count total and trainable parameters for each architecture."""
    param_results = {}
    for name in model_names:
        model = build_model(name, num_classes=len(CLASS_NAMES), pretrained=False)
        n_params = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_results[name] = {
            'total_params': n_params,
            'trainable_params': n_train,
            'total_M': round(n_params / 1e6, 2),
            'trainable_M': round(n_train / 1e6, 2),
        }
        print(f'  {name:20s}: {n_params/1e6:.2f}M total  {n_train/1e6:.2f}M trainable')
    return param_results


def compute_flops(model_names):
    """estimate gflops for a single 1x3x224x224 forward pass using fvcore."""
    flop_results = {}
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        print('  fvcore not available — skipping flops')
        return {name: {'gflops': None} for name in model_names}

    dummy = torch.zeros(1, 3, 224, 224)
    for name in model_names:
        model = build_model(name, num_classes=len(CLASS_NAMES), pretrained=False).eval()
        try:
            flops = FlopCountAnalysis(model, dummy)
            flops.unsupported_ops_warnings(False)
            flops.uncalled_modules_warnings(False)
            gflops = flops.total() / 1e9
            flop_results[name] = {'gflops': round(gflops, 3)}
            print(f'  {name:20s}: {gflops:.3f} GFLOPs')
        except Exception as e:
            flop_results[name] = {'gflops': None, 'error': str(e)}
            print(f'  {name:20s}: error — {e}')
    return flop_results


def collect_sample_tensors(test_dir, n_per_class):
    """preload n_per_class preprocessed images per class to exclude disk i/o."""
    val_tf = get_val_test_transforms()
    test_imgs = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f'missing class directory: {cls_dir}')
        files = sorted(f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f)))
        test_imgs.extend(os.path.join(cls_dir, f) for f in files[:n_per_class])
    print(f'  preloading {len(test_imgs)} images...')
    return [val_tf(Image.open(p).convert('RGB')).unsqueeze(0) for p in test_imgs]


def measure_inference_time(model_names, runs_dir, test_dir, device, n_per_class=25, warmup=5):
    """measure batch_size=1 per-image latency on the target device."""
    tensors = [t.to(device) for t in collect_sample_tensors(test_dir, n_per_class)]
    time_results = {}

    for name in model_names:
        seed = BEST_SEEDS[name]
        ckpt_path = os.path.join(runs_dir, name, f'seed_{seed}', 'best.pt')
        model = load_checkpoint_weights(ckpt_path, name, device)

        with torch.no_grad():
            for t in tensors[:warmup]:
                _ = model(t)
        if device.type == 'cuda':
            torch.cuda.synchronize()

        times = []
        with torch.no_grad():
            for t in tensors:
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(t)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)

        mean_ms = float(np.mean(times)) * 1000
        std_ms = float(np.std(times)) * 1000
        time_results[name] = {
            'mean_ms': round(mean_ms, 2),
            'std_ms': round(std_ms, 2),
            'n_images': len(tensors),
            'device': device.type,
        }
        print(f'  {name:20s}: {mean_ms:.1f} +/- {std_ms:.1f} ms/image')
    return time_results


def compute_significance(model_names, eval_dir):
    """run paired t-tests across seeds on held-out test macro f1."""
    f1_per_model = {}
    for name in model_names:
        vals = []
        for seed in SEEDS:
            eval_path = os.path.join(eval_dir, name, f'seed_{seed}', 'eval.json')
            with open(eval_path) as f:
                data = json.load(f)
            vals.append(data['kaggle_test']['macro_f1'])
        f1_per_model[name] = vals
        print(f'  {name:20s}: {vals}  mean={np.mean(vals):.4f}')

    sig_results = {}
    print()
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            fa, fb = f1_per_model[a], f1_per_model[b]
            diff = float(np.mean(fa)) - float(np.mean(fb))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                _, p_t = ttest_rel(fa, fb)
            pair_key = f'{a}_vs_{b}'
            sig_results[pair_key] = {
                'model_a': a,
                'model_b': b,
                'f1_a': fa,
                'f1_b': fb,
                'mean_diff': round(diff, 4),
                'p_value_ttest': round(float(p_t), 4),
                'significant_05': bool(p_t < 0.05),
            }
            sig = '* p<0.05' if p_t < 0.05 else 'n.s.'
            print(f'  {a} vs {b}: diff={diff:+.4f}  p={p_t:.4f}  {sig}')

    print('\n  note: n=3 seeds -> low statistical power. results are indicative.')
    return sig_results


def main():
    parser = argparse.ArgumentParser(description='compute efficiency metrics and paired significance tests')
    parser.add_argument('--runs-dir', default=os.path.join(PROJECT, 'results', 'kaggle_runs'))
    parser.add_argument('--kaggle-test', default=os.path.join(PROJECT, 'data', 'kaggle', 'Testing'))
    parser.add_argument('--eval-dir', default=os.path.join(PROJECT, 'results', 'test_eval'))
    parser.add_argument('--out-dir', default=os.path.join(PROJECT, 'results'))
    parser.add_argument('--n-per-class', type=int, default=25)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('cuda requested but not available')
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    print('=' * 60)
    print('1. PARAMETER COUNTS')
    print('=' * 60)
    param_results = compute_params(MODELS_LIST)

    print('\n' + '=' * 60)
    print('2. FLOPS (fvcore, input 1x3x224x224)')
    print('=' * 60)
    flop_results = compute_flops(MODELS_LIST)

    print('\n' + '=' * 60)
    print(f'3. INFERENCE TIME (batch_size=1, {args.n_per_class * len(CLASS_NAMES)} images, {device.type.upper()})')
    print('=' * 60)
    time_results = measure_inference_time(
        MODELS_LIST, args.runs_dir, args.kaggle_test, device,
        n_per_class=args.n_per_class, warmup=args.warmup,
    )

    print('\n' + '=' * 60)
    print('4. STATISTICAL SIGNIFICANCE (paired t-test on macro f1, n=3 seeds)')
    print('=' * 60)
    sig_results = compute_significance(MODELS_LIST, args.eval_dir)

    device_label = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    efficiency = {
        'platform': {
            'python': platform.python_version(),
            'pytorch': torch.__version__,
            'device': device_label,
            'os': platform.system(),
        },
        'params': param_results,
        'flops': flop_results,
        'inference': time_results,
    }

    with open(os.path.join(args.out_dir, 'efficiency.json'), 'w') as f:
        json.dump(efficiency, f, indent=2)
    with open(os.path.join(args.out_dir, 'significance.json'), 'w') as f:
        json.dump(sig_results, f, indent=2)

    print(f'\nresults saved to {args.out_dir}/efficiency.json and significance.json')


if __name__ == '__main__':
    main()