# export high-quality figures for the paper draft into paper/paper_figs/
# loads all metrics dynamically from results/ jsons (no hardcoded numbers)
import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

PLT_RC = {
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--',
    'axes.spines.top': False,
    'axes.spines.right': False,
}
matplotlib.rcParams.update(PLT_RC)

MODELS = ['resnet50', 'efficientnet_b0', 'vit_b16', 'hybrid']
MODEL_LABEL = {
    'resnet50': 'ResNet-50',
    'efficientnet_b0': 'EfficientNet-B0',
    'vit_b16': 'ViT-B/16',
    'hybrid': 'Hybrid CNN-ViT',
}
SEEDS = [42, 1337, 2026]
COLORS = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']
SEED_COLORS = {42: '#4878d0', 1337: '#6acc65', 2026: '#d65f5f'}
SEED_MARKERS = {42: 'o', 1337: 's', 2026: 'D'}
SEED_BEST_SIZE = {42: 85, 1337: 55, 2026: 45}
SEED_BEST_Z = {42: 5, 1337: 6, 2026: 7}
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']


def load_json(path):
    """read and parse json file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_fig(fig, out_dir, base_name):
    """save crisp 300 dpi png and vector pdf."""
    png_path = os.path.join(out_dir, f'{base_name}.png')
    pdf_path = os.path.join(out_dir, f'{base_name}.pdf')
    fig.savefig(png_path, bbox_inches='tight', dpi=300)
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f'saved: {png_path} and {pdf_path}')


def export_fig1_learning_curves(results_dir, out_dir):
    """plot validation macro f1 trajectories across all 12 training runs."""
    runs_dir = os.path.join(results_dir, 'kaggle_runs')
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=False)
    axes = axes.flatten()
    for ax_i, model in enumerate(MODELS):
        ax = axes[ax_i]
        for seed in SEEDS:
            log_path = os.path.join(runs_dir, model, f'seed_{seed}', 'log.json')
            recs = load_json(log_path)
            epochs = [r['epoch'] for r in recs]
            f1s = [r['val_f1'] for r in recs]
            ax.plot(epochs, f1s, color=SEED_COLORS[seed], lw=1.7,
                    label=f'seed {seed}', marker=SEED_MARKERS[seed],
                    markersize=3.2, alpha=0.88)
            best = int(np.argmax(f1s))
            ax.scatter([epochs[best]], [f1s[best]], color=SEED_COLORS[seed],
                       marker=SEED_MARKERS[seed], s=SEED_BEST_SIZE[seed],
                       zorder=SEED_BEST_Z[seed], edgecolors='k', linewidths=0.8)
        ax.set_title(MODEL_LABEL[model], fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=9.5)
        ax.set_ylabel('Val. Macro F1', fontsize=9.5)
        ax.set_ylim(0.895, 1.006)
        ax.legend(loc='lower right', framealpha=0.92, fontsize=8.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.3f}'))
    fig.suptitle('Validation Macro F\u2081 Learning Curves \u2014 All 12 Training Runs',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout(pad=1.0)
    save_fig(fig, out_dir, 'fig1_learning_curves')


def export_fig3_confusion_matrices(results_dir, out_dir, summary):
    """plot normalized and raw confusion matrices for the best seed of each model."""
    test_eval_dir = os.path.join(results_dir, 'test_eval')
    per_run = summary['per_run']
    best_seeds = {}
    for model in MODELS:
        best_seed_key = max(
            per_run[model],
            key=lambda sk: per_run[model][sk]['kaggle_test']['macro_f1'],
        )
        best_seeds[model] = int(best_seed_key.replace('seed_', ''))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    images = []
    for ax_i, model in enumerate(MODELS):
        r_idx, c_idx = divmod(ax_i, 2)
        ax = axes[r_idx, c_idx]
        seed = best_seeds[model]
        data = load_json(os.path.join(test_eval_dir, model, f'seed_{seed}', 'eval.json'))
        cm = np.array(data['kaggle_test']['confusion_matrix'])
        n_classes = cm.shape[0]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        images.append(im)
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        macro_f1 = data['kaggle_test']['macro_f1']
        ax.set_title(f'{MODEL_LABEL[model]}\n(seed {seed}, $F_1={macro_f1:.4f}$)',
                     fontsize=10.5, fontweight='bold', pad=4)
        if r_idx == 1:
            ax.set_xticklabels(CLASS_NAMES, rotation=22, ha='right', fontsize=9.5, fontweight='bold')
            ax.set_xlabel('Predicted Label', fontsize=10.5, fontweight='bold', labelpad=4)
        else:
            ax.set_xticklabels([])
            ax.tick_params(bottom=False)
        if c_idx == 0:
            ax.set_yticklabels(CLASS_NAMES, fontsize=9.5, fontweight='bold')
            ax.set_ylabel('True Label', fontsize=10.5, fontweight='bold', labelpad=4)
        else:
            ax.set_yticklabels([])
            ax.tick_params(left=False)
        for r in range(n_classes):
            for c in range(n_classes):
                val_norm = cm_norm[r, c]
                raw_cnt = cm[r, c]
                color = 'white' if val_norm > 0.55 else 'black'
                ax.text(c, r - 0.12, f'{val_norm:.2f}', ha='center', va='center',
                        fontsize=13.0, fontweight='bold', color=color)
                ax.text(c, r + 0.16, f'({raw_cnt})', ha='center', va='center',
                        fontsize=10.5, fontweight='bold', color=color)
    fig.subplots_adjust(left=0.15, right=0.87, bottom=0.12, top=0.92, wspace=0.10, hspace=0.22)
    cbar_ax = fig.add_axes([0.89, 0.12, 0.024, 0.78])
    cbar = fig.colorbar(images[0], cax=cbar_ax)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label('Normalised Proportion', fontsize=11, fontweight='bold')
    save_fig(fig, out_dir, 'fig3_confusion_matrices')


def export_fig9_figshare_sensitivity(out_dir, summary, audit):
    """compare kaggle held-out accuracy against upright figshare sensitivity accuracy."""
    agg_k = summary['aggregated']
    agg_f = summary['aggregated_figshare']
    k_means = [agg_k[m]['accuracy']['mean'] for m in MODELS]
    k_stds = [agg_k[m]['accuracy']['std'] for m in MODELS]
    f_means = [agg_f[m]['accuracy']['mean'] for m in MODELS]
    f_stds = [agg_f[m]['accuracy']['std'] for m in MODELS]

    th = audit['kaggle_train_vs_figshare']['phash_thresholds']
    ov0_pct = th['le_0']['unique_b_pct']
    ov4_pct = th['le_4']['unique_b_pct']

    labels = [MODEL_LABEL[m] for m in MODELS]
    x = np.arange(len(MODELS))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - w / 2, k_means, w, yerr=k_stds, capsize=4,
           color=COLORS, alpha=0.85,
           label='Kaggle Test (4-class, held-out)', edgecolor='#333', linewidth=0.8,
           error_kw={'linewidth': 1.2, 'color': '#333'})
    ax.bar(x + w / 2, f_means, w, yerr=f_stds, capsize=4,
           color=COLORS, alpha=0.45, hatch='//',
           label='Figshare Upright (3-class, sensitivity)', edgecolor='#333', linewidth=0.8,
           error_kw={'linewidth': 1.2, 'color': '#333'})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('Accuracy')
    ax.set_title(
        f'Cross-Dataset Comparison: Kaggle Held-Out vs. Upright Figshare\n'
        f'(pHash=0 overlap: {ov0_pct:.1f}% of Figshare, {ov4_pct:.1f}% at dist<=4 \u2014 not independent)',
        fontsize=10,
    )
    ax.set_ylim(0.89, 1.028)
    ax.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    ax.axhline(1.00, color='#888', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.axhline(0.90, color='gray', linestyle=':', alpha=0.5)
    ax.legend(loc='upper center', ncol=2, framealpha=0.92)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.3f}'))
    fig.tight_layout()
    save_fig(fig, out_dir, 'fig9_figshare_sensitivity')


def export_fig_gradcam_composite(results_dir, out_dir):
    """assemble 2x4 saliency overlay composite from freshly generated overlays."""
    xai_dir = os.path.join(results_dir, 'xai')
    labels_cols = [
        'ResNet-50\n(Grad-CAM)',
        'EfficientNet-B0\n(Grad-CAM)',
        'ViT-B/16\n(Attn. Rollout)',
        'Hybrid CNN-ViT\n(Grad-CAM)',
    ]
    rows = [
        {'class': 'glioma', 'file': 'Te-gl_1_overlay.png', 'label': 'Glioma\n(Te-gl_1)'},
        {'class': 'meningioma', 'file': 'Te-aug-me_1_overlay.png', 'label': 'Meningioma\n(Te-aug-me_1)'},
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.4))
    for ri, row in enumerate(rows):
        for mi, (model, col_label) in enumerate(zip(MODELS, labels_cols)):
            ax = axes[ri, mi]
            path = os.path.join(xai_dir, model, 'overlays', row['class'], row['file'])
            if os.path.exists(path):
                img = Image.open(path).convert('RGB')
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_facecolor('#cccccc')
            ax.axis('off')
            if ri == 0:
                ax.set_title(col_label, fontsize=10, fontweight='bold', pad=6)
            if mi == 0:
                ax.text(-0.12, 0.5, row['label'], fontsize=11, fontweight='bold',
                        va='center', ha='center', rotation=90, transform=ax.transAxes)

    fig.text(0.5, 0.99, 'Saliency Maps for Representative MRI Samples',
             ha='center', va='bottom', fontsize=12, fontweight='bold',
             transform=fig.transFigure)
    fig.tight_layout(pad=0.8, h_pad=1.0, w_pad=0.5)
    save_fig(fig, out_dir, 'fig_gradcam_composite')


def export_fig5_xai_metrics(out_dir, xai_summary):
    """plot deletion auc and class-locked perturbation stability across all 4 models."""
    del_auc_mean = [xai_summary[m]['del_auc']['mean'] for m in MODELS]
    del_auc_std = [xai_summary[m]['del_auc']['std'] for m in MODELS]
    stab_mean = [xai_summary[m]['stab']['mean'] for m in MODELS]
    stab_std = [xai_summary[m]['stab']['std'] for m in MODELS]
    stab_n_valid = [xai_summary[m]['stab']['n_valid'] for m in MODELS]
    stab_n_total = [xai_summary[m]['n_images'] for m in MODELS]

    labels = [MODEL_LABEL[m] for m in MODELS]
    x = np.arange(len(MODELS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.8))
    badge_props = dict(boxstyle='round,pad=0.2', facecolor='white',
                       edgecolor='gray', alpha=0.92, linewidth=0.5)

    bars1 = ax1.bar(x, del_auc_mean, yerr=del_auc_std, capsize=5,
                    color=COLORS, alpha=0.82, width=0.58,
                    error_kw={'linewidth': 1.4, 'color': '#333', 'zorder': 3},
                    edgecolor='#333', linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha='right', fontsize=9)
    ax1.set_ylabel('Deletion AUC (lower is better)', fontsize=9.5)
    ax1.set_title('Deletion Faithfulness (Del-AUC)', fontsize=10.5, fontweight='bold')
    ax1.set_ylim(0, 0.92)
    best1 = int(np.argmin(del_auc_mean))
    bars1[best1].set_edgecolor('#111')
    bars1[best1].set_linewidth(2.0)

    for bar, v in zip(bars1, del_auc_mean):
        ax1.text(bar.get_x() + bar.get_width() / 2, v / 2, f'{v:.4f}',
                 ha='center', va='center', fontsize=8.5, fontweight='bold',
                 bbox=badge_props, zorder=10)
    ax1.axhline(y=0.5, color='gray', linestyle=':', alpha=0.7, label='Random baseline', zorder=1)
    ax1.legend(loc='upper left', fontsize=8.5)

    # cap upper visual error whisker at 1.0 since spearman correlation <= 1.0
    stab_upper = [min(s, max(0.0, 1.0 - m)) for m, s in zip(stab_mean, stab_std)]
    bars2 = ax2.bar(x, stab_mean, yerr=[stab_std, stab_upper], capsize=5,
                    color=COLORS, alpha=0.82, width=0.58,
                    error_kw={'linewidth': 1.4, 'color': '#333', 'zorder': 3},
                    edgecolor='#333', linewidth=0.8, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha='right', fontsize=9)
    ax2.set_ylabel('Spearman Correlation (higher is better)', fontsize=9.5)
    ax2.set_title('Class-Locked Perturbation Stability (Stab)', fontsize=10.5, fontweight='bold')
    ax2.set_ylim(0.45, 1.06)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.axhline(1.0, color='#888', linestyle='--', linewidth=0.8, alpha=0.6, zorder=1)
    best2 = int(np.argmax(stab_mean))
    bars2[best2].set_edgecolor('#111')
    bars2[best2].set_linewidth(2.0)

    for bar, v, nv, nt in zip(bars2, stab_mean, stab_n_valid, stab_n_total):
        txt = f'{v:.4f}' if nv == nt else f'{v:.4f}\n(n={nv}/{nt})'
        ax2.text(bar.get_x() + bar.get_width() / 2, 0.56, txt,
                 ha='center', va='center', fontsize=8.5, fontweight='bold',
                 bbox=badge_props, zorder=10)

    fig.suptitle('Explainability Metrics \u2014 XAI Quality Comparison', fontsize=11.5, fontweight='bold')
    fig.tight_layout(pad=0.8)
    save_fig(fig, out_dir, 'fig5_xai_metrics')


def export_fig4_efficiency_pareto(out_dir, summary, efficiency):
    """plot flops vs held-out test accuracy bubble chart."""
    acc = [summary['aggregated'][m]['accuracy']['mean'] for m in MODELS]
    flops = [efficiency['flops'][m]['gflops'] for m in MODELS]
    params = [efficiency['params'][m]['total_M'] for m in MODELS]
    infer = [efficiency['inference'][m]['mean_ms'] for m in MODELS]
    labels = [MODEL_LABEL[m] for m in MODELS]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sizes = [p * 8 for p in params]
    sc = ax.scatter(flops, acc, s=sizes, c=infer, cmap='RdYlGn_r',
                    alpha=0.85, edgecolors='#333', linewidths=1.2, zorder=5)
    cb = plt.colorbar(sc, ax=ax, label='CPU Inference Time (ms/image)', pad=0.02)
    cb.ax.tick_params(labelsize=9)

    offsets = {
        'ResNet-50': (0.40, 0.0006),
        'EfficientNet-B0': (0.50, 0.0016),
        'ViT-B/16': (-1.2, 0.0018),
        'Hybrid CNN-ViT': (0.40, 0.0006),
    }

    for i, (label, x_val, y_val) in enumerate(zip(labels, flops, acc)):
        dx, dy = offsets.get(label, (0.2, 0.0005))
        align = 'right' if label == 'ViT-B/16' else 'left'
        ax.annotate(f'{label}\n({params[i]:.1f}M params)',
                    xy=(x_val, y_val), xytext=(x_val + dx, y_val + dy),
                    fontsize=8.5, ha=align,
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.0))

    ax.set_xlabel('FLOPs (G)', fontsize=9.5)
    ax.set_ylabel('Test Set Accuracy', fontsize=9.5)
    ax.set_title('Efficiency\u2013Accuracy Trade-off\n'
                 '(bubble area proportional to parameter count; colour = inference time)',
                 fontsize=10.5, fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.3f}'))
    ax.set_xlim(-1, 20.5)
    ax.set_ylim(0.944, 0.960)

    eff_idx = MODELS.index('efficientnet_b0')
    ax.annotate('Pareto\nOptimum', xy=(flops[eff_idx], acc[eff_idx]),
                xytext=(1.2, 0.9525),
                fontsize=8.5, color='#d62728', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))

    fig.tight_layout(pad=0.8)
    save_fig(fig, out_dir, 'fig4_efficiency_pareto')


def main():
    parser = argparse.ArgumentParser(description='export paper figures from saved result jsons')
    parser.add_argument('--results-dir', default=os.path.join(PROJECT, 'results'))
    parser.add_argument('--out-dir', default=os.path.join(PROJECT, 'paper', 'paper_figs'))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summary = load_json(os.path.join(args.results_dir, 'test_eval', 'summary.json'))
    audit = load_json(os.path.join(args.results_dir, 'audit_log.json'))
    xai_summary = load_json(os.path.join(args.results_dir, 'xai', 'xai_summary.json'))
    efficiency = load_json(os.path.join(args.results_dir, 'efficiency.json'))

    print(f'exporting paper figures to {args.out_dir} ...')
    export_fig1_learning_curves(args.results_dir, args.out_dir)
    export_fig3_confusion_matrices(args.results_dir, args.out_dir, summary)
    export_fig9_figshare_sensitivity(args.out_dir, summary, audit)
    export_fig_gradcam_composite(args.results_dir, args.out_dir)
    export_fig5_xai_metrics(args.out_dir, xai_summary)
    export_fig4_efficiency_pareto(args.out_dir, summary, efficiency)
    print('all 6 paper figures successfully exported!')


if __name__ == '__main__':
    main()