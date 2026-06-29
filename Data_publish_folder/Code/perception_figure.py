"""
Reproduce the perception figure (Figure 6) from the per-day decoder results.
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

PREDICTOR_ORDER = [
    'stim', 'post_activity', 'post_activity_pre_activity',
    'stim_post_activity', 'stim_post_activity_pre_activity',
]

TARGET_ORDER = ['binary_brightness', 'brightness', 'color']

PREDICTOR_LABELS = {
    'stim': 'Stimulus Only',
    'post_activity': '$\\Delta$MUA$_e$',
    'pre_activity': 'Pre MUA$_e$',
    'post_activity_pre_activity': '$\\Delta$MUA$_e$ + Pre MUA$_e$',
    'stim_post_activity': 'Stimulus + $\\Delta$MUA$_e$',
    'stim_post_activity_pre_activity': 'Stimulus + $\\Delta$MUA$_e$\n + Pre MUA$_e$',
}

TARGET_LABELS = {
    'binary_brightness': 'Phosphene Detection',
    'brightness': 'Brightness',
    'color': 'Color',
}


def build_overall(per_day_path, out_path=None):
    """Aggregate per-day cross-validation results into overall metrics."""
    per = pd.read_csv(per_day_path)
    rows = []
    for tgt in TARGET_ORDER:
        g = per[per.target == tgt]
        stim = g[g.predictor == 'stim'].set_index('day')[['accuracy', 'f1']]
        for pred in PREDICTOR_ORDER:
            pg = g[g.predictor == pred].set_index('day')[['accuracy', 'f1']]
            acc, f1 = pg['accuracy'].dropna(), pg['f1'].dropna()
            acc_mean, acc_sem = acc.mean(), stats.sem(acc)
            f1_mean, f1_sem = f1.mean(), stats.sem(f1)
            if pred != 'stim':
                # pair each predictor with stim by day
                ja = pg[['accuracy']].join(stim[['accuracy']], rsuffix='_stim').dropna()
                jf = pg[['f1']].join(stim[['f1']], rsuffix='_stim').dropna()
                t_acc, p_acc = stats.ttest_rel(ja['accuracy'], ja['accuracy_stim'])
                t_f1, p_f1 = stats.ttest_rel(jf['f1'], jf['f1_stim'])
            else:
                t_acc = p_acc = t_f1 = p_f1 = np.nan
            rows.append({
                'predictor': pred,
                'accuracy_mean': acc_mean, 'accuracy_sem': acc_sem,
                'error_mean': 1 - acc_mean, 'error_sem': acc_sem,
                'f1_mean': f1_mean, 'f1_sem': f1_sem,
                't_stat_vs_stim_error_mean': -t_acc, 'p_value_vs_stim_error_mean': p_acc,
                't_stat_vs_stim_accuracy_mean': t_acc, 'p_value_vs_stim_accuracy_mean': p_acc,
                't_stat_vs_stim_f1_mean': t_f1, 'p_value_vs_stim_f1_mean': p_f1,
                'target': tgt,
            })

    df = pd.DataFrame(rows).sort_values(['target', 'accuracy_mean'], ascending=[True, False])
    # FDR correction per target (the predictor-vs-stim comparisons)
    for tgt in TARGET_ORDER:
        for metric in ('accuracy', 'f1'):
            col = f'p_value_vs_stim_{metric}_mean'
            mask = (df.target == tgt) & df[col].notna()
            if mask.sum() == 0:
                continue
            df.loc[mask, col] = multipletests(df.loc[mask, col].values, method='fdr_bh')[1]
            if metric == 'accuracy':
                df.loc[mask, 'p_value_vs_stim_error_mean'] = df.loc[mask, col].values
    if out_path is not None:
        df.to_csv(out_path, index=False)
        print(f"wrote {out_path} ({len(df)} rows)")
    return df


def plot_perception(metrics_df, save_dir, show=False):
    """Plot the accuracy / F1 comparison (Figure 6) from the overall metrics."""
    metrics = ['accuracy_mean', 'f1_mean']
    metric_titles = ['Accuracy (%)', 'F1 Score']
    metric_errors = ['accuracy_sem', 'f1_sem']

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 12
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Arial'
    plt.rcParams['mathtext.it'] = 'Arial:italic'
    plt.rcParams['mathtext.bf'] = 'Arial:bold'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.edgecolor'] = 'black'

    fig, axes = plt.subplots(len(metrics), len(TARGET_ORDER), figsize=(10, 5))
    fig.subplots_adjust(hspace=0.4, wspace=0.3)

    for i, (metric, error_metric, title) in enumerate(zip(metrics, metric_errors, metric_titles)):
        for j, target in enumerate(TARGET_ORDER):
            df = metrics_df[metrics_df['target'] == target]
            ax = axes[i, j]

            available, values, errors = [], [], []
            for pred in PREDICTOR_ORDER:
                if pred in df['predictor'].values:
                    row = df[df['predictor'] == pred]
                    available.append(pred)
                    values.append(row[metric].values[0])
                    errors.append(row[error_metric].values[0])
            labels = [PREDICTOR_LABELS.get(p, p) for p in available]

            x = np.arange(len(available))
            if metric == 'accuracy_mean':
                values = [v * 100 for v in values]
                errors = [e * 100 for e in errors]
            ax.bar(x, values, yerr=errors, capsize=5, alpha=1.0,
                   color='skyblue', edgecolor='black', linewidth=1.5)

            # significance vs stim (asterisks from the precomputed, FDR-corrected p-values)
            for k, (val, err) in enumerate(zip(values, errors)):
                p = df[df['predictor'] == available[k]][f'p_value_vs_stim_{metric}'].values[0]
                if pd.isna(p):
                    continue
                mark = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
                if mark:
                    ax.text(x[k], val + err + 0.02, mark, ha='center', fontsize=10, fontfamily='Arial')

            if j == 0:
                ax.set_ylabel(title, fontfamily='Arial')
            if i == 0:
                ax.set_title(TARGET_LABELS[target], fontfamily='Arial')
            ax.set_xticks(x)
            if i == len(metrics) - 1:
                ax.set_xticklabels(labels, rotation=45, ha='right', fontfamily='Arial')
            else:
                ax.set_xticklabels([])
            ax.grid(True, axis='y', alpha=0.3)
            ax.set_ylim([0, 1.1] if metric == 'f1_mean' else [0, 110])

            # dashed stimulus-only baseline
            if 'stim' in df['predictor'].values:
                stim_value = df[df['predictor'] == 'stim'][metric].values[0]
                if metric == 'accuracy_mean':
                    stim_value *= 100
                ax.axhline(y=stim_value, color='red', linestyle='--', alpha=1.0, linewidth=1.5)

    for ax in axes.flatten():
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily('Arial')

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out = os.path.join(save_dir, 'perception_performance_comparison.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    print(f"wrote {out}")
    if show:
        plt.show()


def main():
    path = os.path.dirname(os.path.abspath(__file__))

    p = argparse.ArgumentParser(description="Build the perception metrics table and figure from per-day results.")
    p.add_argument('--per_day', default=os.path.join(path, '..', 'Data', 'perception_per_day_metrics.csv'))
    p.add_argument('--metrics_out', default=os.path.join(path, '..', 'Data', 'perception_overall_metrics.csv'))
    p.add_argument('--save_dir', default='.', help='Directory to save the figure (default: current directory).')
    p.add_argument('--show', action='store_true')
    a = p.parse_args()

    metrics_df = build_overall(a.per_day, a.metrics_out)
    plot_perception(metrics_df, a.save_dir, show=a.show)


if __name__ == "__main__":
    main()
