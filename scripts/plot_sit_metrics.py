"""Plot the released SiT results: python scripts/plot_sit_metrics.py.

Requires matplotlib (only for redrawing the figure, not for sampling).
SADrift values come from evaluation/sit_metrics.json. The separate paper Heun
reference is labeled explicitly and is not a new matched-protocol measurement.
"""
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'docs/images/SADrift-FID-vs-Steps.svg')
    parser.add_argument('--preview', type=Path, help='Optional PNG preview')
    args = parser.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    metrics = json.loads((ROOT / 'evaluation/sit_metrics.json').read_text())
    series = {
        method: sorted((row['nodes'], row['metrics']['FID'])
                       for row in metrics['rows'] if row['method'] == method)
        for method in ('SADrift', 'SADrift+OU')
    }
    if not all(series.values()):
        raise ValueError('Both released SiT variants must have measured results')
    reference = json.loads((ROOT / 'evaluation/heun_paper_reference.json').read_text())
    series = {'Heun (paper reference)': sorted(
        (row['reported_steps'], row['metrics']['FID']) for row in reference['rows']), **series}

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 16,
        'text.color': '#204c91', 'axes.labelcolor': '#204c91',
        'xtick.color': '#62748a', 'ytick.color': '#62748a',
        'svg.fonttype': 'none', 'svg.hashsalt': 'sadrift-sit-metrics',
    })
    fig, ax = plt.subplots(figsize=(13.2, 7.4), facecolor='white')
    fig.subplots_adjust(left=.10, right=.88, bottom=.13, top=.71)
    fig.text(.055, .93, 'SiT-XL/2 · ImageNet-256', fontsize=26, weight='bold')
    fig.text(.055, .875, 'FID vs. Steps', fontsize=18, color='#62748a')
    fig.text(.94, .925, '50,000 samples · CFG 1.5',
             fontsize=13, color='#62748a', ha='right')

    styles = {
        'Heun (paper reference)': dict(color='#91a0b3', lw=2.5,
                                       linestyle=(0, (5, 4)), marker='s', ms=8,
                                       label='Heun (paper reference)', zorder=2),
        'SADrift': dict(color='#087f8c', lw=3.6, marker='o', ms=9,
                        label='SADrift (default)', zorder=3),
        'SADrift+OU': dict(color='#916ba4', lw=2.0, linestyle=(0, (5, 4)),
                          marker='D', ms=6, markerfacecolor='white',
                          label='SADrift + OU', zorder=4),
    }
    for method, values in series.items():
        xs, ys = zip(*values)
        ax.plot(xs, ys, **styles[method])
        # The modes nearly overlap: offset labels, never the measured points.
        for x, y in values:
            paper = method == 'Heun (paper reference)'
            last = x == xs[-1]
            offset = (40 if last else 13) if paper else (7 if last else 23) if method == 'SADrift' else (-19 if last else -26)
            x_offset = -20 if paper and last else 12
            ax.annotate(f'{y:.2f}' if paper else f'{y:.4f}', (x, y), xytext=(x_offset, offset),
                        textcoords='offset points', va='center',
                        ha='right' if paper and last else 'left',
                        arrowprops=dict(arrowstyle='-', color=styles[method]['color'], lw=.8)
                        if paper and last else None,
                        color=styles[method]['color'], weight='bold', fontsize=15)

    steps = sorted({x for values in series.values() for x, _ in values})
    ax.set_xticks(steps)
    span = max(steps) - min(steps) or 1
    ax.set_xlim(min(steps) - span * .07, max(steps) + span * .15)
    ax.set_ylim(0, max(y for v in series.values() for _, y in v) * 1.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel('Steps', labelpad=12, fontsize=17)
    ax.set_ylabel('FID ↓', labelpad=14, fontsize=17)
    ax.grid(axis='y', color='#e1e7ef', linewidth=1.1)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c6cfdb')
    ax.tick_params(axis='both', length=0, pad=10)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.04), ncol=3,
              frameon=False, handlelength=2.5, columnspacing=1.6, fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format='svg', metadata={
        'Date': None, 'Title': 'Released SADrift SiT FID versus Steps',
        'Description': json.dumps({'source': 'evaluation/sit_metrics.json',
                                   'paper_reference': 'evaluation/heun_paper_reference.json',
                                   'execution_protocol_equivalence_verified': False,
                                   'series': series}, sort_keys=True),
    })
    svg = args.output.read_text(encoding='utf-8')
    args.output.write_text('\n'.join(line.rstrip() for line in svg.splitlines()) + '\n',
                           encoding='utf-8', newline='\n')
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=160)
    plt.close(fig)
    print(json.dumps({'output': args.output.name, 'series': series}, indent=2))


if __name__ == '__main__':
    main()
