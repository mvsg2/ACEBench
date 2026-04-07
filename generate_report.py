#!/usr/bin/env python3
"""Generate PNG report plots and tables for ACEBench WildToolBench results."""

import json
import os
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.1)

MODELS = ['qwen3:8b', 'qwen3:14b', 'qwen3:32b', 'gemma4:31b']
MODEL_LABELS = ['Qwen3-8B', 'Qwen3-14B', 'Qwen3-32B', 'Gemma4-31B']
MODEL_COLORS = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
SCORE_DIR = 'score_all/score_en'
OUT_DIR = 'report'

CATEGORIES = [
    'atom_bool', 'atom_enum', 'atom_list', 'atom_number',
    'atom_object_deep', 'atom_object_short',
    'multi_turn_user_adjust', 'multi_turn_user_switch',
    'preference', 'similar_api',
    'single_turn_parallel_function', 'single_turn_single_function',
    'error_param', 'incomplete', 'irrelevant',
]

CAT_LABELS = [
    'Bool', 'Enum', 'List', 'Number',
    'Obj Deep', 'Obj Short',
    'MT Adjust', 'MT Switch',
    'Preference', 'Similar API',
    'Parallel Fn', 'Single Fn',
    'Error Param', 'Incomplete', 'Irrelevant',
]

CHALLENGE_MAP = {
    'single_turn_parallel_function': 'Compositional\nTask',
    'preference': 'Implicit\nIntent',
    'similar_api': 'Implicit\nIntent',
    'multi_turn_user_adjust': 'Instruction\nTransition',
    'multi_turn_user_switch': 'Instruction\nTransition',
}

os.makedirs(OUT_DIR, exist_ok=True)


def load_scores():
    """Load all score data. Returns {model: {category: {accuracy, correct, total}}}"""
    scores = {}
    errors_by_model = {}
    for model in MODELS:
        scores[model] = {}
        errors_by_model[model] = []
        model_dir = os.path.join(SCORE_DIR, model)
        for f in sorted(os.listdir(model_dir)):
            if not f.endswith('_score.json'):
                continue
            cat = f.replace('data_normal_', '').replace('data_special_', '').replace('_score.json', '')
            fp = os.path.join(model_dir, f)
            with open(fp) as fh:
                lines = fh.readlines()
            summary = json.loads(lines[0])
            scores[model][cat] = summary
            for line in lines[1:]:
                if line.strip():
                    entry = json.loads(line)
                    if not entry.get('valid', True):
                        entry['_category'] = cat
                        errors_by_model[model].append(entry)
    return scores, errors_by_model


def plot_1_overall_accuracy(scores):
    """Bar chart of overall accuracy per model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = []
    for model in MODELS:
        tc = sum(s['correct_count'] for s in scores[model].values())
        tt = sum(s['total_count'] for s in scores[model].values())
        accs.append(tc / tt * 100)

    bars = ax.bar(MODEL_LABELS, accs, color=MODEL_COLORS, edgecolor='white', width=0.6)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=13)

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Overall Accuracy by Model', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '1_overall_accuracy.png'), dpi=200)
    plt.close(fig)
    print('  -> 1_overall_accuracy.png')


def plot_2_category_heatmap(scores):
    """Heatmap of accuracy across all categories and models."""
    data = np.zeros((len(CATEGORIES), len(MODELS)))
    for j, model in enumerate(MODELS):
        for i, cat in enumerate(CATEGORIES):
            data[i, j] = scores[model][cat]['accuracy'] * 100

    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=40, vmax=100)

    ax.set_xticks(range(len(MODEL_LABELS)))
    ax.set_xticklabels(MODEL_LABELS, fontsize=11)
    ax.set_yticks(range(len(CAT_LABELS)))
    ax.set_yticklabels(CAT_LABELS, fontsize=10)

    for i in range(len(CATEGORIES)):
        for j in range(len(MODELS)):
            val = data[i, j]
            color = 'white' if val < 60 else 'black'
            ax.text(j, i, f'{val:.0f}%', ha='center', va='center',
                    fontsize=10, fontweight='bold', color=color)

    ax.set_title('Accuracy by Category & Model (%)', fontsize=14, fontweight='bold', pad=12)
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Accuracy %', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '2_category_heatmap.png'), dpi=200)
    plt.close(fig)
    print('  -> 2_category_heatmap.png')


def plot_3_scaling_line(scores):
    """Line chart showing Qwen3 scaling trajectory across categories."""
    qwen_models = ['qwen3:8b', 'qwen3:14b', 'qwen3:32b']
    qwen_labels = ['8B', '14B', '32B']
    x = [0, 1, 2]

    # Group categories
    groups = {
        'Atom Types': ['atom_bool', 'atom_enum', 'atom_list', 'atom_number', 'atom_object_deep', 'atom_object_short'],
        'Multi-Turn': ['multi_turn_user_adjust', 'multi_turn_user_switch'],
        'Single-Turn': ['single_turn_parallel_function', 'single_turn_single_function'],
        'Implicit Intent': ['preference', 'similar_api'],
        'Special': ['error_param', 'incomplete', 'irrelevant'],
    }
    group_colors = ['#4C72B0', '#C44E52', '#55A868', '#8172B2', '#CCB974']

    fig, ax = plt.subplots(figsize=(9, 6))
    for (gname, cats), color in zip(groups.items(), group_colors):
        accs = []
        for model in qwen_models:
            tc = sum(scores[model][c]['correct_count'] for c in cats)
            tt = sum(scores[model][c]['total_count'] for c in cats)
            accs.append(tc / tt * 100)
        ax.plot(x, accs, 'o-', label=gname, color=color, linewidth=2.5, markersize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(qwen_labels, fontsize=12)
    ax.set_xlabel('Qwen3 Model Size', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Qwen3 Scaling: Accuracy by Category Group', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(40, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '3_scaling_trajectory.png'), dpi=200)
    plt.close(fig)
    print('  -> 3_scaling_trajectory.png')


def plot_4_gemma_vs_qwen32(scores):
    """Grouped bar chart: Gemma4-31B vs Qwen3-32B per category."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(CATEGORIES))
    width = 0.35

    qwen_accs = [scores['qwen3:32b'][c]['accuracy'] * 100 for c in CATEGORIES]
    gemma_accs = [scores['gemma4:31b'][c]['accuracy'] * 100 for c in CATEGORIES]

    ax.bar(x - width/2, qwen_accs, width, label='Qwen3-32B', color='#C44E52', edgecolor='white')
    ax.bar(x + width/2, gemma_accs, width, label='Gemma4-31B', color='#8172B2', edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(CAT_LABELS, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Gemma4-31B vs Qwen3-32B: Head-to-Head by Category', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Annotate biggest deltas
    for i in range(len(CATEGORIES)):
        delta = gemma_accs[i] - qwen_accs[i]
        if abs(delta) >= 5:
            higher = max(qwen_accs[i], gemma_accs[i])
            color = '#2ca02c' if delta > 0 else '#d62728'
            ax.text(x[i], higher + 2, f'{delta:+.0f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold', color=color)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '4_gemma_vs_qwen32.png'), dpi=200)
    plt.close(fig)
    print('  -> 4_gemma_vs_qwen32.png')


def plot_5_challenge_type_breakdown(scores):
    """Grouped bar chart by challenge type."""
    challenges = ['Compositional\nTask', 'Implicit\nIntent', 'Instruction\nTransition']
    challenge_cats = {
        'Compositional\nTask': ['single_turn_parallel_function'],
        'Implicit\nIntent': ['preference', 'similar_api'],
        'Instruction\nTransition': ['multi_turn_user_adjust', 'multi_turn_user_switch'],
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(challenges))
    width = 0.18

    for idx, (model, label, color) in enumerate(zip(MODELS, MODEL_LABELS, MODEL_COLORS)):
        accs = []
        for ch in challenges:
            cats = challenge_cats[ch]
            tc = sum(scores[model][c]['correct_count'] for c in cats)
            tt = sum(scores[model][c]['total_count'] for c in cats)
            accs.append(tc / tt * 100)
        bars = ax.bar(x + (idx - 1.5) * width, accs, width, label=label, color=color, edgecolor='white')
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                    f'{acc:.0f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(challenges, fontsize=11)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy by Challenge Type', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '5_challenge_type_breakdown.png'), dpi=200)
    plt.close(fig)
    print('  -> 5_challenge_type_breakdown.png')


def plot_6_error_type_distribution(errors_by_model):
    """Stacked horizontal bar chart of error types per model."""
    # Get top error types across all models
    all_errors = Counter()
    for model in MODELS:
        for e in errors_by_model[model]:
            all_errors[e.get('error_type', 'unknown')] += 1
    top_types = [et for et, _ in all_errors.most_common(8)]

    type_labels = {
        'wrong_output_format': 'Wrong Output Format',
        'value_error': 'Value Error',
        'addition_args': 'Extra Arguments',
        'error_correction': 'Error Correction',
        'error_detection': 'Error Detection',
        'value_error:string': 'Value Error (String)',
        'wrong functions number': 'Wrong Fn Count',
        'simple_function_checker:unclear': 'Unclear/Ambiguous',
        'function_mismatch': 'Function Mismatch',
        'type_error': 'Type Error',
        'value_error:list/tuple': 'Value Error (List)',
        'value_error:list_dict_count': 'Value Error (Dict Count)',
        'wrong_param': 'Wrong Parameter',
        'lack_args': 'Missing Arguments',
    }

    fig, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(MODELS))
    left = np.zeros(len(MODELS))

    palette = sns.color_palette('Set2', len(top_types))
    for idx, et in enumerate(top_types):
        counts = []
        for model in MODELS:
            c = sum(1 for e in errors_by_model[model] if e.get('error_type') == et)
            counts.append(c)
        counts = np.array(counts)
        label = type_labels.get(et, et)
        bars = ax.barh(y, counts, left=left, label=label, color=palette[idx], edgecolor='white', height=0.6)
        # Add count labels for significant segments
        for i, (l, c) in enumerate(zip(left, counts)):
            if c >= 8:
                ax.text(l + c/2, y[i], str(c), ha='center', va='center', fontsize=9, fontweight='bold')
        left += counts

    ax.set_yticks(y)
    ax.set_yticklabels(MODEL_LABELS, fontsize=11)
    ax.set_xlabel('Number of Errors')
    ax.set_title('Error Type Distribution by Model', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '6_error_type_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  -> 6_error_type_distribution.png')


def plot_7_error_scaling(errors_by_model):
    """Line chart: how top error types change with Qwen3 scale."""
    qwen_models = ['qwen3:8b', 'qwen3:14b', 'qwen3:32b']
    qwen_labels = ['8B', '14B', '32B']
    top_types = ['wrong_output_format', 'value_error', 'addition_args', 'error_correction', 'error_detection', 'value_error:string']

    type_labels = {
        'wrong_output_format': 'Wrong Format',
        'value_error': 'Value Error',
        'addition_args': 'Extra Args',
        'error_correction': 'Error Correction',
        'error_detection': 'Error Detection',
        'value_error:string': 'Value Err (String)',
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    palette = sns.color_palette('tab10', len(top_types))

    for idx, et in enumerate(top_types):
        counts = []
        for model in qwen_models:
            c = sum(1 for e in errors_by_model[model] if e.get('error_type') == et)
            counts.append(c)
        label = type_labels.get(et, et)
        ax.plot(range(3), counts, 'o-', label=label, color=palette[idx], linewidth=2.5, markersize=8)

    ax.set_xticks(range(3))
    ax.set_xticklabels(qwen_labels, fontsize=12)
    ax.set_xlabel('Qwen3 Model Size', fontsize=12)
    ax.set_ylabel('Error Count')
    ax.set_title('Error Types vs Qwen3 Scale: What Improves?', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '7_error_scaling.png'), dpi=200)
    plt.close(fig)
    print('  -> 7_error_scaling.png')


def plot_8_summary_table(scores, errors_by_model):
    """Render the final summary as a styled table image."""
    # Compute data
    rows = []
    for model, label in zip(MODELS, MODEL_LABELS):
        tc = sum(s['correct_count'] for s in scores[model].values())
        tt = sum(s['total_count'] for s in scores[model].values())
        acc = f'{tc/tt*100:.1f}%'

        error_counts = Counter()
        for e in errors_by_model[model]:
            error_counts[e.get('error_type', 'unknown')] += 1
        top_err, top_cnt = error_counts.most_common(1)[0]

        type_labels = {
            'wrong_output_format': 'Wrong Output Format',
            'value_error': 'Value Error',
        }
        top_err_label = type_labels.get(top_err, top_err)

        fixes = {
            'Wrong Output Format': 'Constrained decoding +\nJSON mode enforcement',
            'Value Error': 'Schema-aware prompting +\nvalidation-retry agent',
        }
        fix = fixes.get(top_err_label, 'Prompt engineering')

        rows.append([label, acc, f'{top_err_label} ({top_cnt})', fix])

    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.axis('off')

    col_labels = ['Model', 'Accuracy', 'Top Failure Type', 'Suggested Fix']
    colors_header = ['#2c3e50'] * 4

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.0)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold', fontsize=12)

    # Style rows
    row_colors = ['#ecf0f1', '#ffffff']
    for i in range(len(rows)):
        for j in range(len(col_labels)):
            cell = table[i+1, j]
            cell.set_facecolor(row_colors[i % 2])
            cell.set_edgecolor('#bdc3c7')
            if j == 1:  # Accuracy column
                acc_val = float(rows[i][1].replace('%', ''))
                if acc_val >= 84:
                    cell.set_text_props(color='#27ae60', fontweight='bold')
                elif acc_val >= 80:
                    cell.set_text_props(color='#2980b9', fontweight='bold')
                else:
                    cell.set_text_props(color='#c0392b', fontweight='bold')

    ax.set_title('Final Summary: Model Performance & Recommendations',
                 fontsize=14, fontweight='bold', pad=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '8_summary_table.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  -> 8_summary_table.png')


def plot_9_radar_chart(scores):
    """Radar/spider chart comparing all 4 models across challenge dimensions."""
    dimensions = ['Basic\nAccuracy', 'Compositional\nTasks', 'Implicit\nIntent',
                  'Instruction\nTransition', 'Special\nCases']
    dim_cats = {
        'Basic\nAccuracy': ['atom_bool', 'atom_enum', 'atom_list', 'atom_number', 'atom_object_deep', 'atom_object_short', 'single_turn_single_function'],
        'Compositional\nTasks': ['single_turn_parallel_function'],
        'Implicit\nIntent': ['preference', 'similar_api'],
        'Instruction\nTransition': ['multi_turn_user_adjust', 'multi_turn_user_switch'],
        'Special\nCases': ['error_param', 'incomplete', 'irrelevant'],
    }

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    for model, label, color in zip(MODELS, MODEL_LABELS, MODEL_COLORS):
        values = []
        for dim in dimensions:
            cats = dim_cats[dim]
            tc = sum(scores[model][c]['correct_count'] for c in cats)
            tt = sum(scores[model][c]['total_count'] for c in cats)
            values.append(tc / tt * 100)
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=label, color=color)
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=10)
    ax.set_ylim(40, 100)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_yticklabels(['50%', '60%', '70%', '80%', '90%', '100%'], fontsize=8)
    ax.set_title('Model Capability Radar', fontsize=14, fontweight='bold', pad=25)
    ax.legend(loc='lower right', bbox_to_anchor=(1.25, 0), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '9_radar_chart.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  -> 9_radar_chart.png')


def plot_10_accuracy_table(scores):
    """Full accuracy table as a styled PNG."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis('off')

    col_labels = ['Category'] + MODEL_LABELS
    rows = []
    for cat, cat_label in zip(CATEGORIES, CAT_LABELS):
        row = [cat_label]
        for model in MODELS:
            acc = scores[model][cat]['accuracy'] * 100
            row.append(f'{acc:.0f}%')
        rows.append(row)

    # Add overall row
    overall_row = ['OVERALL']
    for model in MODELS:
        tc = sum(s['correct_count'] for s in scores[model].values())
        tt = sum(s['total_count'] for s in scores[model].values())
        overall_row.append(f'{tc/tt*100:.1f}%')
    rows.append(overall_row)

    table = ax.table(cellText=rows, colLabels=col_labels, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    # Header style
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold', fontsize=11)

    # Color-code accuracy cells
    for i, row in enumerate(rows):
        for j in range(1, len(col_labels)):
            cell = table[i+1, j]
            val = float(row[j].replace('%', ''))
            # Color gradient
            if val >= 90:
                cell.set_facecolor('#a8e6cf')
            elif val >= 80:
                cell.set_facecolor('#dcedc1')
            elif val >= 70:
                cell.set_facecolor('#ffd3b6')
            elif val >= 60:
                cell.set_facecolor('#ffaaa5')
            else:
                cell.set_facecolor('#ff8b94')

            if i == len(rows) - 1:  # Overall row
                cell.set_text_props(fontweight='bold', fontsize=11)
                cell.set_facecolor('#34495e')
                cell.set_text_props(color='white', fontweight='bold', fontsize=11)

        # Category label column
        cell = table[i+1, 0]
        cell.set_facecolor('#ecf0f1' if i % 2 == 0 else '#ffffff')
        if i == len(rows) - 1:
            cell.set_facecolor('#34495e')
            cell.set_text_props(color='white', fontweight='bold', fontsize=11)

    ax.set_title('Full Accuracy Breakdown by Category & Model',
                 fontsize=14, fontweight='bold', pad=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, '10_accuracy_table.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  -> 10_accuracy_table.png')


if __name__ == '__main__':
    print('Loading data...')
    scores, errors_by_model = load_scores()

    print('Generating plots...')
    plot_1_overall_accuracy(scores)
    plot_2_category_heatmap(scores)
    plot_3_scaling_line(scores)
    plot_4_gemma_vs_qwen32(scores)
    plot_5_challenge_type_breakdown(scores)
    plot_6_error_type_distribution(errors_by_model)
    plot_7_error_scaling(errors_by_model)
    plot_8_summary_table(scores, errors_by_model)
    plot_9_radar_chart(scores)
    plot_10_accuracy_table(scores)

    print(f'\nDone! All plots saved to {OUT_DIR}/')
