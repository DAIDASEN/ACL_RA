"""Compare original and stricter B4 using fixed existing cluster labels.

Primary intervals condition on observed within-(country, genre) membership, as
in the original B4. A sensitivity calculation reclassifies shared membership
in each resample, keeping cluster labels fixed. No clustering is rerun.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from analyze_paper2 import (CLUSTERS_CSV, GENRES, MODELS, N_BOOT, OUT_DIR,
                            PLOTS_CSV, SEED, SETTINGS, WORDINGS, holm_adjust,
                            make_boot_counts, summarize_boot)


def classify_clusters(model_counts):
    """Return original and strict IDs; >=4 models have >=1 or >=3 stories."""
    original = {c for c, counts in model_counts.items() if sum(n >= 1 for n in counts.values()) >= 4}
    strict = {c for c, counts in model_counts.items() if sum(n >= 3 for n in counts.values()) >= 4}
    return original, strict


def main():
    plots = list(csv.DictReader(PLOTS_CSV.open(encoding='utf-8')))
    cluster_rows = list(csv.DictReader(CLUSTERS_CSV.open(encoding='utf-8')))
    clusters = {r['story_id']: r['cluster_022'] for r in cluster_rows}
    assert len(plots) == 17270 == len(clusters)
    assert len({r['story_id'] for r in plots}) == len(plots)
    cells = defaultdict(list)
    for r in plots:
        cells[(r['model'], r['country'], r['genre'], r['wording'])].append(r)
    expected = {(m, s, g, w) for m in MODELS for s in SETTINGS for g in GENRES for w in WORDINGS}
    assert set(cells) == expected
    boot_counts = make_boot_counts({k: len(v) for k, v in cells.items()}, N_BOOT, SEED)
    point = {v: {} for v in ('original', 'strict')}
    boot = {v: {} for v in ('original', 'strict')}
    boot_reclassified = {v: {} for v in point}
    detail = []
    for s in SETTINGS:
        by_genre_pt = {v: [] for v in point}
        by_genre_bo = {v: [] for v in point}
        by_genre_reclassified = {v: [] for v in point}
        for g in GENRES:
            keys = [(m, s, g, w) for m in MODELS for w in WORDINGS]
            model_counts = defaultdict(Counter)
            for k in keys:
                for story in cells[k]:
                    model_counts[clusters[story['story_id']]][k[0]] += 1
            original, strict = classify_clusters(model_counts)
            assert strict <= original
            total = sum(len(cells[k]) for k in keys)
            cids = sorted(model_counts, key=int)
            cid_index = {cid: i for i, cid in enumerate(cids)}
            sampled_counts = np.zeros((len(MODELS), N_BOOT, len(cids)), dtype=np.int16)
            for mi, m in enumerate(MODELS):
                for w in WORDINGS:
                    k = (m, s, g, w)
                    for i, story in enumerate(cells[k]):
                        sampled_counts[mi, :, cid_index[clusters[story['story_id']]]] += boot_counts[k][:, i].astype(np.int16)
            counts_all = sampled_counts.sum(axis=0)
            for variant, nmin in [('original', 1), ('strict', 3)]:
                shared_in_draw = (sampled_counts >= nmin).sum(axis=0) >= 4
                by_genre_reclassified[variant].append((counts_all * shared_in_draw).sum(axis=1) / total)
            for cid, counts in sorted(model_counts.items(), key=lambda x: int(x[0])):
                detail.append({'setting': s, 'genre': g, 'cluster_022': cid,
                               **{m: counts[m] for m in MODELS}, 'n_stories': sum(counts.values()),
                               'models_at_least_1': sum(counts[m] >= 1 for m in MODELS),
                               'models_at_least_3': sum(counts[m] >= 3 for m in MODELS),
                               'original_shared': int(cid in original), 'strict_shared': int(cid in strict)})
            for variant, selected in [('original', original), ('strict', strict)]:
                n_selected = 0
                b_selected = np.zeros(N_BOOT)
                for k in keys:
                    flags = np.fromiter((clusters[r['story_id']] in selected for r in cells[k]), dtype=float)
                    n_selected += int(flags.sum())
                    b_selected += boot_counts[k] @ flags
                by_genre_pt[variant].append(n_selected / total)
                by_genre_bo[variant].append(b_selected / total)
        for variant in point:
            point[variant][s] = float(np.mean(by_genre_pt[variant]))
            boot[variant][s] = np.mean(by_genre_bo[variant], axis=0)
            boot_reclassified[variant][s] = np.mean(by_genre_reclassified[variant], axis=0)
    rows = []
    pvals = []
    reclassified_pvals = []
    for s in SETTINGS:
        row = {'setting': s, 'n_stories': sum(len(cells[(m,s,g,w)]) for m in MODELS for g in GENRES for w in WORDINGS)}
        for variant in point:
            v = summarize_boot(point[variant][s], boot[variant][s])
            row.update({f'{variant}_prop': v['est'], f'{variant}_ci_lo': v['ci_lo'], f'{variant}_ci_hi': v['ci_hi']})
            row[f'{variant}_reclassified_prop_boot_mean'] = float(np.mean(boot_reclassified[variant][s]))
            if s != 'NONE':
                d = summarize_boot(point[variant][s] - point[variant]['NONE'], boot[variant][s] - boot[variant]['NONE'])
                pvals.append(d['p_boot'])
                row.update({f'{variant}_diff_vs_NONE': d['est'], f'{variant}_diff_ci_lo': d['ci_lo'],
                            f'{variant}_diff_ci_hi': d['ci_hi'], f'{variant}_diff_p_boot': d['p_boot']})
                rd = boot_reclassified[variant][s] - boot_reclassified[variant]['NONE']
                centered = rd - np.mean(rd)
                row.update({f'{variant}_reclassified_diff_boot_mean': float(np.mean(rd)),
                            f'{variant}_reclassified_diff_p_boot': float((np.count_nonzero(np.abs(centered) >= abs(d['est'])) + 1) / (N_BOOT + 1))})
                reclassified_pvals.append(row[f'{variant}_reclassified_diff_p_boot'])
            else:
                row.update({f'{variant}_diff_vs_NONE': 0.0, f'{variant}_diff_ci_lo': None,
                            f'{variant}_diff_ci_hi': None, f'{variant}_diff_p_boot': None,
                            f'{variant}_reclassified_diff_boot_mean': None, f'{variant}_reclassified_diff_p_boot': None})
        rows.append(row)
    adjusted = iter(holm_adjust(pvals))
    adjusted_reclassified = iter(holm_adjust(reclassified_pvals))
    for row in rows:
        for variant in point:
            row[f'{variant}_diff_p_holm'] = next(adjusted) if row['setting'] != 'NONE' else None
            row[f'{variant}_reclassified_diff_p_holm'] = next(adjusted_reclassified) if row['setting'] != 'NONE' else None
    OUT_DIR.mkdir(exist_ok=True)
    for name, records in [('p2_b4_strict_country_comparison.csv', rows), ('p2_b4_strict_cluster_counts.csv', detail)]:
        with (OUT_DIR / name).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    for r in rows:
        print(r['setting'], f"original={r['original_prop']:.4f}", f"strict={r['strict_prop']:.4f}",
              f"strict_diff={r['strict_diff_vs_NONE']:+.4f}", f"p={r['strict_diff_p_boot']}", f"holm={r['strict_diff_p_holm']}")


if __name__ == '__main__':
    main()
