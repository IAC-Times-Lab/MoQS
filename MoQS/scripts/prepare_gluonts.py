"""Download the GluonTS datasets of the ProbTS short-term protocol and convert them for run.py --split gluonts.

    pip install gluonts            # on a machine with internet access
    python scripts/prepare_gluonts.py --out-dir dataset/gluonts
    python scripts/prepare_gluonts.py --names electricity_nips solar_nips --out-dir dataset/gluonts

For every dataset <name> this writes
    <out-dir>/<name>.csv          date column + one column per series (v0 ... v{N-1}), the full series
    <out-dir>/<name>.csv.split.json
        train_end          length of the GluonTS training range (rows [0, train_end) are training data)
        test_origins       forecast origins of the GluonTS rolling test windows (one per test date)
        prediction_length  horizon of the dataset (24 for the hourly sets, 30 for exchange_rate_nips)
        freq, n_series, rows, source
run.py --split gluonts reads the JSON: training windows lie in the training range, validation uses its last
windows, and the test set is exactly the rolling test windows of GluonTS, as in ProbTS / TimeGrad.

The multivariate datasets are aligned series (same start, same length); the script checks this, checks that
every test entry extends the matching training series, and stops with an error otherwise.
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_NAMES = ('electricity_nips', 'solar_nips', 'traffic_nips', 'exchange_rate_nips')


def _key(entry):
    if entry.get('item_id') is not None:
        return ('item', str(entry['item_id']))
    cat = entry.get('feat_static_cat')
    if cat is not None:
        return ('cat', tuple(int(c) for c in np.asarray(cat).ravel()))
    return None


def build_wide(train, test, prediction_length):
    """train, test: lists of dicts with 'target' (1-d array), 'start' and optionally 'item_id' / 'feat_static_cat'.

    Returns (values [T, N] float array, start, train_end, test_origins)."""
    if not train or not test:
        raise ValueError('empty train or test set')
    starts = {str(e['start']) for e in train} | {str(e['start']) for e in test}
    if len(starts) != 1:
        raise ValueError(f'series do not share one start: {sorted(starts)[:3]} ...')
    lengths = {len(e['target']) for e in train}
    if len(lengths) != 1:
        raise ValueError(f'training series have different lengths: {sorted(lengths)[:5]}')
    train_end, n = lengths.pop(), len(train)
    groups = OrderedDict()
    for e in test:
        groups.setdefault(len(e['target']), []).append(e)
    for length, entries in groups.items():
        if len(entries) != n:
            raise ValueError(f'test date with length {length} has {len(entries)} series, expected {n}')
    keys_train = [_key(e) for e in train]
    use_keys = None not in keys_train and len(set(keys_train)) == n

    def aligned(entries):
        """entries of one test date in the order of the training series (by item key when available)."""
        keys = [_key(e) for e in entries]
        if use_keys and None not in keys and set(keys) == set(keys_train):
            by_key = dict(zip(keys, entries))
            entries = [by_key[k] for k in keys_train]
        return np.stack([np.asarray(e['target'], dtype=np.float64) for e in entries], axis=1)

    values = aligned(groups[max(groups)])                                                        # [T, N]
    train_values = np.stack([np.asarray(e['target'], dtype=np.float64) for e in train], axis=1)
    if not np.allclose(values[:train_end], train_values, equal_nan=True):
        raise ValueError('test series do not extend the training series in the same order')
    for length, entries in groups.items():
        if not np.allclose(values[:length], aligned(entries), equal_nan=True):
            raise ValueError(f'test date with length {length} is not a prefix of the full series')
    origins = sorted(length - prediction_length for length in groups)
    if min(origins) < train_end:
        raise ValueError(f'test origins {origins} start inside the training range ({train_end})')
    return values, next(iter(starts)), train_end, origins


def write(name, values, start, freq, train_end, origins, prediction_length, out_dir, fillna='none'):
    df = pd.DataFrame(values, columns=[f'v{i}' for i in range(values.shape[1])])
    if df.isna().to_numpy().any():
        if fillna == 'none':
            raise ValueError(f'{name}: missing values; rerun with --fillna zero or --fillna ffill')
        df = df.fillna(0.) if fillna == 'zero' else df.ffill().fillna(0.)
    try:
        period = pd.Period(start, freq=freq)
    except (ValueError, TypeError):                      # e.g. 'H' -> 'h' on recent pandas
        period = pd.Period(start, freq=str(freq).lower())
    df.insert(0, 'date', pd.period_range(period, periods=len(df), freq=period.freq).to_timestamp())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f'{name}.csv'
    df.to_csv(csv_path, index=False)
    meta = {'source': f'gluonts:{name}', 'train_end': int(train_end), 'test_origins': [int(t) for t in origins],
            'prediction_length': int(prediction_length), 'freq': str(freq), 'n_series': int(values.shape[1]),
            'rows': int(len(df))}
    Path(str(csv_path) + '.split.json').write_text(json.dumps(meta, indent=2))
    return csv_path, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--names', nargs='+', default=list(DEFAULT_NAMES))
    p.add_argument('--out-dir', default='dataset/gluonts')
    p.add_argument('--gluonts-path', default='', help='GluonTS dataset cache (default: GluonTS default, ~/.gluonts/datasets)')
    p.add_argument('--fillna', choices=['none', 'zero', 'ffill'], default='none')
    a = p.parse_args()
    from gluonts.dataset.repository import get_dataset       # imported here so the helpers above need no gluonts
    for name in a.names:
        ds = get_dataset(name, path=Path(a.gluonts_path)) if a.gluonts_path else get_dataset(name)
        H = int(ds.metadata.prediction_length)
        freq = ds.metadata.freq
        values, start, train_end, origins = build_wide(list(ds.train), list(ds.test), H)
        csv_path, meta = write(name, values, start, freq, train_end, origins, H, a.out_dir, a.fillna)
        print(f'{name}: {meta["rows"]} rows x {meta["n_series"]} series, freq {freq}, training range {train_end}, '
              f'{len(origins)} test windows of {H} steps -> {csv_path}')


if __name__ == '__main__':
    main()
