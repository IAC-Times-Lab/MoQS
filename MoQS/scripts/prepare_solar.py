"""Convert the Solar-Energy file of LSTNet / Time-Series-Library (solar_AL.txt) into the CSV format of run.py.

    python scripts/prepare_solar.py <path>/solar_AL.txt --out dataset/solar/solar.csv

solar_AL.txt has no header and no time column: one row per 10 minutes, one comma-separated column per PV
plant (137 plants of Alabama, year 2006).  The output adds a `date` column (default start 2006-01-01 00:00,
10-minute steps) and names the plants S0 ... S136.  The values are copied unchanged.  The long-term
preset `solar` of scripts/lib.sh (context 96, horizons 96/192/336/720, chronological 7:1:2 split)
reads the output.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def convert(src, out, start='2006-01-01 00:00', freq='10min', expected_columns=137):
    raw = pd.read_csv(src, header=None)
    values = raw.to_numpy(dtype=np.float32)
    if expected_columns and values.shape[1] != expected_columns:
        raise ValueError(f'{src}: expected {expected_columns} plants, found {values.shape[1]} columns '
                         '(pass --expected-columns 0 to accept any number)')
    if not np.isfinite(values).all():
        raise ValueError(f'{src}: NaN or Inf values')
    df = pd.DataFrame(values, columns=[f'S{i}' for i in range(values.shape[1])])
    df.insert(0, 'date', pd.date_range(start, periods=len(df), freq=freq))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src', help='solar_AL.txt (or the .txt extracted from solar_AL.txt.gz)')
    p.add_argument('--out', default='dataset/solar/solar.csv')
    p.add_argument('--start', default='2006-01-01 00:00')
    p.add_argument('--freq', default='10min')
    p.add_argument('--expected-columns', type=int, default=137)
    a = p.parse_args()
    df = convert(a.src, a.out, a.start, a.freq, a.expected_columns)
    print(f'written {a.out}: {len(df)} rows x {df.shape[1] - 1} plants, {df["date"].iloc[0]} .. {df["date"].iloc[-1]}')


if __name__ == '__main__':
    main()
