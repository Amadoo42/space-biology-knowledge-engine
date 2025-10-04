# llm/ingest.py
import csv, json, sys
from pathlib import Path

IN = Path('../data/papers.csv')   # ask backend for CSV or paste into data/
OUT = Path('../data/papers_raw.json')

def load_csv(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows

if __name__ == '__main__':
    rows = load_csv(IN)
    print(f'Loaded {len(rows)} rows')
    OUT.write_text(json.dumps(rows, indent=2))
    print('Wrote', OUT)
