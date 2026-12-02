"""Canonical story-sampling CLI; preserves the frozen collector source hashes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/sampling/src'))

if __name__ == '__main__':
    from run_sampling import main
    if not any(a == '--env-file' or a.startswith('--env-file=') for a in sys.argv):
        sys.argv.extend(['--env-file', str(ROOT / '.env')])
    if not any(a == '--results-dir' or a.startswith('--results-dir=') for a in sys.argv):
        sys.argv.extend(['--results-dir', str(ROOT / 'sampling_results')])
    main()
