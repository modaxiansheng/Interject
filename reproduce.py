"""Verify the released observations and regenerate the numerical manuscript tables on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def verified_copy(destination: Path) -> None:
    """Use an empty directory, compare all members with the browsable Git tree."""
    src = ROOT / 'analysis'
    with ZipFile(ROOT / 'docs' / 'analysis.zip') as z:
        files = z.namelist()
        manifest = z.read('SHA256SUMS')
        if manifest != (src / 'SHA256SUMS').read_bytes():
            raise RuntimeError('The analysis zip and source tree have different manifests')
        hashes = {k: h for h, k in (v.split('  ', 1) for v in manifest.decode().splitlines())}
        if len(files) != len(set(files)) or set(files) != set(hashes) | {'SHA256SUMS'}:
            raise RuntimeError('Missing, duplicate or unlisted analysis file')
        for key in files:
            p = Path(key)
            if p.is_absolute() or '..' in p.parts or '\\' in key:
                raise RuntimeError(f'Unexpected archive member {key!r}')
            data = z.read(key)
            if data != (src / p).read_bytes():
                raise RuntimeError(f'Archive and source differ for {key}')
            if key != 'SHA256SUMS' and hashlib.sha256(data).hexdigest() != hashes[key]:
                raise RuntimeError(f'Invalid analysis checksum for {key}')
            out = destination / p
            out.parent.mkdir(exist_ok=True, parents=True)
            out.write_bytes(data)
    print(f'Verified {len(hashes)} analysis files against the archive and SHA-256 manifest.', flush=True)


def emit(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f'{path} already exists with different contents. Choose --out NEW_PATH.')
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('xb') as f:
            f.write(data)
    print(f'Wrote or verified {path}')


def main() -> None:
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit('Use Python 3.10 or newer without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--query-only', action='store_true',
                      help='validate 2,000 triplets and the timing comparison using the standard library')
    mode.add_argument('--from-run', type=Path, metavar='INPUT.json',
                      help='estimate the effect on a NEW, complete 600-unit simulation export')
    parser.add_argument('--out', type=Path, help='write a report to this unused path')
    args = parser.parse_args()
    if args.query_only and args.out:
        parser.error('--query-only prints a check and does not write a report')
    if not args.query_only:
        try:
            import numpy
            import scipy
        except ImportError as ex:
            raise SystemExit('Install the CPU dependencies with python3 -m pip install -r requirements/analysis.txt') from ex
        print(f'Python {sys.version.split()[0]}, NumPy {numpy.__version__}, SciPy {scipy.__version__}', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    run = lambda p: subprocess.run([sys.executable, '-B', str(p)], cwd=p.parent, env=env, check=True)
    with tempfile.TemporaryDirectory(prefix='interject_analysis_') as tmp:
        stage = Path(tmp)
        verified_copy(stage)
        if args.from_run:
            src = args.from_run.read_bytes()
            if len(json.loads(src)['starts']) != 2000:
                raise SystemExit('The full comparison needs 2,000 starts. A one-block pilot tests the runner only.')
            (stage / 'evidence' / 'independent_bins.json').write_bytes(src)
            # Keep the local signal.py estimator out of the standard library import path.
            subprocess.run([sys.executable, '-I', '-B', str(stage / 'control' / 'independent.py')],
                           cwd=stage, env=env, check=True)
            result = (stage / 'evidence' / 'independent_results.json').read_bytes()
            print('New run, Reserve minus First-three:', json.loads(result)['all']['reserve_minus_first'])
            emit(args.out or Path('runs/independent_results.json'), result)
            return
        run(ROOT / 'tests' / 'test_query_schedule.py')
        run(ROOT / 'robotwin' / 'query_timing' / 'verify.py')
        if args.query_only:
            return
        run(stage / 'reproduce.py')
        results = (stage / 'RESULTS.md').read_bytes()
        if results != (ROOT / 'results' / 'NUMBERS.md').read_bytes():
            raise RuntimeError('The regenerated tables differ from results/NUMBERS.md')
        emit(args.out or Path('runs/RESULTS.md'), results)
        print('All numerical checks passed. The regenerated tables match results/NUMBERS.md.')


if __name__ == '__main__':
    main()
