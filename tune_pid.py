"""Tune the physical-ODE PID reference and save its per-channel gains."""

import argparse
import json
import os
import tempfile

import plant_equations as O
from ode_regulators import tune_pid as tune_physical_pid

DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'pid_ode.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, default=384)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.candidates < 1:
        parser.error('--candidates must be positive')

    pid = tune_physical_pid(O.BASE_PRODUCT, n_cand=args.candidates, seed=args.seed)
    result = {'product': O.BASE_PRODUCT, 'kp': pid.kp.tolist(), 'ki': pid.ki.tolist(),
              'kd': pid.kd.tolist(), 'candidates': args.candidates, 'seed': args.seed}
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix='pid_ode_', suffix='.tmp', dir=os.path.dirname(output))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        os.replace(temp_path, output)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    print(f"PID по физической модели готов: {O.BASE_PRODUCT}; кандидатов: {args.candidates}", flush=True)
    print('PID_JSON=' + json.dumps(result, ensure_ascii=False), flush=True)
    print(f'Сохранено: {output}', flush=True)


if __name__ == '__main__':
    main()