"""Resumable A3 supervised residual-CNN run; validation only before one-time holdouts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, cast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hw

hw.prepare()

import numpy as np
import torch

import tools.train_stage4_residual_a2 as a2
from config import N_PARAMS, WINDOW
from config_rl import RL
from rl_core_ode import ActorCritic, hybrid_local_gain_scale
from rl_env import _cat_eps
from tools.train_stage4_residual import _slice_episode, evaluate_validation
from tools.stage4_hybrid_stability import analyze_hybrid_stability

A3_ID = 'A3_RESUMABLE_SUPERVISED_RESIDUAL'
A3_SEEDS = (9_200_003, 9_200_004)
A3_TRAIN_NOISE_SEED = 63_300_000
A3_PROTOCOL = os.path.join(ROOT, 'docs', 'PREREGISTRATION_A3.md')
A3_LEDGER = os.path.join(ROOT, 'diagnostics', 'stage4_a3_attempt_ledger.json')
A3_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a3_training_result.json')
A3_HOLDOUT_MARKER = os.path.join(ROOT, 'diagnostics', 'stage4_a3_holdout_opened.json')
A3_HOLDOUT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a3_control_final.json')
A3_CANDIDATE = os.path.join(ROOT, 'controller_rl_a3_candidate.pt')
A3_SOURCE = os.path.join(ROOT, 'tools', 'train_stage4_residual_a3.py')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path):
    absolute = os.path.abspath(path)
    try:
        return os.path.relpath(absolute, ROOT)
    except ValueError:
        return absolute


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f'not JSON serializable: {type(value).__name__}')


def atomic_write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.a3-', suffix='.json.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(_jsonable(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_torch_save(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.a3-', suffix='.pt.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _memory_bytes():
    rss = None
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                            ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                            ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            process_handle = wintypes.HANDLE(ctypes.c_void_p(-1).value)
            get_memory_info = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
            get_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            get_memory_info.restype = wintypes.BOOL
            ok = get_memory_info(process_handle, ctypes.byref(counters), counters.cb)
            if ok:
                return {'rss_bytes': int(counters.WorkingSetSize),
                        'peak_rss_bytes': int(counters.PeakWorkingSetSize), 'source': 'Win32'}
            raise ctypes.WinError(ctypes.get_last_error())
        except (AttributeError, OSError, TypeError):
            pass
    elif sys.platform.startswith('linux'):
        try:
            with open('/proc/self/statm', encoding='ascii') as stream:
                resident_pages = int(stream.read().split()[1])
            rss = resident_pages * int(os.sysconf('SC_PAGE_SIZE'))
        except (OSError, ValueError, IndexError, AttributeError):
            pass
    try:
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform != 'darwin':
            peak *= 1024
        if rss is not None:
            return {'rss_bytes': rss, 'peak_rss_bytes': peak, 'source': 'proc+resource'}
        if os.name != 'nt':
            try:
                import importlib
                import importlib.util
                if importlib.util.find_spec('psutil') is not None:
                    psutil = importlib.import_module('psutil')
                    current_rss = int(psutil.Process(os.getpid()).memory_info().rss)
                    return {'rss_bytes': current_rss, 'peak_rss_bytes': peak, 'source': 'psutil+resource'}
            except (ImportError, AttributeError, OSError):
                pass
        return {'rss_bytes': rss, 'peak_rss_bytes': peak, 'source': 'resource'}
    except (ImportError, AttributeError, OSError):
        try:
            import importlib
            import importlib.util
            if importlib.util.find_spec('psutil') is not None:
                psutil = importlib.import_module('psutil')
                memory = psutil.Process(os.getpid()).memory_info()
                peak = getattr(memory, 'peak_wset', None)
                if peak is not None:
                    return {'rss_bytes': int(memory.rss), 'peak_rss_bytes': int(peak), 'source': 'psutil'}
        except (ImportError, AttributeError, OSError):
            pass
        return {'rss_bytes': rss, 'peak_rss_bytes': None, 'source': 'unavailable'}


def runtime_manifest(device):
    cuda = bool(torch.cuda.is_available())
    return {
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'recorded_at_local': datetime.now().astimezone().isoformat(),
        'python': sys.version,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'numpy': np.__version__,
        'torch': torch.__version__,
        'device': str(device),
        'cuda_available': cuda,
        'cuda_version': torch.version.cuda,
        'cuda_devices': ([torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
                         if cuda else []),
        'memory': _memory_bytes(),
        'gpu_memory': ([{'allocated_bytes': int(torch.cuda.memory_allocated(index)),
                         'reserved_bytes': int(torch.cuda.memory_reserved(index))}
                        for index in range(torch.cuda.device_count())] if cuda else []),
    }


def _require_memory_telemetry(manifest):
    memory = manifest['memory']
    if memory.get('rss_bytes') is None or memory.get('peak_rss_bytes') is None:
        raise RuntimeError(f"process memory telemetry is unavailable: {memory!r}")


def _git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def verify_a3_protocol(expected_commit):
    if not os.path.isfile(A3_PROTOCOL):
        raise FileNotFoundError('A3 preregistration is missing')
    with open(A3_PROTOCOL, encoding='utf-8') as stream:
        protocol = stream.read()
    tag_target = _git('rev-parse', 'prereg-A3')
    head = _git('rev-parse', 'HEAD')
    if expected_commit != tag_target:
        raise RuntimeError('expected commit must match the immutable prereg-A3 tag')
    ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', tag_target, head],
                              cwd=ROOT, check=False)
    if ancestor.returncode != 0:
        raise RuntimeError('current HEAD must descend from the prereg-A3 commit')
    code_commit = _git('rev-parse', f'{tag_target}^')
    if f'**CODE_COMMIT:** {code_commit}' not in protocol:
        raise RuntimeError('A3 preregistration CODE_COMMIT does not match the tagged commit parent')
    if f'**A3_RUNNER_SHA256:** {sha256_file(A3_SOURCE)}' not in protocol:
        raise RuntimeError('A3 runner SHA-256 differs from the frozen preregistration')
    if f'**A2_VALIDATION_SCREEN_SHA256:** {sha256_file(a2.A2_VALIDATION_SCREEN)}' not in protocol:
        raise RuntimeError('frozen A2 validation screen hash differs from the preregistration')
    frozen_files = tuple(dict.fromkeys((
        'tools/train_stage4_residual_a3.py', 'docs/PREREGISTRATION_A3.md',
        *a2.A2_RUNTIME_FILES, *a2.A2_SCREEN_SOURCE_FILES,
        'tools/stage4_hybrid_stability.py', 'tools/linearize_network.py',
        'freq_analysis.py', 'config.py', 'config_rl.py', 'hw.py',
    )))
    source_diff = subprocess.run(['git', 'diff', '--quiet', tag_target, head, '--', *frozen_files],
                                 cwd=ROOT, check=False)
    worktree_diff = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *frozen_files],
                                   cwd=ROOT, check=False)
    staged_diff = subprocess.run(['git', 'diff', '--cached', '--quiet', 'HEAD', '--', *frozen_files],
                                 cwd=ROOT, check=False)
    if any(item.returncode != 0 for item in (source_diff, worktree_diff, staged_diff)):
        raise RuntimeError('frozen A3 runtime/protocol sources changed after prereg-A3')
    allowed_outputs = ('diagnostics/stage4_a3_', 'checkpoints/stage4_a3_', 'controller_rl_a3_')
    status = _git('status', '--porcelain', '--untracked-files=all')
    unexpected = [line for line in status.splitlines()
                  if not line[3:].strip().strip('"').replace('\\', '/').startswith(allowed_outputs)]
    if unexpected:
        raise RuntimeError(f'working tree has non-A3 changes after prereg-A3: {unexpected!r}')
    return {'protocol_sha256': sha256_file(A3_PROTOCOL), 'protocol_commit': tag_target,
            'code_commit': code_commit, 'runner_sha256': sha256_file(A3_SOURCE),
            'validation_screen_sha256': sha256_file(a2.A2_VALIDATION_SCREEN)}


def _load_validation():
    with open(a2.A2_VALIDATION_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    if (screen.get('cnn_weights_loaded') is not False
            or screen.get('cnn_outcomes_evaluated') is not False
            or screen.get('study') != 'A2-only fresh validation PID baseline screen; no CNN/checkpoint loaded'
            or screen.get('evaluation_class') != 'PREREGISTERED_BASELINE_SCREEN'
            or screen.get('replicates_per_profile_scenario') != a2.A2_VALIDATION_REPLICATES):
        raise ValueError('A3 requires the frozen PID-only A2 validation screen')
    episode, groups, baseline, profiles, fingerprints = a2._frozen_validation_groups(screen)
    fingerprints, _ = a2._validation_h2_screen(screen, groups, profiles)
    if len(profiles) != 16 or len(groups) != 64 or len(baseline) != 2 * 16 * 4 * 40:
        raise ValueError('A3 validation screen does not match the frozen 16 x 4 x 40 design')
    if screen.get('splits') != ['validation']:
        raise ValueError('A3 frozen PID screen must contain only the validation split')
    return screen, episode, groups, baseline, profiles, fingerprints


def _smoke_validation(episode, groups, baseline):
    parts, smoke_groups, smoke_baseline = [], [], {}
    offset = 0
    for group in groups:
        index = int(group['start'])
        part = _slice_episode(episode, index, index + 1)
        parts.append(part)
        seed = int(group['seeds'][0])
        smoke_groups.append({**group, 'seeds': [seed], 'start': offset, 'stop': offset + 1})
        for controller in ('pid_shaft_fixed', 'pid_profile_retuned'):
            source = baseline[(group['profile']['name'], group['scenario'], 0, seed, controller)]
            smoke_baseline[(group['profile']['name'], group['scenario'], 0, seed, controller)] = source
        offset += 1
    combined = parts[0]
    for part in parts[1:]:
        combined = _cat_eps(combined, part)
    return combined, smoke_groups, smoke_baseline


def _rng_state():
    return {'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy_global': np.random.get_state()}


def _restore_rng(state):
    torch.set_rng_state(state['torch_cpu'].cpu())
    if torch.cuda.is_available() and state.get('torch_cuda'):
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    np.random.set_state(state['numpy_global'])


def _config_hash():
    payload = {'architecture': a2.ARCHITECTURE, 'hybrid': RL['HYBRID'],
               'imitation_epochs': a2.A2_IMITATION_EPOCHS,
               'imitation_batch': a2.A2_IMITATION_BATCH,
               'imitation_lr': a2.A2_IMITATION_LR,
               'train_noise_seed': A3_TRAIN_NOISE_SEED,
               'validation_screen_sha256': sha256_file(a2.A2_VALIDATION_SCREEN)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=list).encode()).hexdigest()


def _validation_summary(actor, episode, groups, baseline, fixed_gains, seed, device,
                        smoke=False):
    evaluations = evaluate_validation(actor, episode, groups, device)
    h2 = a2._h2_metrics(evaluations, groups, baseline, seed)
    stability = analyze_hybrid_stability(actor, fixed_gains)
    return {
        'h2': h2,
        'stability': stability,
        'combined_validation_pass': bool(h2['H2_pass'] and stability['rho_margin_pass']
                                         and stability['small_gain_pass']),
        'smoke_only': bool(smoke),
        'holdouts_opened': False,
    }


def _device_equivalence(actor, device):
    tolerance = 1e-4
    result: dict[str, Any] = {'cuda_available': bool(torch.cuda.is_available()),
                              'device': str(device), 'compared': False,
                              'max_abs_error': None, 'tolerance': tolerance}
    if not torch.cuda.is_available():
        result['status'] = 'not_available'
        return result
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    try:
        cpu_actor = actor.to('cpu').eval()
        cuda_actor = cpu_actor.to('cuda').eval()
        features_cpu = torch.linspace(-0.5, 0.5, steps=2 * N_PARAMS * WINDOW,
                                      dtype=torch.float32).reshape(2, N_PARAMS, WINDOW)
        with torch.no_grad():
            cpu_output = cpu_actor.actor(features_cpu, torch.zeros((2, 0), dtype=torch.float32))
            gpu_output = cuda_actor.actor(features_cpu.cuda(),
                                          torch.zeros((2, 0), dtype=torch.float32, device='cuda')).cpu()
        error = float((cpu_output - gpu_output).abs().max())
        result.update({'compared': True, 'max_abs_error': error,
                       'status': 'pass' if error <= tolerance else 'fail'})
        if error > tolerance:
            raise RuntimeError(f'CPU/CUDA inference mismatch: max_abs_error={error:g}')
    finally:
        actor.to(device)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
    return result


def _save_resume(path, actor, optimizer, seed, attempt, epoch, history,
                 elapsed_before, protocol, data_hash, validation_summary,
                 best_candidate):
    payload = {
        'format': 'stage4-a3-resume-v1', 'protocol_id': A3_ID,
        'protocol_commit': protocol['protocol_commit'], 'protocol_sha256': protocol['protocol_sha256'],
        'runner_sha256': protocol['runner_sha256'], 'config_hash': _config_hash(),
        'validation_screen_sha256': protocol['validation_screen_sha256'],
        'dataset_sha256': data_hash, 'seed': int(seed), 'attempt': int(attempt),
        'stage': 'supervised_imitation', 'completed_epoch': int(epoch),
        'actor_critic': {key: value.detach().cpu().clone()
                         for key, value in actor.state_dict().items()},
        'optimizer': optimizer.state_dict(), 'rng_state': _rng_state(),
        'history': history, 'elapsed_seconds_before_checkpoint': float(elapsed_before),
        'validation_summary': validation_summary, 'best_validation_candidate': best_candidate,
    }
    atomic_torch_save(path, payload)


def _load_resume(path, actor, optimizer, seed, attempt, protocol, data_hash):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    expected = {
        'format': 'stage4-a3-resume-v1', 'protocol_id': A3_ID,
        'protocol_commit': protocol['protocol_commit'], 'protocol_sha256': protocol['protocol_sha256'],
        'runner_sha256': protocol['runner_sha256'], 'config_hash': _config_hash(),
        'validation_screen_sha256': protocol['validation_screen_sha256'],
        'dataset_sha256': data_hash, 'seed': int(seed), 'attempt': int(attempt),
    }
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError('resume checkpoint provenance/configuration does not match this A3 attempt')
    actor.load_state_dict(checkpoint['actor_critic'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    _restore_rng(checkpoint['rng_state'])
    return checkpoint


def _record_update(report_path, resume_path, actor, optimizer, seed, attempt,
                   epoch, history, elapsed, protocol, data_hash, summary, device,
                   best_candidate):
    _save_resume(resume_path, actor, optimizer, seed, attempt, epoch, history,
                 elapsed, protocol, data_hash, summary, best_candidate)
    atomic_write_json(report_path, {
        'study': A3_ID, 'attempt': attempt, 'seed': seed,
        'stage': 'supervised_imitation', 'completed_epoch': epoch,
        'maximum_epochs': a2.A2_IMITATION_EPOCHS,
        'training_history': history, 'latest_validation_summary': summary,
        'elapsed_seconds': elapsed, 'runtime': runtime_manifest(device),
        'checkpoint_path': _display_path(resume_path),
        'checkpoint_sha256': sha256_file(resume_path),
        'best_validation_candidate': best_candidate,
        'production_checkpoint_changed': False, 'holdouts_opened': False,
    })


def _update_best_candidate(path, actor, validation, seed, attempt, epoch, protocol):
    if not validation['combined_validation_pass']:
        return None
    score = validation['h2'].get('median_gap_closure_S1_S3')
    if score is None or not np.isfinite(float(score)):
        return None
    score = float(score)
    if os.path.isfile(path):
        previous = torch.load(path, map_location='cpu', weights_only=True)
        if (previous.get('protocol_sha256') != protocol['protocol_sha256']
                or previous.get('seed') != seed or previous.get('attempt') != attempt):
            raise ValueError('best-validation checkpoint provenance does not match A3 attempt')
        if score <= float(previous['selection_score']):
            return {'epoch': int(previous['epoch']), 'selection_score': float(previous['selection_score']),
                    'path': _display_path(path), 'sha256': sha256_file(path)}
    atomic_torch_save(path, {
        'format': 'stage4-a3-best-validation-v1',
        'state_dict': {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()},
        'architecture': a2.ARCHITECTURE, 'hybrid': True,
        'protocol_sha256': protocol['protocol_sha256'], 'protocol_commit': protocol['protocol_commit'],
        'config_hash': _config_hash(), 'validation_screen_sha256': protocol['validation_screen_sha256'],
        'seed': int(seed), 'attempt': int(attempt), 'epoch': int(epoch),
        'selection_score': score, 'validation': validation,
    })
    return {'epoch': int(epoch), 'selection_score': score,
            'path': _display_path(path), 'sha256': sha256_file(path)}


def _train_supervised(attempt, seed, device, protocol, validation_data,
                      train_profiles, fixed_gains, output_dir, resume=False,
                      smoke=False, max_epochs=None):
    validation_episode, groups, baseline = validation_data
    start_time = time.perf_counter()
    if smoke:
        train_profiles = train_profiles[:1]
    dataset, targets, dataset_meta = a2._imitation_dataset(
        train_profiles, fixed_gains, A3_TRAIN_NOISE_SEED + (seed - A3_SEEDS[0]), log=print)
    if smoke:
        dataset, targets = dataset[:512], targets[:512]
    data_hash = hashlib.sha256(dataset.tobytes() + targets.tobytes()).hexdigest()
    actor = ActorCritic(a2.ARCHITECTURE, hybrid=True).to(device)
    optimizer = torch.optim.Adam(actor.actor.parameters(), lr=a2.A2_IMITATION_LR)
    resume_path = os.path.join(output_dir, 'latest_resume.pt')
    report_path = os.path.join(output_dir, 'latest_validation_summary.json')
    best_path = os.path.join(output_dir, 'best_validation.pt')
    completed_epoch, history, elapsed_before = 0, [], 0.0
    best_candidate = None
    if resume:
        checkpoint = _load_resume(resume_path, actor, optimizer, seed, attempt, protocol, data_hash)
        completed_epoch = int(checkpoint['completed_epoch'])
        history = list(checkpoint['history'])
        elapsed_before = float(checkpoint['elapsed_seconds_before_checkpoint'])
        best_candidate = checkpoint.get('best_validation_candidate')
        if best_candidate is not None:
            if (not os.path.isfile(best_path)
                    or sha256_file(best_path) != best_candidate.get('sha256')):
                raise ValueError('best-validation checkpoint is missing or has a different hash')
    epoch_limit = (2 if smoke else a2.A2_IMITATION_EPOCHS) if max_epochs is None else int(max_epochs)
    if epoch_limit < 1 or epoch_limit > (2 if smoke else a2.A2_IMITATION_EPOCHS):
        raise ValueError('A3 epoch limit is outside the preregistered stage budget')
    batch_size = min(a2.A2_IMITATION_BATCH, len(dataset))
    x = torch.as_tensor(dataset, dtype=torch.float32, device=device)
    y = torch.as_tensor(targets, dtype=torch.float32, device=device)
    empty = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
    device_check = _device_equivalence(actor, device)
    if resume and completed_epoch:
        _record_update(report_path, resume_path, actor, optimizer, seed, attempt,
                       completed_epoch, history, elapsed_before, protocol, data_hash,
                       history[-1]['validation'], device, best_candidate)
    for epoch in range(completed_epoch + 1, epoch_limit + 1):
        actor.actor.train()
        permutation = torch.randperm(len(x), device=device)
        losses = []
        for start in range(0, len(x), batch_size):
            indices = permutation[start:start + batch_size]
            xb, yb = x[indices], y[indices]
            scale, _, _ = hybrid_local_gain_scale(
                actor.actor, xb, a2.RESIDUAL_LOCAL_GAIN_LIMIT, a2.RESIDUAL_AMPLITUDE_LIMIT)
            local_empty = empty if len(xb) == batch_size else torch.zeros(
                (len(xb), 0), dtype=torch.float32, device=device)
            prediction = a2.RESIDUAL_AMPLITUDE_LIMIT * torch.tanh(actor.actor(xb, local_empty))
            prediction = torch.clamp(prediction * scale[:, None],
                                     -a2.RESIDUAL_AMPLITUDE_LIMIT, a2.RESIDUAL_AMPLITUDE_LIMIT)
            batch_loss = torch.nn.functional.mse_loss(
                (prediction - yb) / 0.02, torch.zeros_like(prediction))
            optimizer.zero_grad(set_to_none=True)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.actor.parameters(), 1.0)
            optimizer.step()
            losses.append(float(batch_loss.detach().cpu()))
        actor.eval()
        epoch_row: dict[str, Any] = {'epoch': epoch, 'supervised_loss': float(np.mean(losses)),
                                     'batch_count': len(losses), 'dataset_size': len(dataset)}
        history.append(epoch_row)
        eval_episode, eval_groups, eval_baseline = validation_data
        if smoke:
            eval_episode, eval_groups, eval_baseline = _smoke_validation(
                validation_episode, groups, baseline)
        validation = _validation_summary(
            actor, eval_episode, eval_groups, eval_baseline, fixed_gains,
            a2.BOOTSTRAP_SEED + seed + epoch * 100, device, smoke=smoke)
        validation['cpu_cuda_equivalence'] = device_check
        epoch_row['validation'] = validation
        if not smoke:
            updated_best = _update_best_candidate(
                best_path, actor, validation, seed, attempt, epoch, protocol)
            if updated_best is not None:
                best_candidate = updated_best
        elapsed = elapsed_before + time.perf_counter() - start_time
        _record_update(report_path, resume_path, actor, optimizer, seed, attempt,
                       epoch, history, elapsed, protocol, data_hash, validation, device,
                       best_candidate)
        print(f'A3 attempt={attempt} epoch={epoch}/{epoch_limit} '
              f'loss={epoch_row["supervised_loss"]:.6f} '
              f'H2={validation["h2"]["H2_pass"]} '
              f'rho={validation["stability"]["rho_margin_pass"]} '
              f'small_gain={validation["stability"]["small_gain_pass"]}')
    final = history[-1]['validation'] if history else None
    if smoke:
        return {'smoke_only': True, 'completed_epochs': completed_epoch + (epoch_limit - completed_epoch),
                'validation': final, 'history': history, 'resume_checkpoint': resume_path,
                'report_path': report_path, 'dataset_meta': dataset_meta}
    selected_epoch = None
    if best_candidate is not None:
        best_checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
        if (best_checkpoint.get('protocol_sha256') != protocol['protocol_sha256']
                or best_checkpoint.get('seed') != seed
                or best_checkpoint.get('attempt') != attempt):
            raise ValueError('best-validation checkpoint provenance does not match the A3 attempt')
        actor.load_state_dict(best_checkpoint['state_dict'], strict=True)
        final = best_checkpoint['validation']
        selected_epoch = int(best_checkpoint['epoch'])
    qualifies = best_candidate is not None
    result: dict[str, Any] = {'smoke_only': False, 'attempt': attempt, 'seed': seed,
                              'completed_epochs': len(history), 'validation_qualified': qualifies,
                              'validation': final, 'selected_epoch': selected_epoch,
                              'best_validation_candidate': best_candidate,
                              'history': history, 'resume_checkpoint': resume_path,
                              'report_path': report_path, 'dataset_meta': dataset_meta,
                              'elapsed_seconds': elapsed_before + time.perf_counter() - start_time,
                              'runtime': runtime_manifest(device)}
    result['cpu_cuda_equivalence'] = device_check
    return result, actor


def _freeze_candidate(actor, attempt_result, protocol):
    if os.path.exists(A3_CANDIDATE):
        existing = torch.load(A3_CANDIDATE, map_location='cpu', weights_only=True)
        expected = (existing.get('protocol_sha256') == protocol['protocol_sha256']
                    and existing.get('seed') == attempt_result['seed']
                    and existing.get('attempt') == attempt_result['attempt']
                    and existing.get('validation', {}).get('combined_validation_pass') is True)
        same_state = expected and all(
            torch.equal(existing['state_dict'][key], value.detach().cpu())
            for key, value in actor.state_dict().items())
        if not same_state:
            raise FileExistsError('existing A3 candidate does not match the resumable validation-qualified run')
        return {'path': _display_path(A3_CANDIDATE), 'sha256': sha256_file(A3_CANDIDATE)}
    atomic_torch_save(A3_CANDIDATE, {
        'state_dict': {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()},
        'architecture': a2.ARCHITECTURE, 'hybrid': True, 'protocol_id': A3_ID,
        'protocol_sha256': protocol['protocol_sha256'],
        'protocol_commit': protocol['protocol_commit'], 'seed': attempt_result['seed'],
        'attempt': attempt_result['attempt'], 'supervised_epochs': attempt_result['completed_epochs'],
        'validation': attempt_result['validation'], 'training_provenance_recorded': True,
        'control_final_opened': False,
    })
    return {'path': _display_path(A3_CANDIDATE), 'sha256': sha256_file(A3_CANDIDATE)}


def _open_holdouts_once(candidate, protocol):
    if os.path.exists(A3_HOLDOUT_REPORT):
        with open(A3_HOLDOUT_REPORT, encoding='utf-8') as stream:
            previous = json.load(stream)
        if (previous.get('candidate', {}).get('sha256') != candidate['sha256']
                or previous.get('protocol_sha256') != protocol['protocol_sha256']
                or previous.get('holdout_open_count') != 1):
            raise FileExistsError('an A3 holdout report already exists for a different candidate')
        return {'path': _display_path(A3_HOLDOUT_REPORT), 'sha256': sha256_file(A3_HOLDOUT_REPORT),
                'recovered_existing_result': True}
    if os.path.exists(A3_HOLDOUT_MARKER):
        raise FileExistsError('A3 holdouts were already opened/attempted; no repeat is allowed')
    checkpoint = torch.load(A3_CANDIDATE, map_location='cpu', weights_only=True)
    if checkpoint.get('protocol_sha256') != protocol['protocol_sha256']:
        raise ValueError('candidate does not belong to the frozen A3 protocol')
    if not checkpoint.get('validation', {}).get('combined_validation_pass'):
        raise ValueError('holdouts require a frozen candidate passing validation and stability')
    marker = {'protocol_id': A3_ID, 'candidate_sha256': candidate['sha256'],
              'opened_at_utc': datetime.now(timezone.utc).isoformat(),
              'note': 'one-time holdout evaluation started; retries prohibited even if interrupted'}
    atomic_write_json(A3_HOLDOUT_MARKER, marker)
    actor = ActorCritic(checkpoint['architecture'], hybrid=True).cpu().float().eval()
    actor.load_state_dict(checkpoint['state_dict'], strict=True)
    evaluation = a2.run_benchmark(
        splits=('control', 'final'), eval_replicates=40, calibration_episodes=1000,
        pid_candidates=128, residual_actor=actor, allow_final=True, allow_control=True)
    result = {'protocol_id': A3_ID, 'protocol_sha256': protocol['protocol_sha256'],
              'candidate': candidate, 'holdout_open_count': 1,
              'control_final_outcomes': evaluation, 'production_checkpoint_changed': False}
    atomic_write_json(A3_HOLDOUT_REPORT, result)
    return {'path': _display_path(A3_HOLDOUT_REPORT), 'sha256': sha256_file(A3_HOLDOUT_REPORT)}


def _load_ledger() -> dict[str, Any]:
    if not os.path.exists(A3_LEDGER):
        return {'protocol_id': A3_ID, 'maximum_attempts': 2, 'attempts': []}
    with open(A3_LEDGER, encoding='utf-8') as stream:
        ledger = json.load(stream)
    if ledger.get('protocol_id') != A3_ID or ledger.get('maximum_attempts') != 2:
        raise ValueError('A3 attempt ledger is incompatible; refusing to reset budget')
    return ledger


def run_attempt(attempt, expected_commit, resume=False):
    protocol = verify_a3_protocol(expected_commit)
    if attempt not in (1, 2):
        raise ValueError('A3 has at most two attempts')
    ledger: dict[str, Any] = _load_ledger()
    attempt_rows: list[dict[str, Any]] = ledger['attempts']
    rows: dict[int, dict[str, Any]] = {int(row['attempt']): row for row in attempt_rows}
    if attempt == 2:
        if 1 not in rows or rows[1].get('status') != 'TECHNICAL_FAILURE':
            raise RuntimeError('attempt 2 is allowed only after a technical failure of attempt 1')
        if os.path.isfile(os.path.join(ROOT, 'checkpoints', 'stage4_a3_attempt1', 'latest_resume.pt')):
            raise RuntimeError('resume attempt 1 before consuming the second A3 attempt')
        if os.path.exists(A3_HOLDOUT_MARKER):
            raise RuntimeError('holdouts were already opened; no additional A3 attempt is permitted')
    if attempt == 1 and 1 in rows and not resume:
        raise RuntimeError('attempt 1 already exists; use --resume to continue its saved state')
    if attempt in rows and rows[attempt].get('status') in ('H2_NOT_PASSED', 'VALIDATION_PASSED'):
        raise RuntimeError('this A3 attempt already has a valid scientific outcome')
    seed = A3_SEEDS[attempt - 1]
    output_dir = os.path.join(ROOT, 'checkpoints', f'stage4_a3_attempt{attempt}')
    resume_path = os.path.join(output_dir, 'latest_resume.pt')
    if resume and not os.path.isfile(resume_path):
        raise FileNotFoundError('no A3 resume checkpoint exists for this attempt')
    if not resume and os.path.exists(output_dir):
        raise FileExistsError('refusing to overwrite an existing A3 attempt directory')
    os.makedirs(output_dir, exist_ok=True)
    row = rows.get(attempt, {'attempt': attempt, 'seed': seed, 'started_at_utc':
                             datetime.now(timezone.utc).isoformat(), 'resumes': 0})
    preflight_runtime = runtime_manifest(torch.device(hw.pick_device()))
    _require_memory_telemetry(preflight_runtime)
    row.update({'status': 'RUNNING', 'resume_requested': bool(resume),
                'device_preflight': preflight_runtime})
    if resume:
        row['resumes'] = int(row.get('resumes', 0)) + 1
    if attempt not in rows:
        ledger['attempts'].append(row)
    atomic_write_json(A3_LEDGER, ledger)
    start = time.perf_counter()
    try:
        a2._configure_a2()
        hw.configure_torch_threads()
        device = torch.device(hw.pick_device())
        screen, episode, groups, baseline, profiles, fingerprints = _load_validation()
        train_profiles = list(a2.stage4_profile_registry()['train'].values())
        if len(train_profiles) != 8 or any(item['split'] != 'train' for item in train_profiles):
            raise ValueError('A3 training input differs from the frozen eight-profile train split')
        fixed_gains, _ = a2._load_base_pid()
        torch.manual_seed(seed)
        np.random.seed(seed)
        result, actor = cast(tuple[dict[str, Any], ActorCritic], _train_supervised(
            attempt, seed, device, protocol, (episode, groups, baseline),
            train_profiles, fixed_gains, output_dir, resume=resume))
        candidate, holdout = None, None
        if result['validation_qualified']:
            candidate = _freeze_candidate(actor, result, protocol)
            holdout = _open_holdouts_once(candidate, protocol)
            status = 'VALIDATION_PASSED'
        else:
            status = ('H2_NOT_PASSED' if not result['validation']['h2']['H2_pass']
                      else 'STABILITY_NOT_PASSED')
        row.update({'status': status, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                    'elapsed_seconds': result['elapsed_seconds'], 'result': result,
                    'candidate': candidate, 'holdout_result': holdout,
                    'control_final_opened': holdout is not None,
                    'production_checkpoint_changed': False})
        ledger['attempts'] = [row if int(item['attempt']) == attempt else item
                              for item in ledger['attempts']]
        atomic_write_json(A3_LEDGER, ledger)
        report = {'study': A3_ID, 'protocol': protocol, 'preregistration_status':
                  'authored before A3; supervisor confirmation pending',
                  'a1_status': 'valid H2-negative result',
                  'a2_status': 'technical failures; H2 not evaluated',
                  'a3_status': status, 'attempt': row,
                  'validation_profile_fingerprints': fingerprints,
                  'validation_profile_count': len(profiles),
                  'validation_replicates_per_profile_scenario': a2.A2_VALIDATION_REPLICATES,
                  'control_final_opened': holdout is not None,
                  'production_checkpoint_changed': False}
        atomic_write_json(A3_REPORT, report)
        return report
    except BaseException as error:
        row.update({'status': 'TECHNICAL_FAILURE', 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                    'elapsed_seconds': time.perf_counter() - start,
                    'failure': {'type': type(error).__name__, 'message': str(error),
                                'traceback': traceback.format_exc(),
                                'runtime': runtime_manifest(torch.device(hw.pick_device())),
                                'resume_checkpoint_exists': os.path.isfile(resume_path)},
                    'control_final_opened': os.path.exists(A3_HOLDOUT_MARKER),
                    'production_checkpoint_changed': False})
        ledger['attempts'] = [row if int(item['attempt']) == attempt else item
                              for item in ledger['attempts']]
        atomic_write_json(A3_LEDGER, ledger)
        atomic_write_json(A3_REPORT, {'study': A3_ID, 'protocol': protocol,
                                     'a1_status': 'valid H2-negative result',
                                     'a2_status': 'technical failures; H2 not evaluated',
                                     'a3_status': 'TECHNICAL_FAILURE; H2 not evaluated',
                                     'attempt': row, 'production_checkpoint_changed': False})
        raise


def run_smoke(expected_commit):
    protocol = verify_a3_protocol(expected_commit)
    a2._configure_a2()
    hw.configure_torch_threads()
    device = torch.device(hw.pick_device())
    screen, episode, groups, baseline, profiles, fingerprints = _load_validation()
    train_profiles = list(a2.stage4_profile_registry()['train'].values())
    fixed_gains, _ = a2._load_base_pid()
    smoke_dir = os.path.join(ROOT, 'checkpoints', 'stage4_a3_smoke')
    path = os.path.join(ROOT, 'diagnostics', 'stage4_a3_smoke.json')
    if os.path.exists(smoke_dir) or os.path.exists(path):
        raise FileExistsError('A3 smoke artifact exists; refusing to overwrite')
    os.makedirs(smoke_dir)
    seed = A3_SEEDS[0]
    torch.manual_seed(seed)
    np.random.seed(seed)
    validation = _smoke_validation(episode, groups, baseline)
    first = cast(dict[str, Any], _train_supervised(
        1, seed, device, protocol, validation, train_profiles, fixed_gains,
        smoke_dir, smoke=True, max_epochs=1))
    result = cast(dict[str, Any], _train_supervised(
        1, seed, device, protocol, validation, train_profiles, fixed_gains,
        smoke_dir, resume=True, smoke=True, max_epochs=2))
    report = {'study': f'{A3_ID}_SMOKE', 'smoke_only': True,
              'scientific_attempt_budget_consumed': False,
              'updates_completed': result['completed_epochs'],
              'resume_verified': bool(result['completed_epochs'] == 2
                                      and len(result['history']) == 2
                                      and os.path.exists(first['resume_checkpoint'])),
              'resume_checkpoint_sha256': sha256_file(result['resume_checkpoint']),
              'validation_summary': result['validation'],
              'runtime': runtime_manifest(device), 'validation_profiles': len(profiles),
              'validation_groups': len(validation[1]), 'profile_fingerprints': fingerprints,
              'control_final_opened': False, 'production_checkpoint_changed': False}
    atomic_write_json(path, report)
    return report


def preflight(expected_commit):
    protocol = verify_a3_protocol(expected_commit)
    a2._configure_a2()
    screen, episode, groups, baseline, profiles, fingerprints = _load_validation()
    device = torch.device(hw.pick_device())
    runtime = runtime_manifest(device)
    _require_memory_telemetry(runtime)
    return {'study': A3_ID, 'training_started': False,
            'validation_profiles': len(profiles), 'validation_groups': len(groups),
            'validation_episodes': int(episode['D'].shape[0]),
            'baseline_records': len(baseline), 'validation_fingerprints': fingerprints,
            'runtime': runtime, 'protocol': protocol,
            'cnn_weights_loaded': False, 'control_final_opened': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-commit', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--attempt', type=int, choices=(1, 2))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.resume and args.attempt is None:
        parser.error('--resume requires --attempt')
    if args.preflight:
        print(json.dumps(preflight(args.expected_commit), ensure_ascii=False, indent=2))
        return 0
    if args.smoke:
        report = run_smoke(args.expected_commit)
        print(f"smoke_updates={report['updates_completed']}; "
              f"validation_groups={report['validation_groups']}; control=False; final=False")
        return 0
    report = run_attempt(args.attempt, args.expected_commit, resume=args.resume)
    print(f"A3 status={report['a3_status']}; control_final={report['control_final_opened']}; "
          'production_checkpoint_changed=False')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())