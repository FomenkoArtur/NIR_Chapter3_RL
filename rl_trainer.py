"""
rl_trainer.py - обучение RL-регулятора (PPO) и сравнительный отчёт. Единственная реализация обучения: её вызывают
кнопка «Обучить регулятор» (gui/workers.py), main.py и этот файл из командной строки.
Режим вычислений (устройство, потоки, число сред) - из hw.py / tuned/hw_train.json (его делает bench_train.py).

Запуск:  python rl_trainer.py                    обучить (seed 42), сохранить controller_rl.pt, отчёт
         python rl_trainer.py --seeds 42,43,44   обучить по каждому seed, в отчёте среднее ± разброс
         python rl_trainer.py --eval             только отчёт по controller_rl.pt (или tuned/controller_rl.pt из Colab)
         python rl_trainer.py --iters 100        другое число итераций PPO
         python rl_trainer.py --resume controller_rl_imit.pt --iters 30 --checkpoint controller_rl_finetune_ckpt.pt --output controller_rl_finetune.pt
"""

import hw

hw.prepare()                                                    # до import torch: потоки, закрепление, режим процесса

import argparse
import os
import time

import numpy as np
import torch

from config import SEED
from config_rl import RL, RL_ARCH, RL_TRAIN
import rl_core as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(HERE, 'controller_rl.pt')               # веса RL-регулятора
CKPT_FILE = os.path.join(HERE, 'controller_rl_ckpt.pt')         # лучшие веса на текущий момент (страховка от обрыва)
COLAB_FILE = os.path.join(HERE, 'tuned', 'controller_rl.pt')    # внешний checkpoint, экспортированный из Colab
MODEL_SCHEMA = 'physical-ode-v2'


def get_device():
    return torch.device(hw.pick_device())                       # cpu / cuda:N / xpu:N по hw_train.json и NIR_DEVICE


def _acceptance_report(ac, seed=11):
    """Run S1-S4 gates on nominal and in-envelope transfer-validation profiles."""
    from types import SimpleNamespace

    import closed_loop as CL
    import freq_analysis as FA
    import ode_scenarios as Sc
    import plant_equations as O
    from config import N_PARAMS, T_TOTAL
    from tools.scalability_profiles import (VALIDATION_PROFILE_NAME,
                                            transfer_validation_profile)
    from tools.validate_graphs import frequency_report, gate, linearize_controller, metrics

    cpu_actor = R.ActorCritic(ac.hp)
    cpu_actor.load_state_dict({key: value.detach().cpu() for key, value in ac.state_dict().items()})
    cpu_actor.eval()
    regulator = R.RLRegulator(cpu_actor)
    noise = np.random.RandomState(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    scenarios = {}
    failures = 0
    ratios = []
    excess = 0.0
    profiles = {'nominal': O.product_params(O.BASE_PRODUCT, 1),
                VALIDATION_PROFILE_NAME: transfer_validation_profile()}
    for profile_name, params in profiles.items():
        scenarios[profile_name] = {}
        for name in ('S1', 'S2', 'S3', 'S4'):
            disturbance = Sc.scenario(name, 1.0)
            env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise.copy(), regulator, P=params)
            result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
            report = metrics(result, disturbance, 'shaft', P=params)
            checks = gate(name, report)
            scenarios[profile_name][name] = {
                key: value for key, value in report.items() if key != 'respond'}
            for _, value, limit, passed in checks:
                ratio = value / limit if limit > 0 else (0.0 if value == 0 else float('inf'))
                ratios.append(ratio)
                failures += not passed
                excess += max(ratio - 1.0, 0.0)

    fir_active, fir_point, _, _, u_prev_active, u_prev_point = linearize_controller(cpu_actor)
    frequency = {}
    for branch, fir, u_prev_jac in (
            ('point', fir_point, u_prev_point), ('active', fir_active, u_prev_active)):
        rows, passed = frequency_report(['shaft'], fir, u_prev_jac=u_prev_jac)
        rank = {'stable': 0, 'marginal': 1, 'unstable': 2}
        worst = max(rows, key=lambda row: (rank[row['stability']], row['radius']))
        frequency[branch] = {
            'radius': worst['radius'], 'neutral_radius': worst['neutral_radius'],
            'stability': worst['stability'], 'tick': worst['tick'], 'passed': passed,
        }
        failures += not passed
        for row in rows:
            ratios.append(row['radius'] / (1.0 - FA.STABILITY_MARGIN))
            if row['internal_stability'] == 'unstable':
                ratios.append(row['internal_radius'])
            excess += max(row['radius'] - row['neutral_radius'], 0.0)
    return {
        'passed': failures == 0,
        'failures': int(failures),
        'worst_ratio': max(ratios, default=0.0),
        'excess': excess,
        'scenarios': scenarios['nominal'],
        'profile_scenarios': scenarios,
        'frequency': frequency,
    }


def train_rl(arch=None, train_hp=None, seed=SEED, iters=None, log=print, on_iter=None, should_stop=None,
             validate=True, initial_state=None, checkpoint_path=None):
    """
    Имитация ПИД (если включена) + PPO. Возвращает ActorCritic на CPU в режиме eval или None, если остановлено до 1-й итерации.
    initial_state - state_dict готового актора; при resume имитация пропускается;
    checkpoint_path - сохранять лучшие веса после каждой проверки, не затрагивая основной checkpoint;
    on_iter(it, stats) - после каждой итерации (stats: ret, kl и val_J, если в эту итерацию считалась проверка);
    should_stop() - опрашивается перед итерацией; validate - раз в EVAL_EVERY итераций оценивать J на фиксированной
    выборке и S1-S4/устойчивость; в конце вернуть кандидата с лучшими acceptance gates, затем J.
    """
    arch, train_hp = dict(arch or RL_ARCH), dict(train_hp or RL_TRAIN)
    iters = RL['PPO']['ITERS'] if iters is None else int(iters)  # --iters 0: только имитация
    dev = get_device()
    envs = hw.envs_for(dev.type)                                # число сред под это железо (bench_train.py)
    if envs:
        RL['PPO']['N_ENVS'][dev.type] = envs
    if dev.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    np.random.seed(seed)
    agent = R.PPO(arch, train_hp, dev, seed, log=log)
    if initial_state is not None:
        agent.ac.load_state_dict(initial_state)
    log(f"RL: {hw.describe()}; сред {agent.n_env}, архитектура {arch}")
    suite = R.to_device(R.suite_val(), dev) if validate else None  # номинал + DR с шумом до x1.5
    if initial_state is None and RL['IMIT']['ENABLED']:
        log("Предобучение имитацией ПИД-эталона...")
        agent.pretrain_imitation()
    every = int(RL['SEARCH']['EVAL_EVERY'])
    best_j, best_rank, best_state, best_acceptance = float('inf'), None, None, None
    done, t0 = 0, time.perf_counter()
    if suite is not None and (initial_state is not None or RL['IMIT']['ENABLED']):
        best_j = R.rl_evaluate(R.RLPolicy(agent.ac, RL['FEAT']), suite, dev)['J']
        best_acceptance = _acceptance_report(agent.ac)
        best_rank = (best_acceptance['failures'], best_acceptance['worst_ratio'],
                     best_acceptance['excess'], best_j)
        best_state = {k: v.detach().clone() for k, v in agent.ac.state_dict().items()}
        label = 'Начальный checkpoint' if initial_state is not None else 'После имитации'
        log(f"{label}: J = {best_j:.3f}; acceptance = "
            f"{'PASS' if best_acceptance['passed'] else 'FAIL'}, "
            f"нарушений {best_acceptance['failures']}, "
            f"худшее отношение к порогу {best_acceptance['worst_ratio']:.3f}")

    def save_best_checkpoint():
        if checkpoint_path is not None and best_state is not None:
            torch.save({'schema': MODEL_SCHEMA, 'arch': agent.ac.hp, 'feat': RL['FEAT'],
                        'ref_mode': RL['REF']['MODE'], 'state_dict': best_state}, checkpoint_path)

    save_best_checkpoint()
    for it in range(1, iters + 1):
        if should_stop is not None and should_stop():
            log("Обучение остановлено пользователем.")
            break
        st = agent.iterate()
        done = it
        if suite is not None and (it == 1 or it % every == 0 or it == iters):
            j = R.rl_evaluate(R.RLPolicy(agent.ac, RL['FEAT']), suite, dev)['J']
            st['val_J'] = j
            acceptance = _acceptance_report(agent.ac)
            rank = (acceptance['failures'], acceptance['worst_ratio'],
                    acceptance['excess'], j)
            st['acceptance_failures'] = acceptance['failures']
            if best_rank is None or rank < best_rank:
                best_j, best_rank = j, rank
                best_acceptance = acceptance
                best_state = {k: v.detach().clone() for k, v in agent.ac.state_dict().items()}
            log(f"  проверка: итерация {it}, J = {j:.3f}, лучший J = {best_j:.3f}; "
                f"acceptance = {'PASS' if acceptance['passed'] else 'FAIL'} "
                f"({acceptance['failures']} нарушений, max/limit="
                f"{acceptance['worst_ratio']:.3f}), лучший max/limit="
                f"{best_acceptance['worst_ratio']:.3f}")
            save_best_checkpoint()
            if best_state is not None and it % 50 == 0 and checkpoint_path is None:
                torch.save({'schema': MODEL_SCHEMA, 'arch': agent.ac.hp, 'feat': RL['FEAT'],
                            'ref_mode': RL['REF']['MODE'], 'state_dict': best_state}, CKPT_FILE)
        if on_iter is not None:
            on_iter(it, st)
        if it == 1 or it % 10 == 0:
            log(f"  итерация {it}: доход {st['ret']:.3f}, KL {st['kl']:.4f}, "
                f"{(time.perf_counter() - t0) / it:.1f} с/итерация")
    if done == 0 and best_state is None:
        return agent.ac.cpu().eval() if initial_state is not None else None
    if best_state is not None:
        agent.ac.load_state_dict(best_state)
        agent.ac.acceptance_report = best_acceptance
        log(f"Выбран checkpoint по точной приёмке S1-S4 и устойчивости: "
            f"{'PASS' if best_acceptance['passed'] else 'FAIL'}, "
            f"нарушений {best_acceptance['failures']}, J = {best_j:.3f}")
    return agent.ac.cpu().eval()


def save(ac, path=None):
    """Сохранить веса вместе с описанием входа/выхода (загрузка не зависит от текущего config_rl)."""
    path = str(path or OUT_FILE)
    torch.save({'schema': MODEL_SCHEMA, 'arch': ac.hp, 'feat': RL['FEAT'],
                'ref_mode': RL['REF']['MODE'],
                'state_dict': ac.state_dict()}, path)
    return path


def load(path=None):
    """Загрузить RL-регулятор: controller_rl.pt, иначе tuned/controller_rl.pt из Colab. -> (feat, ActorCritic)."""
    path = str(path or (OUT_FILE if os.path.exists(OUT_FILE) else COLAB_FILE))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Нет весов RL-регулятора: ни {OUT_FILE}, ни {COLAB_FILE}. "
                                f"Сначала обучите регулятор (кнопка в GUI или python rl_trainer.py)")
    ck = torch.load(path, map_location='cpu', weights_only=False)                   # обучено на GPU - грузится на CPU
    if ck.get('schema') != MODEL_SCHEMA:
        raise ValueError(f"Веса {path} не относятся к {MODEL_SCHEMA}: модель обучалась на старом объекте. "
                         "Обучите PPO заново; старые checkpoint-файлы не подходят.")
    if ck.get('ref_mode', RL['REF']['MODE']) != RL['REF']['MODE']:
        raise ValueError(f"Веса обучены с эталоном '{ck['ref_mode']}', а в config_rl сейчас '{RL['REF']['MODE']}' "
                         f"(переменная NIR_RL_REF)")
    ac = R.ActorCritic(ck['arch'])
    ac.load_state_dict(ck['state_dict'])
    print(f"Загружено: {path}")
    return ck.get('feat', RL['FEAT']), ac.eval()


def report(models, log=print):
    """models: [(feat, ActorCritic)] по seed. Таблицы: ПИД-эталон и RL на всех оценочных выборках."""
    dev = get_device()
    suites = R.make_suites(dev)                                 # номинал, DR, вне диапазонов, C1-C9
    results = {'ПИД (эталон)': {k: [R.rl_evaluate(R.PIDBaseline(), ep, dev)] for k, ep in suites.items()}}
    results['RL'] = {k: [R.rl_evaluate(R.RLPolicy(ac.to(dev), feat), ep, dev) for feat, ac in models]
                     for k, ep in suites.items()}
    R.print_report(results, log)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', action='store_true', help='только отчёт по сохранённым весам')
    ap.add_argument('--seeds', default=str(SEED), help='seed через запятую (первый - сохраняется)')
    ap.add_argument('--iters', type=int, default=None, help='итераций PPO')
    ap.add_argument('--weights', default=None, help='checkpoint для режима --eval')
    ap.add_argument('--resume', default=None, help='совместимый checkpoint для PPO дообучения без повторной имитации')
    ap.add_argument('--checkpoint', default=None, help='путь для периодического сохранения лучших весов')
    ap.add_argument('--output', default=None, help='путь для итоговых весов; по умолчанию controller_rl.pt')
    args = ap.parse_args()
    hw.configure_torch_threads()
    print(hw.describe())
    if hw.on_battery():
        print("Ноутбук работает от батареи - обучение будет заметно медленнее.")
    if args.eval:
        models = [load(args.weights)]
    else:
        models = []
        initial_state, arch = None, None
        if args.resume:
            _, initial_model = load(args.resume)
            initial_state, arch = initial_model.state_dict(), initial_model.hp
        with hw.keep_awake():
            for i, s in enumerate(int(x) for x in args.seeds.split(',')):
                ac = train_rl(arch=arch, seed=s, iters=args.iters, validate=True,
                              initial_state=initial_state, checkpoint_path=args.checkpoint)
                if i == 0:
                    acceptance = getattr(ac, 'acceptance_report', None)
                    if acceptance is not None and not acceptance['passed'] and args.output is None:
                        path = os.path.join(HERE, 'controller_rl_unaccepted.pt')
                        if os.path.exists(path):
                            path = os.path.join(
                                HERE, f"controller_rl_unaccepted_{time.strftime('%Y%m%d_%H%M%S')}.pt"
                            )
                        print("Ни один checkpoint не прошёл приёмку; controller_rl.pt не перезаписываю.")
                        print(f"Кандидат сохранён отдельно: {save(ac, path)}")
                    else:
                        print(f"Сохранено: {save(ac, args.output)}")
                models.append((RL['FEAT'], ac))
    report(models)


if __name__ == '__main__':
    main()