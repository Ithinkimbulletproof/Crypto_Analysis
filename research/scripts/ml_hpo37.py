"""Попытка 37: поиск гиперпараметров на discovery и вскрытие модели.

Запускает владелец, из корня репозитория:

    python -m research.scripts.ml_hpo37              все пять моделей по порядку
    python -m research.scripts.ml_hpo37 --only xgb   одна модель
    python -m research.scripts.ml_hpo37 --inspect    вскрытие после коммита заморозки
    python -m research.scripts.ml_hpo37 --run 2      повтор поиска с нуля (только
                                                     при дефекте, доказанном тестом)

PyCharm: Run Configuration → Module name `research.scripts.ml_hpo37`, рабочий
каталог — корень репозитория; для полосы прогресса на месте включить
«Emulate terminal in output console».

Спецификация — research/README.md, раздел «Попытка 37», подраздел «Скрипт
поиска». Скрипт читает только данные ≤ 2021-12-31; бар или метка позже —
поломка. Повторный запуск докручивает незавершённые исследования до бюджета;
оборванные испытания (RUNNING) помечаются FAIL и входят в бюджет; FAIL сверх
10% бюджета или поломка конвейера в испытании останавливают поиск. Разные
модели можно искать в параллельных процессах (--only), одну и ту же — нельзя
(блокировка на модель). Когда бюджеты всех пяти моделей добраны, модели
переобучаются с лучшими параметрами на фолдах, считаются OOF-прогнозы и κ, и
пишется research/attempt37_hpo.json. Его коммит без правок вместе с
FROZEN_HPO_SHA256 в ml_timing37.py и есть заморозка.

Вскрытие (--inspect) работает только после заморозки и только на discovery;
ничего из него не меняет конвейер — шаг 2 сверяет хэши кода, данных и JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import ml37 as m
from . import ml_timing37 as mt

INSPECT_DIR = m.ATTEMPT_DIR / "inspect"
PERMUTATIONS = 5
FAIL_SHARE = 0.1


def p(text: str = "") -> None:
    print(text, flush=True)


def storage_path(run: int) -> Path:
    """SQLite поиска: прогон 1 — optuna37.db; повтор поиска (только при дефекте,
    доказанном тестом) — новый файл optuna37_run{N}.db, hpo_run = N."""
    return m.ATTEMPT_DIR / ("optuna37.db" if run == 1 else f"optuna37_run{run}.db")


def storage_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


def space_sha(name: str) -> str:
    return hashlib.sha256(json.dumps(m.SPACES[name], sort_keys=True).encode()).hexdigest()


def study_name(name: str, data_sha: str) -> str:
    return f"a37_{name}_{data_sha[:12]}"


def fail_limit(name: str) -> int:
    """Сколько FAIL допускает бюджет: FAIL ≤ 10% бюджета (logreg 4, lstm 2, прочие 10)."""
    return int(np.floor(FAIL_SHARE * m.BUDGETS[name] + 1e-9))


# ════════════════════════════════════════════════════════════════
# Данные discovery
# ════════════════════════════════════════════════════════════════


def discovery() -> tuple[m.Dataset, pd.DataFrame, list, str]:
    """Данные, обрезанные по 2021-12-31 при чтении; строки discovery и фолды."""
    return m.discovery_dataset()


def preflight() -> tuple[str, dict]:
    """Отказ стартовать: грязное дерево research/, нет регистрации, JSON уже есть.

    Хэши кода берутся сразу после проверки чистого дерева, то есть в момент,
    когда загружен код, который будет работать (поправка по ревью: раньше они
    перечитывались с диска через минуты, после загрузки данных).
    """
    head = mt.require_clean_tree()
    code = mt.code_hashes()
    if mt.REGISTRATION not in mt.README.read_text(encoding="utf-8"):
        raise m.Breakage("в README нет регистрации попытки 37")
    if mt.HPO_JSON.exists():
        raise m.Breakage("research/attempt37_hpo.json уже существует: поиск заморожен")
    return head, code


# ════════════════════════════════════════════════════════════════
# Поиск
# ════════════════════════════════════════════════════════════════


def model_lock(name: str):
    """Блокировка ОС на модель: одно исследование ищет один процесс. Снимается
    при выходе процесса, в том числе аварийном."""
    from filelock import FileLock, Timeout

    lock = FileLock(str(m.ATTEMPT_DIR / f"hpo_{name}.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise m.Breakage(f"{name}: поиск этой модели уже идёт в другом процессе") from exc
    return lock


def storage_lock():
    """Создание схемы SQLite и открытие исследований — по одному процессу за раз:
    параллельные --only на свежем файле иначе падают с ошибками SQLAlchemy."""
    from filelock import FileLock

    m.ATTEMPT_DIR.mkdir(parents=True, exist_ok=True)
    return FileLock(str(m.ATTEMPT_DIR / "hpo_storage.lock"))


def session_seed(done: int) -> int:
    """Сид семплера сессии: 42 у первой, 42 + число испытаний у продолжения.

    При продолжении TPESampler создаётся заново; с тем же сидом его случайная
    стартовая фаза (10 испытаний) повторила бы параметры уже сделанных
    испытаний (поправка по ревью). Сид пишется в каждое испытание.
    """
    return m.SEED + done


def refuse_broken(name: str, study) -> None:
    """Поломка конвейера в любом испытании исследования — поломка поиска навсегда:
    повторный запуск не превращает её в обычный FAIL (поправка по ревью)."""
    broken = [t for t in study.trials if t.user_attrs.get("breakage")]
    if broken:
        last = broken[-1]
        raise m.Breakage(
            f"{name}: поломка конвейера в испытании #{last.number}: {last.user_attrs['breakage']}; "
            "нужны исправление с тестом и новый поиск с нуля (--run N)"
        )


def check_storage(storage: str, data_sha: str) -> None:
    """В хранилище только исследования этого поиска (поправка по аудиту: раньше
    исследования с чужим хэшем данных были невидимы, и повторный поиск в том же
    файле проходил молча)."""
    import optuna

    allowed = {study_name(n, data_sha) for n in m.MODELS}
    foreign = sorted(set(optuna.study.get_all_study_names(storage=storage)) - allowed)
    if foreign:
        raise m.Breakage(
            f"в хранилище исследования другого поиска: {foreign}; "
            "повтор поиска — в новом SQLite (--run N)"
        )


def open_study(name: str, data_sha: str, attrs: dict, storage: str, resume: bool):
    """Исследование модели. resume — у того, кто его докручивает и держит
    блокировку модели: только он помечает оборванные RUNNING как FAIL (поправка
    по аудиту: раньше запуск с --only в конце помечал FAIL живые испытания
    параллельного процесса)."""
    import optuna
    from optuna.trial import TrialState

    with storage_lock():
        check_storage(storage, data_sha)
        study = optuna.create_study(
            study_name=study_name(name, data_sha),
            storage=storage,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=m.SEED, multivariate=True, group=True),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5, n_warmup_steps=0, interval_steps=1
            ),
            load_if_exists=True,
        )
        if study.user_attrs:
            if study.user_attrs != attrs:
                raise m.Breakage(
                    f"исследование {study.study_name} создано с другими хэшами или версиями"
                )
        else:
            for key, value in attrs.items():
                study.set_user_attr(key, value)
        if resume:
            for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
                study._storage.set_trial_state_values(trial._trial_id, TrialState.FAIL)
    if len(study.trials) > m.BUDGETS[name]:
        raise m.Breakage(f"{name}: испытаний больше бюджета")
    refuse_broken(name, study)
    seed = session_seed(len(study.trials))
    study.sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    return study


def objective_factory(name: str, folds: list, windows: m.Windows, seed: int = m.SEED):
    import optuna

    def objective(trial):
        trial.set_user_attr("sampler_seed", seed)
        params = m.suggest(trial, name)
        losses = []
        try:
            for k, (fold, train, valid) in enumerate(folds):

                def log(epoch, loss, fold=fold, k=k):
                    p(
                        f"[lstm] #{trial.number} фолд {k + 1}/4 ({fold}) эпоха {epoch}/25 loss {loss:.4f}"
                    )

                (prob,), _, _ = m.fit_predict(
                    name, params, train, [valid], windows, log if name == "lstm" else None
                )
                loss = m.log_loss(valid["y"].to_numpy(), prob)
                losses.append(loss)
                trial.set_user_attr("fold_losses", losses)
                trial.report(loss, k)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"на фолде {k + 1}")
        except m.Breakage as exc:
            # Поломка конвейера — не «неудачное испытание»: поиск останавливается.
            trial.set_user_attr("breakage", str(exc))
            raise
        return float(np.mean(losses))

    return objective


def trial_printer(name: str):
    from optuna.trial import TrialState

    def callback(study, trial):
        done = len(study.trials)
        losses = " ".join(f"{x:.4f}" for x in trial.user_attrs.get("fold_losses", []))
        complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
        best = min(complete, key=lambda t: (t.value, t.number)) if complete else None
        best_txt = f"{best.value:.5f} (#{best.number})" if best else "—"
        start, stop = trial.datetime_start, trial.datetime_complete
        secs = (stop - start).total_seconds() if start and stop else 0.0
        value = f"{trial.value:.5f}" if trial.value is not None else ""
        p(f"[{name}] {done}/{m.BUDGETS[name]} {trial.state.name} {value} | фолды {losses} "
          f"| лучшее {best_txt} | {secs:.0f} с")  # fmt: skip

    return callback


def stopper(name: str):
    """Останавливает поиск модели на поломке или когда FAIL больше 10% бюджета."""
    from optuna.trial import TrialState

    def callback(study, trial):
        fails = sum(t.state == TrialState.FAIL for t in study.trials)
        if trial.user_attrs.get("breakage") or fails > fail_limit(name):
            study.stop()

    return callback


def optimize_model(study, name: str, objective, n_trials: int) -> None:
    """Докрутка исследования до бюджета. Ошибка модели в испытании — FAIL, поиск
    идёт дальше; поломка конвейера или FAIL сверх 10% бюджета — поломка поиска
    (поправка по аудиту: раньше поломка становилась FAIL, а JSON писался и при
    FAIL сверх 10%, хотя шаг 2 такой JSON отвергает)."""
    from optuna.trial import TrialState

    study.optimize(
        objective,
        n_trials=n_trials,
        callbacks=[trial_printer(name), stopper(name)],
        catch=(Exception,),
        show_progress_bar=True,
    )
    refuse_broken(name, study)
    fails = sum(t.state == TrialState.FAIL for t in study.trials)
    if fails > fail_limit(name):
        raise m.Breakage(f"{name}: FAIL {fails} больше 10% бюджета — нужен новый прогон поиска")


def run_search(only: str | None, run: int) -> int:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    commit, code = preflight()
    path = storage_path(run)
    storage = storage_url(path)
    ds, rows, folds, data_sha = discovery()
    windows = m.Windows(ds.features)
    p(f"коммит {commit}; data_sha256 {data_sha}; прогон поиска {run} ({path.name})")
    if m.MANIFEST.exists():
        p(f"manifest_sha256 {mt.sha256_file(m.MANIFEST)}")
    p(f"discovery: {m.DISC_FIRST.date()} .. {m.DISC_LAST_ROW.date()}, строк {len(rows):,}, "
      f"монет {rows['symbol'].nunique()}")  # fmt: skip
    for fold, train, valid in folds:
        base = train["y"].mean()
        const = m.log_loss(valid["y"].to_numpy(), np.full(len(valid), base))
        p(f"  {fold}: обучение {len(train):,} строк, проверка {len(valid):,}; доля y=1 "
          f"{base:.3f} / {valid['y'].mean():.3f}; log-loss константы {const:.5f}")  # fmt: skip
    p(
        "Прерванное испытание (Ctrl+C, «Стоп» в PyCharm) засчитывается как FAIL. Допуск FAIL: "
        + ", ".join(f"{n} {fail_limit(n)}" for n in m.MODELS)
        + "; сверх него поиск ломается, и нужен новый прогон с нуля."
    )
    versions = mt.versions()

    def attrs(name: str) -> dict:
        return {"data_sha256": data_sha, "code_sha256": code, "space_sha256": space_sha(name),
                "versions": versions}  # fmt: skip

    for name in m.MODELS:
        if only and name != only:
            continue
        lock = model_lock(name)
        try:
            study = open_study(name, data_sha, attrs(name), storage, resume=True)
            done = len(study.trials)
            left = m.BUDGETS[name] - done
            p(f"== {name}: бюджет {m.BUDGETS[name]}, сделано {done}, осталось {left}; "
              f"сид семплера {session_seed(done)}")  # fmt: skip
            started = time.time()
            if left > 0:
                objective = objective_factory(name, folds, windows, session_seed(done))
                optimize_model(study, name, objective, left)
            counts = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
            best = best_trial(study)
            p(f"== {name}: итог {counts}; лучшее {best.value:.5f} (#{best.number}) {best.params}; "
              f"{time.time() - started:.0f} с")  # fmt: skip
        finally:
            lock.release()
    studies = {n: open_study(n, data_sha, attrs(n), storage, resume=False) for n in m.MODELS}
    if not search_done(studies):
        return 0
    return finish(ds, rows, folds, windows, studies, data_sha, commit, versions, code, run)


def search_done(studies: dict) -> bool:
    """Все пять исследований добраны и ни одно не идёт; FAIL сверх 10% — поломка."""
    from optuna.trial import TrialState

    for name, study in studies.items():
        refuse_broken(name, study)
    live = [n for n, s in studies.items() if any(t.state == TrialState.RUNNING for t in s.trials)]
    if live:
        p(f"в исследованиях {live} есть идущие испытания (другой процесс?): JSON не пишется")
        return False
    if any(len(s.trials) < m.BUDGETS[n] for n, s in studies.items()):
        p("бюджеты добраны не у всех моделей: JSON не пишется")
        return False
    for name, study in studies.items():
        counts = {s.name: sum(t.state == s for t in study.trials) for s in TrialState}
        mt.frozen_counts_ok(name, {k: v for k, v in counts.items() if v})
    return True


def finish(ds, rows, folds, windows, studies, data_sha, commit, versions, code, run) -> int:
    """Итог под общей блокировкой: JSON пишет ровно один процесс."""
    from filelock import FileLock

    with FileLock(str(m.ATTEMPT_DIR / "hpo_finalize.lock")):
        if mt.HPO_JSON.exists():
            p("JSON уже записан другим процессом")
            return 0
        head = mt.require_clean_tree()
        if mt.code_hashes() != code:
            raise m.Breakage("код в research/scripts изменился во время поиска: JSON не пишется")
        if head != commit:
            p(
                f"HEAD сдвинулся во время поиска: {commit} -> {head} (код тот же); в JSON — коммит запуска"
            )
        return finalize(ds, rows, folds, windows, studies, data_sha, commit, versions, code, run)


def best_trial(study):
    from optuna.trial import TrialState

    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not complete:
        raise m.Breakage(f"у {study.study_name} нет ни одного COMPLETE")
    return min(complete, key=lambda t: (t.value, t.number))


def oof(folds: list, params: dict, windows: m.Windows) -> tuple[dict, pd.DataFrame]:
    """OOF-вероятности каждой модели с лучшими параметрами по фолдам. Повтор V1 —
    проверка детерминизма на настоящих размерах до заморозки (бустинг и LogReg
    побитово, LSTM в пределах 1e-6, как повтор первого перефита шага 2)."""
    frames = []
    for k, (fold, train, valid) in enumerate(folds):
        frame = valid[["symbol", "date", "y"]].copy()
        frame["fold"] = fold
        frame["pi"] = train["y"].mean()
        for name in m.MODELS:
            (prob,), _, _ = m.fit_predict(name, params[name], train, [valid], windows)
            frame[f"p_{name}"] = prob
            p(f"  OOF {fold} {name}: log-loss {m.log_loss(frame['y'].to_numpy(), prob):.5f}")
            if k == 0:
                (again,), _, _ = m.fit_predict(name, params[name], train, [valid], windows)
                tol = 1e-6 if name == "lstm" else 0.0
                if np.abs(again - prob).max() > tol:
                    raise m.Breakage(f"повтор обучения {name} на {fold} не совпал: недетерминизм")
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["p_ens"] = m.ensemble(out, dict.fromkeys(m.MODELS, 0.2))
    kappa = 2.0 * float((out["p_ens"] - out["pi"]).std(ddof=1))
    by_model = {n: 2.0 * float((out[f"p_{n}"] - out["pi"]).std(ddof=1)) for n in m.MODELS}
    if kappa / 2 < 1e-4:
        raise m.Breakage("sd(p_OOF − π) < 1e-4: ансамбль вырожден")
    metrics = {"kappa": kappa, "kappa_by_model": by_model}
    return metrics, out


def finalize(ds, rows, folds, windows, studies, data_sha, commit, versions, code, run) -> int:
    import shutil

    from optuna.trial import TrialState

    params = {n: best_trial(s).params for n, s in studies.items()}
    p("== Итог discovery: переобучение с лучшими параметрами по фолдам ==")
    kap, frame = oof(folds, params, windows)
    fold_rows = []
    for fold, grp in frame.groupby("fold", sort=False):
        y = grp["y"].to_numpy()
        row = {"fold": fold, "base": m.log_loss(y, grp["pi"].to_numpy())}
        for col in [f"p_{n}" for n in m.MODELS] + ["p_ens"]:
            row[f"{col}_logloss"] = m.log_loss(y, grp[col].to_numpy())
            row[f"{col}_auc"] = m.auc(y, grp[col].to_numpy())
        fold_rows.append(row)
    table = pd.DataFrame(fold_rows)
    p(table.to_string(float_format=lambda v: f"{v:.5f}"))
    p(f"κ ансамбля {kap['kappa']:.5f}; по моделям {kap['kappa_by_model']}")

    models = {}
    for name, study in studies.items():
        trials = [
            {
                "number": t.number,
                "state": t.state.name,
                "params": t.params,
                "intermediate": {str(k): v for k, v in t.intermediate_values.items()},
                "value": t.value,
                "user_attrs": t.user_attrs,
                "seconds": (t.datetime_complete - t.datetime_start).total_seconds()
                if t.datetime_complete and t.datetime_start
                else None,
            }
            for t in study.trials
        ]
        best = best_trial(study)
        counts = {s.name: sum(t.state == s for t in study.trials) for s in TrialState}
        models[name] = {
            "budget": m.BUDGETS[name],
            "space": m.SPACES[name],
            "space_sha256": space_sha(name),
            "best_params": best.params,
            "best_value": best.value,
            "best_number": best.number,
            "fold_losses": best.user_attrs.get("fold_losses"),
            "counts": {k: v for k, v in counts.items() if v},
            "trials": trials,
        }
    manifest_sha = mt.sha256_file(m.MANIFEST) if m.MANIFEST.exists() else None
    if m.MANIFEST.exists():
        shutil.copyfile(m.MANIFEST, mt.MANIFEST_HPO)  # для списка изменённых файлов на шаге 2
    frozen = {
        "attempt": m.TRIALS,
        "hpo_run": run,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": commit,
        "code_sha256": code,
        "aux_sha256": mt.aux_hashes(),
        "inputs_sha256": mt.input_hashes(),
        "versions": versions,
        "threads": m.THREADS,
        "seed": m.SEED,
        "data": {
            "first_row": str(m.DISC_FIRST.date()),
            "last_row": str(m.DISC_LAST_ROW.date()),
            "label_end": str(m.DISC_END.date()),
            "rows": len(rows),
            "symbols": sorted(rows["symbol"].unique()),
            "data_sha256": data_sha,
        },
        "manifest_sha256": manifest_sha,
        "features": list(m.FEATURES),
        "folds": [[n, str(s.date()), str(e.date())] for n, s, e in m.FOLDS],
        "objective": "mean binary log-loss over V1..V4, p clipped to [1e-6, 1-1e-6]",
        "sampler": "TPESampler(seed=42, multivariate=True, group=True)",
        "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1)",
        "models": models,
        "ensemble": {
            "weights": dict.fromkeys(m.MODELS, 0.2),
            "oof": table.to_dict("records"),
            "pi_by_fold": frame.groupby("fold")["pi"].first().to_dict(),
            "kappa": kap["kappa"],
            "kappa_by_model": kap["kappa_by_model"],
        },
    }
    text = json.dumps(frozen, ensure_ascii=False, indent=1, default=str) + "\n"
    mt.HPO_JSON.write_text(text, encoding="utf-8", newline="\n")
    p(f"записан {mt.HPO_JSON}")
    p(f"sha256 JSON: {mt.sha256_file(mt.HPO_JSON)}")
    return 0


# ════════════════════════════════════════════════════════════════
# Вскрытие модели
# ════════════════════════════════════════════════════════════════


def native_importance(name: str, model, x: np.ndarray, cols: list[str]) -> tuple[dict, dict, dict]:
    """(gain, среднее |SHAP|, средний SHAP) по признакам; LogReg — коэффициенты."""
    if name == "xgb":
        import xgboost

        booster = model.get_booster()
        gain = booster.get_score(importance_type="gain")
        gain = {c: gain.get(f"f{i}", 0.0) for i, c in enumerate(cols)}
        shap = booster.predict(xgboost.DMatrix(x), pred_contribs=True)[:, :-1]
    elif name == "lgb":
        gain = dict(zip(cols, model.booster_.feature_importance("gain"), strict=True))
        shap = model.predict(x, pred_contrib=True)[:, :-1]
    elif name == "catboost":
        from catboost import Pool

        gain = dict(zip(cols, model.get_feature_importance(), strict=True))
        shap = model.get_feature_importance(Pool(x), type="ShapValues")[:, :-1]
    elif name == "logreg":
        coef = dict(zip(cols, model.coef_[0], strict=True))
        return coef, {c: abs(v) for c, v in coef.items()}, coef
    else:
        return {}, {}, {}
    abs_shap = dict(zip(cols, np.abs(shap).mean(axis=0), strict=True))
    mean_shap = dict(zip(cols, shap.mean(axis=0), strict=True))
    return gain, abs_shap, mean_shap


def permutation(name, model, scaler, valid, windows, params, rng_seed: int) -> dict:
    """Рост log-loss при перестановке признака между строками проверки."""
    y = valid["y"].to_numpy()
    if name == "lstm":
        base_x = windows.build(valid, params["seq_len"], scaler)

        def predict(x):
            return model.predict_proba(x)
    else:
        base_x = scaler.transform(valid[list(m.FEATURES)].to_numpy(dtype=float))

        def predict(x):
            return model.predict_proba(x)[:, 1]

    base = m.log_loss(y, predict(base_x))
    rng = np.random.default_rng(rng_seed)
    out = {}
    for j, feat in enumerate(m.FEATURES):
        deltas = []
        for _ in range(PERMUTATIONS):
            perm = rng.permutation(len(y))
            x = base_x.copy()
            if name == "lstm":
                x[:, :, j] = x[perm, :, j]
            else:
                x[:, j] = x[perm, j]
            deltas.append(m.log_loss(y, predict(x)) - base)
        out[feat] = float(np.mean(deltas))
    return out


def inspect() -> int:
    """Вскрытие замороженной модели на фолдах discovery."""
    from scipy.stats import spearmanr

    if not mt.FROZEN_HPO_SHA256:
        raise m.Breakage("вскрытие только после коммита заморозки (FROZEN_HPO_SHA256)")
    # JSON отслеживается git, не изменён и равен замороженному (поправка по аудиту:
    # раньше неотслеживаемый файл проходил проверку git diff).
    mt.require_committed(mt.HPO_JSON, mt.FROZEN_HPO_SHA256)
    frozen = json.loads(mt.HPO_JSON.read_text(encoding="utf-8"))
    ds, _rows, folds, data_sha = discovery()
    if data_sha != frozen["data"]["data_sha256"]:
        raise m.Breakage("хэш данных discovery не совпал с JSON")
    windows = m.Windows(ds.features)
    params = {n: frozen["models"][n]["best_params"] for n in m.MODELS}
    INSPECT_DIR.mkdir(parents=True, exist_ok=True)
    native, perm = [], []
    for k, (fold, train, valid) in enumerate(folds):
        for name in m.MODELS:
            (_prob,), model, scaler = m.fit_predict(name, params[name], train, [valid], windows)
            if name != "lstm":
                x = scaler.transform(valid[list(m.FEATURES)].to_numpy(dtype=float))
                gain, abs_shap, mean_shap = native_importance(name, model, x, list(m.FEATURES))
                native.extend(
                    {"fold": fold, "model": name, "feature": feat, "gain": gain.get(feat),
                     "abs_shap": abs_shap.get(feat), "mean_shap": mean_shap.get(feat)}
                    for feat in m.FEATURES
                )  # fmt: skip
            imp = permutation(name, model, scaler, valid, windows, params[name], m.SEED + k)
            perm += [
                {"fold": fold, "model": name, "feature": f, "delta": v} for f, v in imp.items()
            ]
            p(f"  {fold} {name}: вскрыто")
    native_df, perm_df = pd.DataFrame(native), pd.DataFrame(perm)
    native_df.to_csv(INSPECT_DIR / "native_importance.csv", index=False)
    perm_df.to_csv(INSPECT_DIR / "permutation_importance.csv", index=False)

    p("== Перестановочная важность (рост log-loss, среднее по фолдам, ×1e4) ==")
    pivot = (
        perm_df.pivot_table(index="feature", columns="model", values="delta", aggfunc="mean") * 1e4
    )
    p(pivot.reindex(list(m.FEATURES)).round(2).to_string())
    p("== Устойчивость рейтинга между фолдами (Спирмен, среднее по парам) ==")
    for name in m.MODELS:
        wide = perm_df[perm_df["model"] == name].pivot(
            index="feature", columns="fold", values="delta"
        )
        pairs = [
            spearmanr(wide[a], wide[b])[0] for i, a in enumerate(wide) for b in list(wide)[i + 1 :]
        ]
        p(f"  {name}: {np.nanmean(pairs):.3f}")
    if len(native_df):
        p("== Среднее |SHAP| деревьев и |коэф.| LogReg (среднее по фолдам) ==")
        shap_pivot = native_df.pivot_table(
            index="feature", columns="model", values="abs_shap", aggfunc="mean"
        )
        p(shap_pivot.reindex(list(m.FEATURES)).to_string(float_format=lambda v: f"{v:.4f}"))

    p("== Ablation по группам (рост OOF log-loss ×1e4; LSTM не входит) ==")
    ablation = []
    for name in ("xgb", "lgb", "catboost", "logreg"):
        full_loss = []
        for _fold, train, valid in folds:
            (prob,), _, _ = m.fit_predict(name, params[name], train, [valid], windows)
            full_loss.append(m.log_loss(valid["y"].to_numpy(), prob))
        for group, feats in m.GROUPS.items():
            cols = tuple(f for f in m.FEATURES if f not in feats)
            losses = []
            for _fold, train, valid in folds:
                (prob,), _, _ = m.fit_predict(
                    name, params[name], train, [valid], windows, columns=cols
                )
                losses.append(m.log_loss(valid["y"].to_numpy(), prob))
            ablation.append(
                {
                    "model": name,
                    "group": group,
                    "delta": float(np.mean(losses) - np.mean(full_loss)),
                }
            )
            p(f"  {name} без «{group}»: {ablation[-1]['delta'] * 1e4:+.2f}")
    pd.DataFrame(ablation).to_csv(INSPECT_DIR / "ablation.csv", index=False)
    p(f"артефакты: {INSPECT_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Попытка 37: поиск гиперпараметров и вскрытие")
    parser.add_argument("--only", choices=m.MODELS, help="одна модель")
    parser.add_argument("--inspect", action="store_true", help="вскрытие после заморозки")
    parser.add_argument(
        "--run", type=int, default=1, help="номер прогона поиска (повтор — только по дефекту)"
    )
    args = parser.parse_args()
    mt.utf8_stdout()
    if args.run < 1:
        parser.error("--run от 1")
    try:
        return inspect() if args.inspect else run_search(args.only, args.run)
    except m.Breakage as exc:
        p(f"ПОЛОМКА: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
