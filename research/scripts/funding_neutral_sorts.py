"""Эксперимент: остаётся ли валовый спред без наклона по фондированию.

Кросс-секционное исследование закрыто отрицательным результатом: gross 0.758%
в неделю, net 0.243%, Sharpe 0.35 (t = 0.81), walk-forward OOS Sharpe -0.09.
В разложении издержек фондирование даёт -0.298% из -0.515%, то есть 58% всех
издержек. И это не случайность, а свойство сигнала: сортировка по upside_vol
ставит в лонг низковолатильные крупные монеты со стабильно ПОЛОЖИТЕЛЬНЫМ
фондированием (лонг платит), а в шорт — волатильную мелочь, где фондирование
меньше. Стратегия систематически занимала сторону, за которую рынок берёт плату.

Вопрос: если убрать этот структурный наклон, останется ли валовый спред?

Исходы объявлены ЗАРАНЕЕ, до прогона, и оба решающие:

  * спред выживает — наклон по фондированию был ИЗДЕРЖКОЙ, которую можно не
    платить, и проект открывается заново;
  * спред исчезает — валовый спред И ЕСТЬ премия за шорт крипто-карри: сорт
    зарабатывал ровно тем, за что потом платил. Проект закрыт окончательно,
    и теперь понятно почему.

Критерий «выжил» тоже объявлен заранее и зашит в spread_survived(): валовый
спред нейтрализованной конструкции сохраняет не менее SURVIVAL_SHARE исходного
И его t-статистика выше порога на множественное тестирование. Любая
промежуточная ситуация считается «не выжил» — порог трактуется в пессимистичную
сторону.

Подходов два, потому что они отвечают на разные вопросы.

ПОДХОД А — апостериорная атрибуция, дешёвая и статистическая. Регрессия
недельной доходности long-short на разницу средневзвешенных ставок
фондирования между ногами:

    r_ls(t) = alpha + beta * funding_spread(t) + eps(t),

где funding_spread(t) — ровно та величина, которую модель издержек списывает
как фондирование (средняя ставка лонг-ноги минус средняя ставка шорт-ноги).
Свободный член alpha — доходность, очищенная от наклона; t-статистика по
Ньюи-Уэсту. Это НЕ торгуемая стратегия: никакие веса задним числом не
подбирались, поэтому alpha отвечает на вопрос «сколько осталось бы», а не
«сколько удалось бы взять».

ПОДХОД Б — торгуемая конструкция, честный ответ. Те же квинтили, но веса
внутри каждой ноги подбираются так, чтобы средневзвешенная ставка фондирования
лонга равнялась средневзвешенной ставке шорта. Внутри квинтиля решается
маленькая задача:

    min 0.5 * sum (w_i - 1/n)^2   при   sum w = 1,   w'f = target,   w >= 0.

Если ограничение невыполнимо на дату (диапазоны ставок ног не пересекаются —
например, весь квинтиль по одну сторону по фондированию), дата ПРОПУСКАЕТСЯ и
попадает в отдельный счётчик, а не подгоняется. Доля пропущенных дат
печатается: конструкция, выживающая только за счёт выброшенных недель, —
не конструкция.

Веса тянутся к РАВНЫМ, а не к прошлонедельным, поэтому ставки фондирования,
сдвинувшись за неделю, двигают веса даже при неизменном составе квинтиля.
Оборачиваемость нейтрализованной конструкции от этого выше, чем у равных
весов, и разница попадает в счёт издержек целиком: это цена нейтрализации,
а не помеха измерению.

МНОЖЕСТВЕННОЕ ТЕСТИРОВАНИЕ. Это не первая попытка, а TRIALS_TOTAL-я. Порог
Bailey & Lopez de Prado — ожидаемый максимум t-статистики при нулевой альфе по
N попыткам; при 26 попытках перебора факторов он был 2.01 сигмы, здесь он
пересчитывается на TRIALS_TOTAL и печатается вместе с вердиктом «проходит /
не проходит».

Вход:  то же, что у evaluate_net_alpha (вселенная, перп-календарь, модель
       спреда, фондирование).
Выход: data/costs/funding_neutral_weekly.csv, data/costs/funding_neutral_oos.csv.
Код возврата 1, если сработал стоп-кран: net Sharpe нейтрализованной
конструкции на walk-forward OOS не превысил dw.MIN_OOS_SHARPE. Это не сбой
запуска, а вердикт эксперимента.
"""

import argparse
import sys
from collections import Counter
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from . import deflated_and_walkforward as dw
from . import evaluate_net_alpha as ev
from . import factors as fx
from .common import (
    DATA_DIR,
    N_BUCKETS,
    annualized_sharpe,
    assign_buckets,
    tstat,
)

OUT = DATA_DIR / "costs"

# Сигнал закрывающего прогона: лонг нижний квинтиль, шорт верхний.
PRIMARY_SIGNAL = "upside_vol"
DEFAULT_CAPITAL = 100_000.0

# Счётчик попыток по всему проекту. 26 — перебор факторов прошлого этапа
# (13 независимых факторов в обоих знаках), к нему прибавлены попытки после
# него; этот эксперимент идёт 31-м. Константа увеличивается ЗДЕСЬ при каждой
# новой попытке: порог, посчитанный от заниженного числа попыток, — это
# способ пройти проверку, а не пройти её.
TRIALS_REFERENCE = 26
TRIALS_TOTAL = 31

# Объявлено ЗАРАНЕЕ: какую долю исходного валового спреда нейтрализованная
# конструкция обязана сохранить, чтобы спред считался выжившим.
SURVIVAL_SHARE = 0.5

# Доля пропущенных дат, выше которой конструкция перестаёт быть стратегией:
# это уже не «неделя без сделки», а выборочное участие в рынке.
MAX_SKIPPED_SHARE = 0.5

# Регрессия подхода А на выборке короче этого — не оценка, а рисунок.
MIN_REGRESSION_OBS = 20

# Допуски численного решения задачи о весах. Веса порядка 1/n, ставки
# нормируются на размах, поэтому допуски абсолютные и малые.
WEIGHT_TOL = 1e-10
SIGN_TOL = 1e-12
DET_FLOOR = 1e-12
FUNDING_TOL = 1e-12

# Имя считается удерживаемым, если его вес заметно отличается от нуля.
HELD_WEIGHT = 1e-9

# Причины пропуска даты. Разделены намеренно: «ноги не пересеклись по
# фондированию» — свойство рынка, «не решилось» — подозрение на счёт.
SKIP_EMPTY_LEG = "нога пуста"
SKIP_NO_OVERLAP = "диапазоны фондирования ног не пересекаются"
SKIP_NO_SOLUTION = "задача о весах не решилась"


class NeutralDate(NamedTuple):
    """Веса обеих ног на одну дату либо причина пропуска.

    Пропуск — это заполненный reason и пустые веса. Молчаливой подгонки быть
    не может: третьего варианта возврата у функции нет.
    """

    long_w: pd.Series | None
    short_w: pd.Series | None
    reason: str | None


# ════════════════════════════════════════════════════════════════
# Подход А: апостериорная атрибуция
# ════════════════════════════════════════════════════════════════


def newey_west_lags(n_obs: int) -> int:
    """Число лагов по правилу L = 4 * (T/100)^(2/9) (Newey & West, 1994)."""
    if n_obs < 2:
        return 0
    return int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))


def ols_newey_west(y: np.ndarray, x: np.ndarray) -> dict:
    """МНК y = alpha + beta * x с HAC-ошибками Ньюи-Уэста.

    Реализовано на numpy, а не взято из statsmodels, по тому же правилу, что и
    DSR в deflated_and_walkforward: research/ должен запускаться от одних
    только файлов, а формула короче, чем разбор чужого объекта результата.

    Наблюдения здесь недельные и не перекрываются, поэтому HAC почти совпадает
    с обычной ошибкой. Ньюи-Уэст всё равно нужен: регрессор — ставка
    фондирования, а она автокоррелирована сама по себе, и остаток наследует
    её инерцию, если связь нелинейна.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    empty = {"alpha": np.nan, "beta": np.nan, "t_alpha": np.nan, "t_beta": np.nan}
    if n < 3 or n != x.size or not np.isfinite(y).all() or not np.isfinite(x).all():
        return {**empty, "r2": np.nan, "лагов": 0, "недель": n}

    design = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.pinv(design.T @ design)
    coef = xtx_inv @ design.T @ y
    resid = y - design @ coef

    lags = newey_west_lags(n)
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        # Ядро Бартлетта: вес линейно спадает до нуля на L + 1.
        weight = 1.0 - lag / (lags + 1)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)

    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tvals = np.where(se > 0, coef / se, np.nan)

    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = float(1.0 - (resid @ resid) / ss_tot) if ss_tot > 0 else np.nan

    return {
        "alpha": float(coef[0]),
        "beta": float(coef[1]),
        "t_alpha": float(tvals[0]),
        "t_beta": float(tvals[1]),
        "r2": r2,
        "лагов": lags,
        "недель": n,
    }


def funding_attribution(gross: pd.Series, funding_spread: pd.Series) -> dict:
    """Подход А: сколько недельной доходности остаётся вне наклона по фондированию.

    gross — валовая недельная доходность long-short; funding_spread — разница
    средневзвешенных ставок фондирования между ногами, она же статья издержек
    «фондирование» в модели издержек (лонг платит, шорт получает).

    Возвращает alpha и её t-статистику по Ньюи-Уэсту, beta, R-квадрат (он же
    доля дисперсии доходности, объяснённая фондированием) и разложение среднего
    на alpha и вклад наклона.
    """
    frame = pd.concat({"gross": gross, "funding": funding_spread}, axis=1).dropna()
    if len(frame) < MIN_REGRESSION_OBS:
        return {
            "alpha": np.nan,
            "beta": np.nan,
            "t_alpha": np.nan,
            "t_beta": np.nan,
            "r2": np.nan,
            "лагов": 0,
            "недель": len(frame),
            "среднее gross": np.nan,
            "вклад наклона": np.nan,
        }

    fit = ols_newey_west(frame["gross"].to_numpy(), frame["funding"].to_numpy())
    mean_gross = float(frame["gross"].mean())
    fit["среднее gross"] = mean_gross
    # Среднее раскладывается точно: mean(gross) = alpha + beta * mean(funding).
    fit["вклад наклона"] = mean_gross - fit["alpha"]
    return fit


# ════════════════════════════════════════════════════════════════
# Подход Б: веса, уравнивающие фондирование ног
# ════════════════════════════════════════════════════════════════


def common_funding_target(long_funding: np.ndarray, short_funding: np.ndarray) -> float | None:
    """Общая ставка, к которой приводятся обе ноги, либо None при невыполнимости.

    При неотрицательных весах, суммирующихся в единицу, средневзвешенная
    ставка ноги лежит ровно в [min f, max f] — это выпуклая оболочка. Значит,
    обе ноги можно привести к общему уровню тогда и только тогда, когда их
    диапазоны пересекаются; пустое пересечение — это и есть тот случай, когда
    дата пропускается.

    Якорь — среднее из равновзвешенных ставок обеих ног, зажатое в пересечение:
    так обе ноги отклоняются от равных весов на минимально необходимую величину.
    """
    long_funding = np.asarray(long_funding, dtype=float)
    short_funding = np.asarray(short_funding, dtype=float)
    if long_funding.size == 0 or short_funding.size == 0:
        return None
    if not (np.isfinite(long_funding).all() and np.isfinite(short_funding).all()):
        return None

    low = max(long_funding.min(), short_funding.min())
    high = min(long_funding.max(), short_funding.max())
    if low > high:
        return None

    anchor = 0.5 * (long_funding.mean() + short_funding.mean())
    return float(min(max(anchor, low), high))


def neutral_weights(funding: np.ndarray, target: float) -> np.ndarray | None:
    """Веса ноги со средневзвешенной ставкой target, ближайшие к равным.

    Решается задача

        min 0.5 * sum (w_i - 1/n)^2   при   sum w = 1,   w'f = target,   w >= 0.

    Условия ККТ дают w_i = max(0, 1/n + a + b * f_i): вес линеен по ставке,
    поэтому обнуляются ровно самые дешёвые (b > 0) либо самые дорогие (b < 0)
    по фондированию имена, то есть активное множество — это префикс или суффикс
    отсортированного по f списка. Перебрать такие срезы дешевле и надёжнее, чем
    звать итеративный солвер: каждый кандидат стоит решения системы 2x2, а
    проверка ККТ отсеивает неверные срезы. Перебор идёт от «ничего не обнулено»
    вглубь и в типичном случае заканчивается на первых шагах.

    Ставки нормируются на размах: ставки фондирования порядка 1e-3, их квадраты
    порядка 1e-6, и система 2x2 в сырых величинах плохо обусловлена. Нормировка
    законна, потому что при sum w = 1 аффинное преобразование ставок переносится
    на цель один в один.

    None означает «ограничение невыполнимо» — дата пропускается вызывающим.
    """
    f = np.asarray(funding, dtype=float)
    n = f.size
    if n == 0 or not np.isfinite(f).all() or not np.isfinite(target):
        return None

    low, high = float(f.min()), float(f.max())
    scale = high - low
    if scale <= FUNDING_TOL:
        # Все ставки совпали: другой средневзвешенной, кроме этой, не бывает.
        return np.full(n, 1.0 / n) if abs(target - low) <= FUNDING_TOL else None
    if target < low - FUNDING_TOL or target > high + FUNDING_TOL:
        return None

    normalized = (f - low) / scale
    goal = min(max((target - low) / scale, 0.0), 1.0)
    equal = 1.0 / n

    order = np.argsort(normalized, kind="stable")
    sorted_f = normalized[order]

    for zeros in range(n):
        for branch in (1, -1):
            start, stop = (zeros, n) if branch > 0 else (0, n - zeros)
            block = sorted_f[start:stop]
            size = stop - start
            if size < 1:
                continue

            total = float(block.sum())
            square = float((block * block).sum())
            det = size * square - total * total

            if abs(det) <= DET_FLOOR:
                # Все свободные имена с одной ставкой: цель обязана совпасть с
                # ней, и тогда равные веса внутри среза и есть решение.
                if abs(block.mean() - goal) > FUNDING_TOL:
                    continue
                weights = np.zeros(n)
                weights[order[start:stop]] = 1.0 / size
                return weights

            shift = (1.0 - size * equal) * square - total * (goal - total * equal)
            slope = size * (goal - total * equal) - total * (1.0 - size * equal)
            shift, slope = shift / det, slope / det

            if (branch > 0 and slope < -SIGN_TOL) or (branch < 0 and slope > SIGN_TOL):
                continue
            block_weights = equal + shift + slope * block
            if block_weights.min() < -WEIGHT_TOL:
                continue
            if zeros:
                # Обнулённые имена обязаны иметь неположительное значение той же
                # линейной функции; крайнее из них и есть худший случай.
                edge = sorted_f[zeros - 1] if branch > 0 else sorted_f[n - zeros]
                if equal + shift + slope * edge > WEIGHT_TOL:
                    continue

            weights = np.zeros(n)
            weights[order[start:stop]] = np.maximum(block_weights, 0.0)
            return weights

    return None


def neutral_legs(long_rows: pd.DataFrame, short_rows: pd.DataFrame) -> NeutralDate:
    """Веса обеих ног на одну дату: фондирование лонга равно фондированию шорта."""
    if long_rows.empty or short_rows.empty:
        return NeutralDate(None, None, SKIP_EMPTY_LEG)

    long_funding = long_rows.set_index("symbol")["funding_week"]
    short_funding = short_rows.set_index("symbol")["funding_week"]

    target = common_funding_target(long_funding.to_numpy(), short_funding.to_numpy())
    if target is None:
        return NeutralDate(None, None, SKIP_NO_OVERLAP)

    long_w = neutral_weights(long_funding.to_numpy(), target)
    short_w = neutral_weights(short_funding.to_numpy(), target)
    if long_w is None or short_w is None:
        return NeutralDate(None, None, SKIP_NO_SOLUTION)

    return NeutralDate(
        pd.Series(long_w, index=long_funding.index),
        pd.Series(short_w, index=short_funding.index),
        None,
    )


def weight_turnover(weights: dict, all_dates: list) -> pd.Series:
    """Оборачиваемость ноги по весам: половина L1-изменения состава.

    Обобщение ev.turnover, который сравнивает множества имён: при равных весах
    и неизменном размере ноги обе меры совпадают, а вот переложение внутри
    того же состава счёт по множествам не видит вовсе, и здесь оно бывает
    крупным — веса двигает именно ограничение на фондирование.

    Пропущенная дата означает, что позиции на той неделе не было, поэтому
    следующий вход считается полным. Это пессимистично и намеренно: пропуски
    не должны выглядеть бесплатными.
    """
    values: dict = {}
    previous: pd.Series | None = None
    for date in all_dates:
        current = weights.get(date)
        if current is None:
            previous = None
            continue
        if previous is None:
            values[date] = 1.0
        else:
            index = current.index.union(previous.index)
            changed = current.reindex(index, fill_value=0.0) - previous.reindex(
                index, fill_value=0.0
            )
            values[date] = float(0.5 * changed.abs().sum())
        previous = current
    return pd.Series(values, dtype=float)


def neutral_weekly(
    data: pd.DataFrame,
    signal: str,
    sign: int = 1,
    capital: float = DEFAULT_CAPITAL,
) -> tuple[pd.DataFrame, Counter]:
    """Недельный ряд нейтрализованной по фондированию конструкции.

    Колонки те же, что у ev.run, поэтому ev.describe читает результат как есть:
    gross, fee, spread, funding, cost, turnover, net. Колонка funding здесь
    обязана быть около нуля — в этом и состоит нейтрализация, и это самая
    дешёвая проверка того, что веса применились.

    sign = +1: лонг нижний квинтиль, шорт верхний; sign = -1 — наоборот.
    Второй элемент — счётчик пропущенных дат по причинам.
    """
    table = assign_buckets(data, signal)
    top, bottom = N_BUCKETS - 1, 0
    long_bucket, short_bucket = (bottom, top) if sign > 0 else (top, bottom)

    # dict(iter(...)), а не dict(...): у объекта groupby есть атрибут keys — это
    # имя колонки группировки, строка, — и dict() принимает его за метод
    # отображения и падает на вызове строки.
    short_side = table[(table.bucket == short_bucket) & table["shortable"]]
    long_by_date = dict(iter(table[table.bucket == long_bucket].groupby("date")))
    short_by_date = dict(iter(short_side.groupby("date")))

    dates = sorted(set(long_by_date) | set(short_by_date))
    skipped: Counter = Counter()
    weights: dict[str, dict] = {"long": {}, "short": {}}

    for date in dates:
        legs = neutral_legs(
            long_by_date.get(date, pd.DataFrame(columns=data.columns)),
            short_by_date.get(date, pd.DataFrame(columns=data.columns)),
        )
        if legs.reason is not None:
            skipped[legs.reason] += 1
            continue
        weights["long"][date] = legs.long_w
        weights["short"][date] = legs.short_w

    records = []
    for name, rows_by_date, direction in [
        ("long", long_by_date, 1.0),
        ("short", short_by_date, -1.0),
    ]:
        rates = weight_turnover(weights[name], dates)
        for date, w in weights[name].items():
            group = rows_by_date[date].set_index("symbol")
            # Веса выравниваются по строкам ноги ЯВНО: модель издержек внутри
            # складывает ряды с массивом делистинга позиционно, и разойдись
            # порядок — расширение спреда досталось бы не той монете.
            w = w.reindex(group.index)
            rate = float(rates.get(date, 1.0))
            # Капитал на монету пропорционален её весу: участие в обороте и
            # проскальзывание обязаны считаться от фактического размера позиции,
            # иначе нейтрализация выглядела бы дешевле, чем она есть.
            trading = float((w * ev.leg_costs(group, capital * w, rate)).sum())
            funding = direction * float((w * group["funding_week"]).sum())
            records.append(
                {
                    "date": date,
                    "leg": name,
                    "gross": direction * float((w * group["ret"]).sum()),
                    "fee": ev.TRADES_PER_REBALANCE * ev.TAKER_FEE * rate,
                    "spread": float((w * group["spread"]).sum()) * rate,
                    "funding": funding,
                    "total_cost": trading + funding,
                    "n": int((w > HELD_WEIGHT).sum()),
                    "eff_n": float(1.0 / (w**2).sum()),
                    "turnover": rate,
                }
            )

    columns = ["gross", "fee", "spread", "funding", "cost", "turnover", "n", "eff_n", "net"]
    if not records:
        return pd.DataFrame(columns=columns, index=pd.Index([], name="date")), skipped

    legs = pd.DataFrame(records)
    weekly = legs.groupby("date").agg(
        gross=("gross", "sum"),
        fee=("fee", "sum"),
        spread=("spread", "sum"),
        funding=("funding", "sum"),
        cost=("total_cost", "sum"),
        turnover=("turnover", "mean"),
        n=("n", "sum"),
        eff_n=("eff_n", "sum"),
    )
    weekly["net"] = weekly["gross"] - weekly["cost"]
    return weekly[columns], skipped


# ════════════════════════════════════════════════════════════════
# Множественное тестирование и заранее объявленные исходы
# ════════════════════════════════════════════════════════════════


def trial_threshold_sigma(n_trials: int) -> float:
    """Порог на t-статистику из-за перебора: ожидаемый максимум N попыток.

    Bailey & Lopez de Prado (2014): максимум N независимых оценок при нулевой
    альфе в среднем равен

        (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N * e)),

    где gamma — постоянная Эйлера-Маскерони. В deflated_and_walkforward это же
    выражение домножается на разброс Sharpe между попытками, потому что там
    сравниваются Sharpe разных попыток; здесь ряд один, и порог выражен прямо в
    сигмах, то есть сравним с t-статистикой ряда.
    """
    if n_trials < 2:
        return 0.0
    gamma = np.euler_gamma
    return float(
        (1.0 - gamma) * stats.norm.ppf(1.0 - 1.0 / n_trials)
        + gamma * stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )


def passes_multiple_testing(t_value: float, n_trials: int = TRIALS_TOTAL) -> bool:
    """Проходит ли t-статистика порог перебора по N попыткам."""
    if not np.isfinite(t_value):
        return False
    return t_value > trial_threshold_sigma(n_trials)


def spread_survived(
    base_gross: float, neutral_gross: float, neutral_t: float, n_trials: int = TRIALS_TOTAL
) -> bool:
    """Объявленный ЗАРАНЕЕ критерий: пережил ли валовый спред нейтрализацию.

    Два условия сразу: сохранилась величина (не меньше SURVIVAL_SHARE
    исходного спреда) и сохранилась значимость (t выше порога перебора).
    Всё промежуточное — «не пережил»: порог объявлен до прогона и трактуется
    в пессимистичную сторону.
    """
    if not np.isfinite(base_gross) or base_gross <= 0:
        return False
    if not np.isfinite(neutral_gross):
        return False
    return neutral_gross >= SURVIVAL_SHARE * base_gross and passes_multiple_testing(
        neutral_t, n_trials
    )


def verdict_text(
    base_gross: float, neutral_gross: float, neutral_t: float, n_trials: int = TRIALS_TOTAL
) -> str:
    """Текст заранее объявленного исхода — с различением ПРИЧИНЫ провала.

    Критерий выживания состоит из двух условий, и они означают совершенно
    разное. Величина отвечает на содержательный вопрос «был ли валовый спред
    той самой премией за шорт карри», значимость — на статистический вопрос
    «хватает ли мощности выборки после поправки на перебор».

    Первая версия печатала одно сообщение на оба случая и на реальных данных
    выдала «спред исчез, он и есть премия за карри» при сохранившихся 81%
    величины. Это утверждение противоречило собственным числам прогона:
    провалилось только условие значимости. Смешивать эти исходы нельзя —
    из первого следует, что стратегия зарабатывала тем, за что платила,
    из второго не следует ничего, кроме нехватки истории.
    """
    if not np.isfinite(base_gross) or base_gross <= 0 or not np.isfinite(neutral_gross):
        return "ИСХОД НЕ ОПРЕДЕЛЁН: валовый спред невычислим — смотрите разбор выше."

    share = neutral_gross / base_gross
    magnitude_ok = neutral_gross >= SURVIVAL_SHARE * base_gross
    significance_ok = passes_multiple_testing(neutral_t, n_trials)
    threshold = trial_threshold_sigma(n_trials)

    if magnitude_ok and significance_ok:
        return (
            "СПРЕД ВЫЖИЛ после нейтрализации: наклон по фондированию был ИЗДЕРЖКОЙ, "
            "которую можно не платить. Проект открывается заново."
        )
    if not magnitude_ok:
        return (
            f"СПРЕД ИСЧЕЗ после нейтрализации: осталось {share:.0%} при требуемых "
            f"{SURVIVAL_SHARE:.0%}. Валовый спред И ЕСТЬ премия за шорт крипто-карри — "
            "сорт зарабатывал ровно тем, за что потом платил. Проект закрыт окончательно."
        )
    return (
        f"ВЕЛИЧИНА СПРЕДА СОХРАНИЛАСЬ ({share:.0%} при требуемых {SURVIVAL_SHARE:.0%}), "
        f"НО ЗНАЧИМОСТИ НЕ ХВАТАЕТ: t = {neutral_t:.2f} против порога {threshold:.2f} "
        f"при {n_trials} попытках. Это НЕ значит, что спред был премией за карри — "
        "наклон по фондированию объясняет лишь малую часть дисперсии (смотрите подход А). "
        "Это значит, что на доступной истории такой эффект недоказуем: "
        "решает не нейтрализация, а длина выборки и цена перебора."
    )


# ════════════════════════════════════════════════════════════════
# Прогон
# ════════════════════════════════════════════════════════════════


def _print_skips(skipped: Counter, total_dates: int) -> float:
    """Печатает разбор пропущенных дат и возвращает их долю."""
    missed = int(sum(skipped.values()))
    share = missed / total_dates if total_dates else 1.0
    print(f"пропущено дат: {missed} из {total_dates} ({share:.1%})")
    for reason, count in skipped.most_common():
        print(f"  {reason}: {count}")
    if share > MAX_SKIPPED_SHARE:
        print(
            f"  доля пропусков выше {MAX_SKIPPED_SHARE:.0%}: это уже не стратегия, "
            f"а выборочное участие в рынке"
        )
    return share


def main() -> int:
    parser = argparse.ArgumentParser(description="нейтральность по фондированию")
    parser.add_argument("--signal", default=PRIMARY_SIGNAL)
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    parser.add_argument("--trials", type=int, default=TRIALS_TOTAL)
    args = parser.parse_args()

    base_data, _ = ev.prepare()
    factor_list = list(dict.fromkeys([*fx.INDEPENDENT_FACTORS, args.signal]))
    ranked = fx.cross_sectional_rank(base_data, factor_list)
    primary = ranked.dropna(subset=[args.signal, "ret"])

    print(f"сигнал: {args.signal}, капитал: ${args.capital:,.0f}")
    print(f"наблюдений: {len(primary):,}, дат ребаланса: {primary.date.nunique()}\n")

    equal = ev.run(primary, args.signal, args.capital)

    print("=== подход А: апостериорная атрибуция (диагностика, не стратегия) ===")
    fit = funding_attribution(equal["gross"], equal["funding"])
    print(f"  недель                    {fit['недель']}")
    print(f"  alpha (очищенный спред)   {fit['alpha']:.3%} в неделю")
    print(f"  t(alpha) по Ньюи-Уэсту    {fit['t_alpha']:.2f} (лагов {fit['лагов']})")
    print(f"  beta по фондированию      {fit['beta']:.2f}, t {fit['t_beta']:.2f}")
    print(f"  R-квадрат                 {fit['r2']:.3f}")
    print(f"  доля дисперсии от фонд.   {fit['r2']:.1%}")
    print(
        f"  разложение среднего       {fit['среднее gross']:.3%} = "
        f"{fit['alpha']:.3%} (alpha) + {fit['вклад наклона']:.3%} (наклон)"
    )

    print("\n=== подход Б: торгуемая конструкция с равным фондированием ног ===")
    neutral, skipped = neutral_weekly(primary, args.signal, 1, args.capital)
    total_dates = len(neutral) + int(sum(skipped.values()))
    _print_skips(skipped, total_dates)
    if neutral.empty:
        print("нейтрализованных недель не осталось — сравнивать нечего")
        return 1

    residual = float(neutral["funding"].abs().max())
    print(f"остаточное фондирование: max |лонг - шорт| {residual:.2e} за неделю")
    print(
        f"эффективных имён в портфеле: {neutral['eff_n'].mean():.1f} "
        f"против {neutral['n'].mean():.1f} номинальных"
    )

    # Сравнение на ОДНИХ И ТЕХ ЖЕ датах: иначе разница между конструкциями
    # смешивается с разницей между выборками.
    same_dates = equal.reindex(neutral.index).dropna()
    report = pd.DataFrame(
        [
            ev.describe("равные веса, все недели", equal),
            ev.describe("равные веса, те же недели", same_dates),
            ev.describe("нейтральная по фондированию", neutral),
        ]
    )
    print(report.to_string(index=False))

    base_gross = float(same_dates["gross"].mean())
    neutral_gross = float(neutral["gross"].mean())
    gross_t = tstat(neutral["gross"])
    net_t = tstat(neutral["net"])

    print("\n=== множественное тестирование ===")
    threshold = trial_threshold_sigma(args.trials)
    reference = trial_threshold_sigma(TRIALS_REFERENCE)
    print(f"  попыток к этому моменту   {args.trials}")
    print(f"  порог Bailey-Lopez de Prado {threshold:.2f} сигмы")
    print(f"  для сравнения, при {TRIALS_REFERENCE} попытках был {reference:.2f} сигмы")
    for label, value in [
        ("alpha подхода А", fit["t_alpha"]),
        ("валовый спред подхода Б", gross_t),
        ("net подхода Б", net_t),
    ]:
        mark = "ПРОХОДИТ" if passes_multiple_testing(value, args.trials) else "НЕ проходит"
        print(f"  t({label}) = {value:.2f} — {mark} порог {threshold:.2f}")

    if base_gross > 0:
        print(
            f"\n  валовый спред: {base_gross:.3%} -> {neutral_gross:.3%} в неделю "
            f"({neutral_gross / base_gross:.0%} исходного при требуемых {SURVIVAL_SHARE:.0%})"
        )
    else:
        print(f"\n  валовый спред исходной конструкции не положителен: {base_gross:.3%}")
    print(f"\n{verdict_text(base_gross, neutral_gross, gross_t, args.trials)}")

    print("\n=== walk-forward: отбор фактора по прошлому, оценка на будущем ===", flush=True)
    candidates: dict[tuple[str, int], pd.Series] = {}
    for factor in fx.INDEPENDENT_FACTORS:
        usable = ranked.dropna(subset=[factor, "ret"])
        if usable.empty:
            continue
        for trial_sign in (1, -1):
            weekly_try, _ = neutral_weekly(usable, factor, trial_sign, args.capital)
            if len(weekly_try) >= dw.MIN_TRIAL_WEEKS:
                candidates[(factor, trial_sign)] = weekly_try["net"]
        print(f"  {factor}: посчитано", flush=True)

    if not candidates:
        print("ни одна попытка не дала достаточно длинного ряда")
        return 1

    # Цикл повторяет deflated_and_walkforward.main намеренно: там он живёт
    # внутри main, и выносить его отсюда значило бы править чужой стоп-кран.
    # Константы разбиения импортируются, чтобы расходиться они не могли.
    dates = sorted(set().union(*[set(s.index) for s in candidates.values()]))
    total = len(dates)
    block = (total - dw.MIN_TRAIN_WEEKS) // dw.N_FOLDS
    if block <= 0:
        print(f"недель всего {total} — на walk-forward не хватает")
        return 1

    oos_parts, rows = [], []
    for fold in range(dw.N_FOLDS):
        train_end = dw.MIN_TRAIN_WEEKS + fold * block
        test_start = train_end + dw.PURGE_WEEKS
        test_end = test_start + block if fold < dw.N_FOLDS - 1 else total
        if test_start >= total:
            break

        train_dates, test_dates = dates[:train_end], dates[test_start:test_end]
        in_sample = {
            k: annualized_sharpe(v.reindex(train_dates).dropna()) for k, v in candidates.items()
        }
        finite = [k for k in in_sample if np.isfinite(in_sample[k])]
        if not finite:
            continue
        picked = max(finite, key=lambda k: in_sample[k])

        oos = candidates[picked].reindex(test_dates).dropna()
        if oos.empty:
            continue
        oos_parts.append(oos)
        rows.append(
            {
                "фолд": fold + 1,
                "обучение до": f"{train_dates[-1]:%Y-%m}",
                "тест": f"{test_dates[0]:%Y-%m}..{test_dates[-1]:%Y-%m}",
                "выбран": f"{picked[0]} {picked[1]:+d}",
                "IS Sharpe": f"{in_sample[picked]:.2f}",
                "OOS нед": f"{oos.mean():.3%}",
                "OOS Sharpe": f"{annualized_sharpe(oos):.2f}",
            }
        )

    if not oos_parts:
        print("ни один фолд не дал out-of-sample выборки")
        return 1

    print(pd.DataFrame(rows).to_string(index=False))
    combined = pd.concat(oos_parts).sort_index()
    oos_sharpe = annualized_sharpe(combined)
    print(
        f"\nсклеенный OOS: недель {len(combined)}, {combined.mean():.3%}/нед, "
        f"Sharpe {oos_sharpe:.2f}, t {tstat(combined):.2f}"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    neutral.to_csv(OUT / "funding_neutral_weekly.csv", encoding="utf-8")
    combined.to_frame("net").to_csv(OUT / "funding_neutral_oos.csv", encoding="utf-8")
    print(f"\nнедельный ряд: {OUT / 'funding_neutral_weekly.csv'}")

    # Стоп-кран того же вида, что в deflated_and_walkforward: порог импортирован
    # оттуда, чтобы две ветки исследования нельзя было судить по разным меркам.
    if not np.isfinite(oos_sharpe) or oos_sharpe <= dw.MIN_OOS_SHARPE:
        print(
            f"\nСТОП-КРАН СРАБОТАЛ: net Sharpe нейтрализованной конструкции на "
            f"walk-forward OOS {oos_sharpe:.2f} <= {dw.MIN_OOS_SHARPE}. Снятие "
            f"наклона по фондированию реализуемой альфы не вернуло."
        )
        return 1

    print(
        f"\nстоп-кран не сработал: OOS Sharpe {oos_sharpe:.2f} > {dw.MIN_OOS_SHARPE} — "
        f"конструкция заслуживает отдельного прогона целиком."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
