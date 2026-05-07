"""
metrics.py
==========
Метрики для оценки торгового агента и сравнения с бенчмарком.

Функции:
    sharpe_ratio      — риск-скорректированная доходность
    max_drawdown      — максимальная просадка
    calmar_ratio      — доходность / макс. просадка
    annual_return     — годовая доходность
    rolling_sharpe    — скользящий Sharpe (для графика)
    rolling_volatility— скользящая волатильность (для графика)
    compute_all       — все метрики сразу (для таблицы результатов)
    print_comparison  — красивая таблица агент vs buy-and-hold
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252   # торговых дней в году


# ─────────────────────────────────────────────
# Базовые метрики
# ─────────────────────────────────────────────

def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """
    Sharpe ratio — доходность / волатильность (годовая).

    Args:
        returns   : массив дневных доходностей
        risk_free : безрисковая ставка (дневная, по умолчанию 0)

    Returns:
        float — Sharpe ratio (аннуализированный)

    Интерпретация:
        < 0    — хуже безрисковой
        0–0.5  — слабо
        0.5–1  — приемлемо
        1–2    — хорошо
        > 2    — отлично
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2:
        return 0.0

    excess = returns - risk_free
    std    = np.std(excess, ddof=1)

    if std < 1e-10:
        return 0.0

    return float(np.mean(excess) / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(navs: np.ndarray) -> float:
    """
    Максимальная просадка — худшее падение от пика (в долях).

    Args:
        navs : массив значений NAV (начинается с 1.0)

    Returns:
        float — отрицательное число, например -0.35 означает просадку 35%

    Пример:
        NAV вырос до 1.4, потом упал до 0.91 → drawdown = (0.91-1.4)/1.4 = -35%
    """
    navs = np.asarray(navs, dtype=np.float64)
    if len(navs) < 2:
        return 0.0

    peak      = np.maximum.accumulate(navs)
    drawdowns = (navs - peak) / peak

    return float(drawdowns.min())


def calmar_ratio(navs: np.ndarray) -> float:
    """
    Calmar ratio — годовая доходность / |макс. просадка|.

    Args:
        navs : массив значений NAV

    Returns:
        float — Calmar ratio

    Интерпретация:
        < 0.5  — слабо
        0.5–1  — приемлемо
        > 1    — хорошо (агент зарабатывает больше, чем теряет в худший период)
    """
    navs = np.asarray(navs, dtype=np.float64)
    if len(navs) < 2:
        return 0.0

    returns = np.diff(navs) / navs[:-1]
    ann_ret = annual_return(returns)
    mdd     = abs(max_drawdown(navs))

    if mdd < 1e-10:
        return 0.0

    return float(ann_ret / mdd)


def annual_return(returns: np.ndarray) -> float:
    """
    Годовая доходность (CAGR-стиль).

    Args:
        returns : массив дневных доходностей

    Returns:
        float — годовая доходность, например 0.15 = 15%
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 1:
        return 0.0

    total_return = np.prod(1 + returns)
    n_years      = len(returns) / TRADING_DAYS_PER_YEAR

    if n_years < 1e-10 or total_return <= 0:
        return 0.0

    return float(total_return ** (1 / n_years) - 1)


def annual_volatility(returns: np.ndarray) -> float:
    """
    Годовая волатильность (стандартное отклонение доходностей).

    Args:
        returns : массив дневных доходностей

    Returns:
        float — годовая волатильность, например 0.20 = 20%
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2:
        return 0.0

    return float(np.std(returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def win_rate(returns: np.ndarray) -> float:
    """
    Доля прибыльных дней.

    Returns:
        float — от 0 до 1, например 0.55 = 55% прибыльных дней
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) == 0:
        return 0.0

    return float(np.mean(returns > 0))


def profit_factor(returns: np.ndarray) -> float:
    """
    Profit factor — сумма прибылей / сумма убытков.

    Returns:
        float — > 1 значит агент зарабатывает больше чем теряет
    """
    returns = np.asarray(returns, dtype=np.float64)
    gains  = returns[returns > 0].sum()
    losses = np.abs(returns[returns < 0].sum())

    if losses < 1e-10:
        return float('inf') if gains > 0 else 0.0

    return float(gains / losses)


# ─────────────────────────────────────────────
# Скользящие метрики (для графиков)
# ─────────────────────────────────────────────

def rolling_sharpe(returns: np.ndarray, window: int = 63) -> pd.Series:
    """
    Скользящий Sharpe ratio.

    Args:
        returns : массив дневных доходностей
        window  : окно в торговых днях (63 = ~квартал)

    Returns:
        pd.Series — скользящий Sharpe (аннуализированный)
    """
    s = pd.Series(returns, dtype=np.float64)
    roll_mean = s.rolling(window).mean()
    roll_std  = s.rolling(window).std(ddof=1)

    sharpe = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    return sharpe


def rolling_volatility(returns: np.ndarray, window: int = 21) -> pd.Series:
    """
    Скользящая волатильность.

    Args:
        returns : массив дневных доходностей
        window  : окно в торговых днях (21 = ~месяц)

    Returns:
        pd.Series — скользящая волатильность (аннуализированная)
    """
    s = pd.Series(returns, dtype=np.float64)
    return s.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)


def drawdown_series(navs: np.ndarray) -> np.ndarray:
    """
    Временной ряд просадок (для графика drawdown).

    Args:
        navs : массив NAV

    Returns:
        np.ndarray — просадка в каждый момент времени (отрицательные значения)
    """
    navs  = np.asarray(navs, dtype=np.float64)
    peak  = np.maximum.accumulate(navs)
    return (navs - peak) / peak


# ─────────────────────────────────────────────
# Сводная таблица метрик
# ─────────────────────────────────────────────

def compute_all(
    returns:     np.ndarray,
    navs:        np.ndarray,
    bh_returns:  np.ndarray = None,
    bh_navs:     np.ndarray = None,
    label:       str        = 'Агент',
) -> dict:
    """
    Считает все метрики для агента и (опционально) buy-and-hold.

    Args:
        returns    : дневные доходности агента
        navs       : NAV агента
        bh_returns : дневные доходности buy-and-hold (опционально)
        bh_navs    : NAV buy-and-hold (опционально)
        label      : название стратегии

    Returns:
        dict с метриками агента и бенчмарка
    """
    result = {
        f'{label}_sharpe':      sharpe_ratio(returns),
        f'{label}_calmar':      calmar_ratio(navs),
        f'{label}_max_dd':      max_drawdown(navs),
        f'{label}_annual_ret':  annual_return(returns),
        f'{label}_annual_vol':  annual_volatility(returns),
        f'{label}_win_rate':    win_rate(returns),
        f'{label}_profit_factor': profit_factor(returns),
        f'{label}_final_nav':   navs[-1] if len(navs) > 0 else 1.0,
    }

    if bh_returns is not None and bh_navs is not None:
        result.update({
            'BH_sharpe':      sharpe_ratio(bh_returns),
            'BH_calmar':      calmar_ratio(bh_navs),
            'BH_max_dd':      max_drawdown(bh_navs),
            'BH_annual_ret':  annual_return(bh_returns),
            'BH_annual_vol':  annual_volatility(bh_returns),
            'BH_win_rate':    win_rate(bh_returns),
            'BH_final_nav':   bh_navs[-1] if len(bh_navs) > 0 else 1.0,
        })

    return result


def print_comparison(
    agent_returns:  np.ndarray,
    agent_navs:     np.ndarray,
    bh_returns:     np.ndarray,
    bh_navs:        np.ndarray,
    split_name:     str = 'Test',
) -> pd.DataFrame:
    """
    Печатает сравнительную таблицу агент vs buy-and-hold.
    Возвращает DataFrame для дальнейшего использования.

    Args:
        agent_returns  : дневные доходности агента
        agent_navs     : NAV агента
        bh_returns     : дневные доходности buy-and-hold
        bh_navs        : NAV buy-and-hold
        split_name     : название выборки ('Train', 'Val', 'Test')

    Returns:
        pd.DataFrame — таблица с метриками
    """
    metrics = {
        'Метрика': [
            'Sharpe Ratio',
            'Calmar Ratio',
            'Max Drawdown',
            'Годовая доходность',
            'Годовая волатильность',
            'Win Rate',
            'Profit Factor',
            'Финальный NAV',
        ],
        'Агент (DDQN)': [
            f"{sharpe_ratio(agent_returns):.4f}",
            f"{calmar_ratio(agent_navs):.4f}",
            f"{max_drawdown(agent_navs):.2%}",
            f"{annual_return(agent_returns):.2%}",
            f"{annual_volatility(agent_returns):.2%}",
            f"{win_rate(agent_returns):.2%}",
            f"{profit_factor(agent_returns):.4f}",
            f"{agent_navs[-1]:.4f}",
        ],
        'Buy & Hold': [
            f"{sharpe_ratio(bh_returns):.4f}",
            f"{calmar_ratio(bh_navs):.4f}",
            f"{max_drawdown(bh_navs):.2%}",
            f"{annual_return(bh_returns):.2%}",
            f"{annual_volatility(bh_returns):.2%}",
            f"{win_rate(bh_returns):.2%}",
            f"{profit_factor(bh_returns):.4f}",
            f"{bh_navs[-1]:.4f}",
        ],
    }

    df = pd.DataFrame(metrics)

    print(f"\n{'═'*55}")
    print(f"  Результаты [{split_name}]")
    print(f"{'═'*55}")
    print(df.to_string(index=False))
    print(f"{'═'*55}")

    # Итог
    agent_sharpe = sharpe_ratio(agent_returns)
    bh_sharpe    = sharpe_ratio(bh_returns)
    agent_nav    = agent_navs[-1]
    bh_nav       = bh_navs[-1]

    print(f"\nВывод:")
    if agent_sharpe > bh_sharpe:
        print(f"  ✓ Агент превосходит buy-and-hold по Sharpe "
              f"({agent_sharpe:.4f} vs {bh_sharpe:.4f})")
    else:
        print(f"  ✗ Buy-and-hold лучше по Sharpe "
              f"({bh_sharpe:.4f} vs {agent_sharpe:.4f})")

    if agent_nav > bh_nav:
        print(f"  ✓ Агент превосходит buy-and-hold по NAV "
              f"({agent_nav:.4f} vs {bh_nav:.4f})")
    else:
        print(f"  ✗ Buy-and-hold лучше по NAV "
              f"({bh_nav:.4f} vs {agent_nav:.4f})")

    if abs(max_drawdown(agent_navs)) < abs(max_drawdown(bh_navs)):
        print(f"  ✓ Агент имеет меньшую просадку "
              f"({max_drawdown(agent_navs):.2%} vs {max_drawdown(bh_navs):.2%})")

    return df


# ─────────────────────────────────────────────
# Быстрая проверка
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("Тест metrics.py")
    print("=" * 60)

    np.random.seed(42)
    n = 252

    # Синтетический агент — слабо положительная доходность
    agent_returns = np.random.randn(n) * 0.01 + 0.0003
    agent_navs    = np.cumprod(1 + agent_returns)
    agent_navs    = np.insert(agent_navs, 0, 1.0)

    # Buy-and-hold — чуть случайнее
    bh_returns = np.random.randn(n) * 0.015 + 0.0002
    bh_navs    = np.cumprod(1 + bh_returns)
    bh_navs    = np.insert(bh_navs, 0, 1.0)

    print(f"Sharpe (агент):       {sharpe_ratio(agent_returns):.4f}")
    print(f"Sharpe (B&H):         {sharpe_ratio(bh_returns):.4f}")
    print(f"Max Drawdown (агент): {max_drawdown(agent_navs):.2%}")
    print(f"Max Drawdown (B&H):   {max_drawdown(bh_navs):.2%}")
    print(f"Calmar (агент):       {calmar_ratio(agent_navs):.4f}")
    print(f"Calmar (B&H):         {calmar_ratio(bh_navs):.4f}")
    print(f"Годовая доход. (агент): {annual_return(agent_returns):.2%}")
    print(f"Win rate (агент):     {win_rate(agent_returns):.2%}")
    print(f"Profit factor (агент):{profit_factor(agent_returns):.4f}")

    # Rolling метрики
    rs = rolling_sharpe(agent_returns, window=63)
    rv = rolling_volatility(agent_returns, window=21)
    dd = drawdown_series(agent_navs)
    print(f"\nRolling Sharpe (последние 5): {rs.dropna().tail(5).values.round(3)}")
    print(f"Rolling Vol    (последние 5): {rv.dropna().tail(5).values.round(4)}")
    print(f"Drawdown series min: {dd.min():.4f}")

    # Полная таблица
    print_comparison(agent_returns, agent_navs, bh_returns, bh_navs, 'Test')

    print("\nТест пройден успешно!")
