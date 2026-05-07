"""
data_loader.py
==============
Загрузка исторических данных по российским акциям с Московской биржи (MOEX).

Тикеры:
    SBER  — Сбербанк
    LKOH  — ЛУКОЙЛ
    GAZP  — Газпром

Период: 2010-01-01 — 2020-12-31

Разбивка:
    Train : 2014-01-01 — 2017-12-31  (~70%)
    Val   : 2018-01-01 — 2018-12-31  (~15%)
    Test  : 2019-01-01 — 2020-12-31  (~15%)

Признаки на каждую акцию (11 штук):
    returns, ret_2, ret_5, ret_10, ret_21,
    rsi, macd, atr, stoch, ultosc, volume_change

Общие признаки (3 штуки):
    corr_sber_lkoh, corr_lkoh_gazp, corr_sber_gazp  — rolling 21 день

Итого в observation: 11×3 + 3 = 36 признаков + 3 текущие позиции = 39
"""

import os
import logging
import requests
import numpy as np
import pandas as pd
from sklearn.preprocessing import scale

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Константы
# ─────────────────────────────────────────────
TICKERS    = ['SBER', 'LKOH', 'GAZP']
START_DATE = '2010-01-01'
END_DATE   = '2020-12-31'

TRAIN_END  = '2017-12-31'   # train 2014–2017 (~870 дней)
VAL_START  = '2018-01-01'
VAL_END    = '2018-12-31'   # val 2018
TEST_START = '2019-01-01'   # test 


CACHE_DIR  = './data_cache'
CORR_WINDOW = 21   # дней для rolling correlation


# ─────────────────────────────────────────────
# 1. Загрузка с MOEX ISS API
# ─────────────────────────────────────────────

def fetch_moex_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Загружает дневные OHLCV данные одного тикера с MOEX ISS API.
    Возвращает DataFrame с колонками: open, high, low, close, volume.
    Индекс — pd.DatetimeIndex.
    """
    url = (
        f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR"
        f"/securities/{ticker}/candles.json"
    )
    all_rows = []
    start_idx = 0
    page_size = 500

    log.info(f"Загружаю {ticker} с MOEX ({start} — {end})...")

    while True:
        params = {
            'from':     start,
            'till':     end,
            'interval': 24,       # дневные свечи
            'start':    start_idx,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            log.error(f"Ошибка при загрузке {ticker}: {e}")
            raise

        candles = data.get('candles', {})
        columns = candles.get('columns', [])
        rows    = candles.get('data', [])

        if not rows:
            break

        df_page = pd.DataFrame(rows, columns=columns)
        all_rows.append(df_page)
        start_idx += page_size

        if len(rows) < page_size:
            break

    if not all_rows:
        raise ValueError(f"Нет данных для {ticker} за период {start}–{end}")

    df = pd.concat(all_rows, ignore_index=True)

    # Переименовываем и чистим
    df = df.rename(columns={
        'begin': 'date',
        'open':  'open',
        'high':  'high',
        'low':   'low',
        'close': 'close',
        'volume': 'volume',
    })

    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    df = df[['open', 'high', 'low', 'close', 'volume']]
    df = df[~df.index.duplicated(keep='first')]

    log.info(f"  {ticker}: загружено {len(df)} торговых дней")
    return df


def load_all_tickers(
    tickers:    list = TICKERS,
    start:      str  = START_DATE,
    end:        str  = END_DATE,
    cache_dir:  str  = CACHE_DIR,
    force_reload: bool = False,
) -> dict:
    """
    Загружает данные для всех тикеров.
    Кэширует в CSV — повторный вызов читает из файла.

    Returns:
        dict {ticker: pd.DataFrame}
    """
    os.makedirs(cache_dir, exist_ok=True)
    result = {}

    for ticker in tickers:
        cache_path = os.path.join(cache_dir, f"{ticker}_{start}_{end}.csv")

        if os.path.exists(cache_path) and not force_reload:
            log.info(f"Читаю {ticker} из кэша: {cache_path}")
            df = pd.read_csv(cache_path, index_col='date', parse_dates=True)
        else:
            df = fetch_moex_ticker(ticker, start, end)
            df.to_csv(cache_path)
            log.info(f"Сохранил {ticker} в кэш: {cache_path}")

        result[ticker] = df

    return result


# ─────────────────────────────────────────────
# 2. Технические признаки
# ─────────────────────────────────────────────

def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI без talib — через EMA gains/losses."""
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_macd_signal(series: pd.Series) -> pd.Series:
    """MACD signal line (сигнальная линия = медленная EMA разницы)."""
    ema12  = series.ewm(span=12, adjust=False).mean()
    ema26  = series.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return signal


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _compute_stoch(high: pd.Series, low: pd.Series, close: pd.Series,
                   k: int = 14, d: int = 3) -> pd.Series:
    """Stochastic oscillator — возвращает %D - %K."""
    lowest_low   = low.rolling(k).min()
    highest_high = high.rolling(k).max()
    pct_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    pct_d = pct_k.rolling(d).mean()
    return pct_d - pct_k


def _compute_ultosc(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Ultimate Oscillator (упрощённая версия без talib)."""
    prev_close = close.shift(1)
    bp = close - pd.concat([low, prev_close], axis=1).min(axis=1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    avg7  = bp.rolling(7).sum()  / tr.rolling(7).sum()
    avg14 = bp.rolling(14).sum() / tr.rolling(14).sum()
    avg28 = bp.rolling(28).sum() / tr.rolling(28).sum()
    ultosc = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
    return ultosc


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет технические признаки к OHLCV DataFrame.
    Возвращает DataFrame только с признаками (без OHLCV).

    Колонки результата:
        returns, ret_2, ret_5, ret_10, ret_21,
        rsi, macd, atr, stoch, ultosc, volume_change
    """
    out = pd.DataFrame(index=df.index)

    # Доходности
    out['returns']      = df['close'].pct_change()
    out['ret_2']        = df['close'].pct_change(2)
    out['ret_5']        = df['close'].pct_change(5)
    out['ret_10']       = df['close'].pct_change(10)
    out['ret_21']       = df['close'].pct_change(21)

    # Объём
    out['volume_change'] = df['volume'].pct_change()

    # Технические индикаторы
    out['rsi']    = _compute_rsi(df['close'])
    out['macd']   = _compute_macd_signal(df['close'])
    out['atr']    = _compute_atr(df['high'], df['low'], df['close'])
    out['stoch']  = _compute_stoch(df['high'], df['low'], df['close'])
    out['ultosc'] = _compute_ultosc(df['high'], df['low'], df['close'])

    # Убираем inf и nan
    out = out.replace([np.inf, -np.inf], np.nan)

    return out


# ─────────────────────────────────────────────
# 3. Корреляции между акциями
# ─────────────────────────────────────────────

def compute_rolling_correlations(
    raw_data: dict,
    window: int = CORR_WINDOW,
) -> pd.DataFrame:
    """
    Считает rolling correlation (window дней) для трёх пар акций.

    Returns:
        DataFrame с колонками: corr_sber_lkoh, corr_lkoh_gazp, corr_sber_gazp
    """
    returns = pd.DataFrame({
        ticker: raw_data[ticker]['close'].pct_change()
        for ticker in TICKERS
    })

    corr_df = pd.DataFrame(index=returns.index)
    corr_df['corr_sber_lkoh'] = returns['SBER'].rolling(window).corr(returns['LKOH'])
    corr_df['corr_lkoh_gazp'] = returns['LKOH'].rolling(window).corr(returns['GAZP'])
    corr_df['corr_sber_gazp'] = returns['SBER'].rolling(window).corr(returns['GAZP'])

    return corr_df


# ─────────────────────────────────────────────
# 4. Нормализация и сборка
# ─────────────────────────────────────────────

def build_feature_matrix(
    raw_data: dict,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Собирает итоговую матрицу признаков для всех трёх акций.

    Структура колонок:
        SBER_returns, SBER_ret_2, ..., SBER_ultosc,   (11 штук)
        LKOH_returns, LKOH_ret_2, ..., LKOH_ultosc,   (11 штук)
        GAZP_returns, GAZP_ret_2, ..., GAZP_ultosc,   (11 штук)
        corr_sber_lkoh, corr_lkoh_gazp, corr_sber_gazp  (3 штуки)
        ──────────────────────────────────────────────
        Итого: 36 признаков (+ 3 позиции добавляет среда)

    Returns:
        pd.DataFrame — только строки без NaN, выровненные по общим датам
    """
    feature_dfs = {}
    for ticker in TICKERS:
        feat = add_features(raw_data[ticker])
        feat.columns = [f"{ticker}_{col}" for col in feat.columns]
        feature_dfs[ticker] = feat

    # Корреляции
    corr_df = compute_rolling_correlations(raw_data)

    # Объединяем
    combined = pd.concat(list(feature_dfs.values()) + [corr_df], axis=1)

    # Выравниваем по общим датам (пересечение торговых дней)
    combined = combined.dropna()

    # Сохраняем returns отдельно (не нормализуем — нужны как reward)
    return_cols = [f"{t}_returns" for t in TICKERS]
    raw_returns = combined[return_cols].copy()

    if normalize:
        # Нормализуем все колонки кроме returns
        feature_cols = [c for c in combined.columns if c not in return_cols]
        combined[feature_cols] = scale(combined[feature_cols])

    # Returns кладём ненормализованными обратно
    combined[return_cols] = raw_returns

    log.info(f"Матрица признаков: {combined.shape[0]} торговых дней, {combined.shape[1]} признаков")
    log.info(f"Период: {combined.index[0].date()} — {combined.index[-1].date()}")

    return combined


# ─────────────────────────────────────────────
# 5. Train / Val / Test split
# ─────────────────────────────────────────────

def split_data(features: pd.DataFrame) -> tuple:
    """
    Разбивает матрицу признаков на train / val / test по времени.

    Returns:
        (df_train, df_val, df_test)
    """
    df_train = features[features.index <= TRAIN_END]
    df_val   = features[(features.index >= VAL_START) & (features.index <= VAL_END)]
    df_test  = features[features.index >= TEST_START]

    log.info(f"Train : {df_train.index[0].date()} — {df_train.index[-1].date()} ({len(df_train)} дней)")
    log.info(f"Val   : {df_val.index[0].date()}   — {df_val.index[-1].date()}   ({len(df_val)} дней)")
    log.info(f"Test  : {df_test.index[0].date()}  — {df_test.index[-1].date()}  ({len(df_test)} дней)")

    return df_train, df_val, df_test


# ─────────────────────────────────────────────
# 6. Главная функция — всё вместе
# ─────────────────────────────────────────────

def load_and_prepare(
    tickers:      list = TICKERS,
    start:        str  = START_DATE,
    end:          str  = END_DATE,
    cache_dir:    str  = CACHE_DIR,
    normalize:    bool = True,
    force_reload: bool = False,
) -> tuple:
    """
    Полный pipeline: загрузка → признаки → нормализация → split.

    Returns:
        (df_train, df_val, df_test, raw_data)
        raw_data — исходные OHLCV для каждого тикера (нужны для бенчмарка)

    Пример использования:
        df_train, df_val, df_test, raw = load_and_prepare()
        env_train = PortfolioEnv(df_train, split='train')
        env_val   = PortfolioEnv(df_val,   split='val')
        env_test  = PortfolioEnv(df_test,  split='test')
    """
    # Шаг 1: загрузка
    raw_data = load_all_tickers(tickers, start, end, cache_dir, force_reload)

    # Шаг 2: признаки + нормализация
    features = build_feature_matrix(raw_data, normalize=normalize)

    # Шаг 3: split
    df_train, df_val, df_test = split_data(features)

    return df_train, df_val, df_test, raw_data


# ─────────────────────────────────────────────
# 7. Быстрая проверка при запуске напрямую
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("Загрузка данных с MOEX...")
    print("=" * 60)

    df_train, df_val, df_test, raw = load_and_prepare()

    print(f"\nКолонки ({len(df_train.columns)} штук):")
    for i, col in enumerate(df_train.columns):
        print(f"  {i+1:2d}. {col}")

    print(f"\nПример первых строк train:")
    print(df_train.head(3).to_string())

    print(f"\nСтатистика по train:")
    print(df_train.describe().round(3).to_string())

    print("\nГотово! Данные загружены и разбиты на train/val/test.")
