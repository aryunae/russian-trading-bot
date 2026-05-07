"""
portfolio_env.py
================
Торговая среда (Gymnasium) для портфеля из 3 российских акций.

Акции: СБЕР (SBER), ЛУКОЙЛ (LKOH), ГАЗПРОМ (GAZP)

Пространство действий — Discrete(8):
    Каждое действие кодирует распределение капитала между акциями.
    Позиция каждой акции: 0 (не держим), +1 (держим).
    Short позиции исключены — агент решает КОГДА и ЧТО покупать,
    а не спекулирует на падении. Задача: оптимальное распределение
    капитала между активами (portfolio allocation).

    Таблица декодирования:
    Действие | SBER | LKOH | GAZP | Описание
    ---------|------|------|------|------------------
        0    |   0  |   0  |   0  | всё в кэше (hold)
        1    |  +1  |   0  |   0  | только СБЕР
        2    |   0  |  +1  |   0  | только ЛУКОЙЛ
        3    |   0  |   0  |  +1  | только ГАЗПРОМ
        4    |  +1  |  +1  |   0  | СБЕР + ЛУКОЙЛ
        5    |  +1  |   0  |  +1  | СБЕР + ГАЗПРОМ
        6    |   0  |  +1  |  +1  | ЛУКОЙЛ + ГАЗПРОМ
        7    |  +1  |  +1  |  +1  | все три (= buy-and-hold)

    Действие 7 эквивалентно стратегии buy-and-hold с равными весами.
    Если агент выбирает другие комбинации — он активно управляет портфелем.

Observation (39 признаков):
    - 11 технических признаков × 3 акции = 33
    - 3 rolling корреляции между парами акций
    - 3 текущие позиции портфеля [0, +1]

Reward:
    Взвешенная сумма доходностей по активным позициям минус издержки.
    reward = Σ(position_i × return_i) / 3 − costs

Транзакционные издержки (MOEX, мягкие):
    trading_cost = 0.0011  (0.11%: биржа 0.01% + брокер 0.05% + спред 0.05%)
    time_cost    = 0.0001  (0.01% за удержание позиции в день)

Эпизод:
    Случайный старт внутри выборки (train/val/test).
    Длина = trading_days (по умолчанию 252 — один торговый год).
    Заканчивается досрочно если NAV падает ниже 0.5 (защита от руины).
"""

import logging
import numpy as np
import pandas as pd
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    try:
        import gym
        from gym import spaces
    except ImportError:
        class _FakeEnv:
            def reset(self, seed=None, options=None): pass
        class gym:
            Env = _FakeEnv
        class spaces:
            class Discrete:
                def __init__(self, n): self.n = n
                def sample(self): return int(np.random.randint(self.n))
                def contains(self, x): return 0 <= x < self.n
            class Box:
                def __init__(self, low, high, shape, dtype=None): self.shape = shape

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Константы
# ─────────────────────────────────────────────
TICKERS = ['SBER', 'LKOH', 'GAZP']
N_ASSETS = 3

# Таблица декодирования действий → позиции
# 7 действий, каждое = вектор [pos_SBER, pos_LKOH, pos_GAZP]
# Убираем все Short, оставляем только Hold и Long
# 1. ACTION_MAP
ACTION_MAP = {
    0: [0, 0, 0],
    1: [1, 0, 0],
    2: [0, 1, 0],
    3: [0, 0, 1],
    4: [1, 1, 0],
    5: [1, 0, 1],
    6: [0, 1, 1],
    7: [1, 1, 1],
}
N_ACTIONS = len(ACTION_MAP)


# Транзакционные издержки MOEX (мягкие)
TRADING_COST_BPS = 0.0011   # 0.11% за смену позиции
TIME_COST_BPS    = 0.0001   # 0.01% за удержание в день

# Защита от руины
MIN_NAV = 0.5


# ─────────────────────────────────────────────
# DataSource — источник данных для эпизода
# ─────────────────────────────────────────────

class PortfolioDataSource:
    """
    Предоставляет данные для среды.
    На каждом шаге возвращает вектор признаков (36 штук).
    Returns хранятся отдельно — используются как market_return в симуляторе.
    """

    def __init__(self, features: pd.DataFrame, trading_days: int = 252):
        """
        Args:
            features    : DataFrame из data_loader.build_feature_matrix()
                          Колонки: SBER_returns, ..., corr_sber_gazp (36 штук)
            trading_days: длина одного эпизода в торговых днях
        """
        self.trading_days = trading_days
        self.features     = features.copy()

        # Колонки с доходностями (не нормализованы — нужны для reward)
        self.return_cols = [f"{t}_returns" for t in TICKERS]

        # Все остальные признаки (нормализованы)
        self.feature_cols = list(features.columns)

        # Минимальный и максимальный индекс для случайного старта
        self._max_offset = len(features) - trading_days - 1

        if self._max_offset <= 0:
            raise ValueError(
                f"Данных недостаточно для эпизода длиной {trading_days} дней. "
                f"Доступно: {len(features)} строк."
            )

        self.offset = 0
        self.step   = 0

        # Для observation space
        self.n_features = len(self.feature_cols)
        obs_example = self.features.iloc[0].values
        self.min_values = self.features.min().values
        self.max_values = self.features.max().values

        log.info(
            f"DataSource: {len(features)} дней, "
            f"{self.n_features} признаков, "
            f"эпизод {trading_days} дней, "
            f"возможных стартов: {self._max_offset}"
        )

    def reset(self, random_start: bool = True):
        """Выбирает случайный (или нулевой) стартовый индекс."""
        if random_start:
            self.offset = np.random.randint(0, self._max_offset)
        else:
            self.offset = 0
        self.step = 0

    def take_step(self):
        """
        Возвращает наблюдение и рыночные доходности текущего дня.

        Returns:
            obs          : np.array (n_features,) — признаки текущего дня
            market_returns: np.array (3,) — доходности [SBER, LKOH, GAZP]
            done         : bool
        """
        idx = self.offset + self.step
        row = self.features.iloc[idx]

        obs            = row[self.feature_cols].values.astype(np.float32)
        market_returns = row[self.return_cols].values.astype(np.float32)

        self.step += 1
        done = self.step >= self.trading_days

        return obs, market_returns, done


# ─────────────────────────────────────────────
# PortfolioSimulator — учёт позиций и NAV
# ─────────────────────────────────────────────

class PortfolioSimulator:
    """
    Симулирует портфель из 3 акций.
    Отслеживает NAV, позиции, издержки, доходности.
    """

    def __init__(
        self,
        steps:            int   = 252,
        trading_cost_bps: float = TRADING_COST_BPS,
        time_cost_bps:    float = TIME_COST_BPS,
    ):
        self.steps            = steps
        self.trading_cost_bps = trading_cost_bps
        self.time_cost_bps    = time_cost_bps
        self.reset()

    def reset(self):
        self.step       = 0
        self.nav        = 1.0                            # текущий NAV
        self.positions  = np.zeros(N_ASSETS)             # текущие позиции
        self.peak_nav   = 1.0                            # пик NAV (для drawdown)

        # История (для графиков и метрик)
        self.nav_history        = np.ones(self.steps)
        self.market_nav_history = np.ones(self.steps)
        self.positions_history  = np.zeros((self.steps, N_ASSETS))
        self.returns_history    = np.zeros(self.steps)
        self.costs_history      = np.zeros(self.steps)
        self.actions_history    = np.zeros(self.steps, dtype=int)
        self.market_returns_hist= np.zeros((self.steps, N_ASSETS))

        # Buy-and-hold NAV (равные веса, покупаем в начале)
        self._bh_nav = 1.0

    def take_step(self, new_positions: np.ndarray, market_returns: np.ndarray):
        """
        Обновляет портфель на один шаг.

        Args:
            new_positions  : np.array (3,) — новые позиции [-1, 0, +1]
            market_returns : np.array (3,) — доходности акций за день

        Returns:
            reward : float
            info   : dict
        """
        step = self.step
        prev_positions = self.positions.copy()

        # Изменение позиций → транзакционные издержки
        position_changes = np.abs(new_positions - prev_positions)
        trade_happened   = position_changes.sum() > 0

        trade_cost = position_changes.sum() * self.trading_cost_bps
        time_cost  = 0.0 if trade_happened else self.time_cost_bps * N_ASSETS

        total_cost = trade_cost + time_cost

        # Доходность портфеля = среднее взвешенное по позициям
        portfolio_return = np.mean(prev_positions * market_returns)
        reward = portfolio_return - total_cost

        # Обновляем NAV
        self.nav = self.nav * (1.0 + reward)
        self.peak_nav = max(self.peak_nav, self.nav)

        # Buy-and-hold (равные веса, всегда long)
        bh_return    = np.mean(market_returns)
        self._bh_nav = self._bh_nav * (1.0 + bh_return)

        # Сохраняем историю
        self.nav_history[step]         = self.nav
        self.market_nav_history[step]  = self._bh_nav
        self.positions_history[step]   = new_positions
        self.returns_history[step]     = portfolio_return
        self.costs_history[step]       = total_cost
        self.market_returns_hist[step] = market_returns

        # Обновляем позиции
        self.positions = new_positions.copy()
        self.step += 1

        info = {
            'nav':              self.nav,
            'reward':           reward,
            'portfolio_return': portfolio_return,
            'cost':             total_cost,
            'bh_nav':           self._bh_nav,
            'drawdown':         (self.nav - self.peak_nav) / self.peak_nav,
            'positions':        new_positions.copy(),
        }

        return reward, info

    def result(self) -> pd.DataFrame:
        """Возвращает историю эпизода как DataFrame."""
        n = self.step
        df = pd.DataFrame({
            'nav':            self.nav_history[:n],
            'bh_nav':         self.market_nav_history[:n],
            'portfolio_return': self.returns_history[:n],
            'cost':           self.costs_history[:n],
            'SBER_position':  self.positions_history[:n, 0],
            'LKOH_position':  self.positions_history[:n, 1],
            'GAZP_position':  self.positions_history[:n, 2],
            'SBER_return':    self.market_returns_hist[:n, 0],
            'LKOH_return':    self.market_returns_hist[:n, 1],
            'GAZP_return':    self.market_returns_hist[:n, 2],
        })
        return df


# ─────────────────────────────────────────────
# PortfolioEnv — главный класс среды
# ─────────────────────────────────────────────

class PortfolioEnv(gym.Env):
    """
    Gymnasium среда для торговли портфелем из 3 российских акций.

    Пример использования:
        from data_loader import load_and_prepare
        from portfolio_env import PortfolioEnv

        df_train, df_val, df_test, raw = load_and_prepare()
        env = PortfolioEnv(df_train, trading_days=252)

        obs, _ = env.reset()
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        features:         pd.DataFrame,
        trading_days:     int   = 252,
        trading_cost_bps: float = TRADING_COST_BPS,
        time_cost_bps:    float = TIME_COST_BPS,
        random_start:     bool  = True,
        split:            str   = 'train',   # 'train', 'val', 'test' — для логов
    ):
        """
        Args:
            features        : DataFrame из data_loader (36 признаков)
            trading_days    : длина эпизода в днях
            trading_cost_bps: издержки за сделку
            time_cost_bps   : издержки за удержание
            random_start    : случайный старт внутри выборки
            split           : название выборки (для логов)
        """
        super().__init__()

        self.trading_days     = trading_days
        self.trading_cost_bps = trading_cost_bps
        self.time_cost_bps    = time_cost_bps
        self.random_start     = random_start
        self.split            = split

        # Источник данных
        self.data_source = PortfolioDataSource(features, trading_days)

        # Симулятор
        self.simulator = PortfolioSimulator(
            steps            = trading_days,
            trading_cost_bps = trading_cost_bps,
            time_cost_bps    = time_cost_bps,
        )

        # Пространство действий: 9 дискретных
        self.action_space = spaces.Discrete(N_ACTIONS)

        # Пространство наблюдений: 36 признаков + 3 позиции = 39
        n_obs = self.data_source.n_features + N_ASSETS
        self.observation_space = spaces.Box(
            low   = -np.inf,
            high  =  np.inf,
            shape = (n_obs,),
            dtype = np.float32,
        )

        log.info(
            f"PortfolioEnv [{split}]: "
            f"action_space=Discrete({N_ACTIONS}), "
            f"obs_shape={n_obs}, "
            f"episode={trading_days} дней"
        )

    def _get_obs(self, market_obs: np.ndarray) -> np.ndarray:
        """Добавляет текущие позиции к рыночным признакам."""
        positions = self.simulator.positions.astype(np.float32)
        return np.concatenate([market_obs, positions])

    def reset(self, seed=None, options=None):
        """Сбрасывает среду, возвращает начальное наблюдение."""
        super().reset(seed=seed)

        self.data_source.reset(random_start=self.random_start)
        self.simulator.reset()

        obs, _, _ = self.data_source.take_step()
        return self._get_obs(obs), {}

    def step(self, action: int):
        """
        Выполняет действие в среде.

        Args:
            action: int [0..8] — индекс из ACTION_MAP

        Returns:
            observation : np.array (39,)
            reward      : float
            terminated  : bool — эпизод завершён нормально
            truncated   : bool — всегда False (нет лимита по времени)
            info        : dict
        """
        assert self.action_space.contains(action), \
            f"Недопустимое действие: {action}"

        # Декодируем действие в позиции
        new_positions = np.array(ACTION_MAP[action], dtype=np.float32)

        # Следующий шаг данных
        obs, market_returns, data_done = self.data_source.take_step()

        # Обновляем симулятор
        reward, info = self.simulator.take_step(new_positions, market_returns)
        info['action'] = action

        # Строим наблюдение
        observation = self._get_obs(obs)

        # Условия завершения эпизода
        nav_ruin   = self.simulator.nav < MIN_NAV
        terminated = data_done or nav_ruin

        if nav_ruin:
            reward -= 0.1   # дополнительный штраф за руину
            info['ruin'] = True

        return observation, reward, terminated, False, info

    def get_episode_result(self) -> pd.DataFrame:
        """Возвращает полную историю текущего эпизода."""
        return self.simulator.result()

    def render(self, mode='human'):
        nav = self.simulator.nav
        pos = self.simulator.positions
        step = self.simulator.step
        print(
            f"Шаг {step:4d} | NAV: {nav:.4f} | "
            f"SBER: {int(pos[0]):+d} "
            f"LKOH: {int(pos[1]):+d} "
            f"GAZP: {int(pos[2]):+d}"
        )


# ─────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────

def decode_action(action: int) -> dict:
    """Расшифровывает действие в читаемый вид."""
    pos_map = {-1: 'SHORT', 0: 'HOLD', 1: 'LONG'}
    positions = ACTION_MAP[action]
    return {
        'action': action,
        'SBER':   pos_map[positions[0]],
        'LKOH':   pos_map[positions[1]],
        'GAZP':   pos_map[positions[2]],
    }


def print_action_table():
    """Печатает таблицу всех действий."""
    print(f"{'Действие':^10} | {'SBER':^8} | {'LKOH':^8} | {'GAZP':^8}")
    print("-" * 44)
    pos_map = {-1: 'SHORT', 0: 'HOLD', 1: 'LONG'}
    for action, positions in ACTION_MAP.items():
        print(
            f"{action:^10} | "
            f"{pos_map[positions[0]]:^8} | "
            f"{pos_map[positions[1]]:^8} | "
            f"{pos_map[positions[2]]:^8}"
        )


# ─────────────────────────────────────────────
# Быстрая проверка
# ─────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')

    print("=" * 60)
    print("Тест PortfolioEnv на синтетических данных")
    print("=" * 60)

    print_action_table()
    print()

    # Генерируем синтетические данные
    np.random.seed(42)
    dates  = pd.date_range('2010-01-01', '2018-12-31', freq='B')
    n      = len(dates)
    tickers = ['SBER', 'LKOH', 'GAZP']

    cols = []
    data = {}
    for t in tickers:
        for feat in ['returns', 'ret_2', 'ret_5', 'ret_10', 'ret_21',
                     'volume_change', 'rsi', 'macd', 'atr', 'stoch', 'ultosc']:
            col = f"{t}_{feat}"
            cols.append(col)
            if feat == 'returns':
                data[col] = np.random.randn(n) * 0.015
            else:
                data[col] = np.random.randn(n)

    for pair in ['corr_sber_lkoh', 'corr_lkoh_gazp', 'corr_sber_gazp']:
        data[pair] = np.random.uniform(-1, 1, n)

    features = pd.DataFrame(data, index=dates)

    # Создаём среду
    env = PortfolioEnv(features, trading_days=252, split='test')

    # Прогоняем один эпизод случайными действиями
    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print()

    total_reward = 0
    done = False
    step = 0

    while not done:
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        if step % 50 == 0:
            env.render()

    result = env.get_episode_result()
    print(f"\nЭпизод завершён за {step} шагов")
    print(f"Итоговый NAV агента:      {result['nav'].iloc[-1]:.4f}")
    print(f"Итоговый NAV buy-and-hold: {result['bh_nav'].iloc[-1]:.4f}")
    print(f"Суммарный reward:          {total_reward:.4f}")
    print(f"Суммарные издержки:        {result['cost'].sum():.4f}")
    print("\nТест пройден успешно!")
