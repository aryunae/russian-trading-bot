"""
ddqn_agent.py
=============
Dueling Double DQN агент для управления портфелем из 3 акций.

Архитектура сети:
    Входной слой (39 признаков)
        │
        ├── Ветка SBER  : Dense(64) + BatchNorm + ReLU
        ├── Ветка LKOH  : Dense(64) + BatchNorm + ReLU
        └── Ветка GAZP  : Dense(64) + BatchNorm + ReLU
                │
            Concat(192) + позиции(3) = 195
                │
            Dense(256) + ReLU + Dropout(0.1)
            Dense(128) + ReLU
                │
        ┌───────────────┐
        │               │
    Value V(s)    Advantage A(s,a)
    Dense(64→1)   Dense(64→9)
        │               │
        └───────────────┘
         Q = V + (A − mean(A))
              │
          9 Q-значений

Особенности:
    - Dueling architecture  : стабильнее обучение, лучше оценка состояний
    - Double DQN            : устраняет переоценку Q-значений
    - Раздельные ветки      : сеть видит корреляции между акциями
    - Prioritized Replay    : упрощённая версия (без дерева сумм)
    - BatchNorm             : ускоряет сходимость
    - Epsilon decay         : медленное затухание — агент дольше исследует

Гиперпараметры подобраны для ~500 эпизодов / ~10 часов обучения.
"""

import os
import logging
import numpy as np
import collections
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Гиперпараметры по умолчанию
# ─────────────────────────────────────────────
DEFAULT_CONFIG = {
    # Replay buffer
    'buffer_size':    50_000,   # размер буфера опыта
    'batch_size':     128,      # размер мини-батча

    # Обучение
    'lr':             3e-4,     # learning rate (Adam)
    'gamma':          0.99,     # дисконт-фактор
    'tau':            1e-3,     # мягкое обновление целевой сети

    # Exploration
    'epsilon_start':  1.0,      # начальная epsilon (100% случайных действий)
    'epsilon_end':    0.05,     # минимальная epsilon
    'epsilon_decay':  0.995,    # множитель после каждого эпизода
                                # при 500 эп: 0.995^500 ≈ 0.08 → достигнет ~0.08

    # Целевая сеть
    'update_target_every': 10,  # обновлять целевую сеть каждые N эпизодов

    # Архитектура
    'branch_size':    64,       # размер веток на каждую акцию
    'hidden_size':    256,      # размер общего скрытого слоя
    'dropout':        0.1,      # dropout для регуляризации

    # Early stopping
    'patience':       50,       # эпизодов без улучшения на val → стоп
    'val_every':      50,       # проверять val каждые N эпизодов
}

N_ASSETS  = 3
N_ACTIONS = 8
OBS_SIZE  = 39   # 36 признаков + 3 позиции


# ─────────────────────────────────────────────
# 1. Нейронная сеть — Dueling DDQN
# ─────────────────────────────────────────────

class DuelingPortfolioNet(nn.Module):
    """
    Dueling DQN с раздельными ветками на каждую акцию.

    Входной вектор (39):
        [0:11]   — признаки SBER
        [11:22]  — признаки LKOH
        [22:33]  — признаки GAZP
        [33:36]  — корреляции между парами
        [36:39]  — текущие позиции [-1, 0, +1]
    """

    def __init__(
        self,
        obs_size:    int = OBS_SIZE,
        n_actions:   int = N_ACTIONS,
        branch_size: int = 64,
        hidden_size: int = 256,
        dropout:     float = 0.1,
    ):
        super().__init__()

        self.obs_size  = obs_size
        self.n_actions = n_actions

        # Индексы признаков каждой акции (11 признаков на акцию)
        self.sber_idx = list(range(0,  11))
        self.lkoh_idx = list(range(11, 22))
        self.gazp_idx = list(range(22, 33))
        # Корреляции + позиции идут в общий слой напрямую
        self.common_idx = list(range(33, 39))   # 3 корр + 3 позиции

        # Раздельные ветки на каждую акцию
        self.branch_sber = self._make_branch(11, branch_size)
        self.branch_lkoh = self._make_branch(11, branch_size)
        self.branch_gazp = self._make_branch(11, branch_size)

        # Размер после concat: 3 ветки × branch_size + common_idx
        concat_size = branch_size * 3 + len(self.common_idx)

        # Общий скрытый слой
        self.shared = nn.Sequential(
            nn.Linear(concat_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
        )

        # Value stream: V(s) → скаляр
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Advantage stream: A(s,a) → вектор [n_actions]
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

        # Инициализация весов
        self._init_weights()

    def _make_branch(self, in_size: int, out_size: int) -> nn.Sequential:
        """Ветка для одной акции: Linear → BatchNorm → ReLU."""
        return nn.Sequential(
            nn.Linear(in_size, out_size),
            nn.BatchNorm1d(out_size),
            nn.ReLU(),
        )

    def _init_weights(self):
        """Xavier инициализация для стабильного старта."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 39) — батч наблюдений

        Returns:
            q_values: (batch, 9) — Q-значения для каждого действия
        """
        # Раздельные ветки
        sber_out = self.branch_sber(x[:, self.sber_idx])
        lkoh_out = self.branch_lkoh(x[:, self.lkoh_idx])
        gazp_out = self.branch_gazp(x[:, self.gazp_idx])
        common   = x[:, self.common_idx]

        # Объединяем
        merged = torch.cat([sber_out, lkoh_out, gazp_out, common], dim=1)

        # Общий слой
        shared = self.shared(merged)

        # Dueling: V(s) + (A(s,a) - mean(A))
        value     = self.value_stream(shared)               # (batch, 1)
        advantage = self.advantage_stream(shared)            # (batch, 9)
        q_values  = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


# ─────────────────────────────────────────────
# 2. Replay Buffer
# ─────────────────────────────────────────────

class ReplayBuffer:
    """
    Буфер воспроизведения опыта (Experience Replay).
    Хранит переходы (s, a, r, s', done).
    Упрощённая версия без дерева приоритетов — стандартная случайная выборка.
    """

    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

    @property
    def is_ready(self, batch_size: int = 128):
        return len(self.buffer) >= batch_size


# ─────────────────────────────────────────────
# 3. DDQN Агент
# ─────────────────────────────────────────────

class DDQNAgent:
    """
    Double Dueling DQN агент для управления портфелем.

    Пример использования:
        agent = DDQNAgent()
        obs, _ = env.reset()
        action = agent.select_action(obs)
        next_obs, reward, done, _, info = env.step(action)
        agent.store(obs, action, reward, next_obs, done)
        loss = agent.learn()
    """

    def __init__(self, config: dict = None, device: str = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

        # Устройство: GPU если есть, иначе CPU
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        log.info(f"DDQNAgent: устройство = {self.device}")

        # Основная и целевая сети
        self.online_net = DuelingPortfolioNet(
            branch_size = self.cfg['branch_size'],
            hidden_size = self.cfg['hidden_size'],
            dropout     = self.cfg['dropout'],
        ).to(self.device)

        self.target_net = DuelingPortfolioNet(
            branch_size = self.cfg['branch_size'],
            hidden_size = self.cfg['hidden_size'],
            dropout     = self.cfg['dropout'],
        ).to(self.device)

        # Синхронизируем веса
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Оптимизатор
        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=self.cfg['lr'],
        )

        # Scheduler: уменьшаем lr если нет прогресса
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',       # максимизируем Sharpe
            factor=0.5,
            patience=30,
        )

        # Replay buffer
        self.buffer = ReplayBuffer(self.cfg['buffer_size'])

        # Epsilon
        self.epsilon = self.cfg['epsilon_start']

        # Счётчики
        self.episode    = 0
        self.total_steps = 0

        # История обучения (для графиков)
        self.train_rewards   = []
        self.val_sharpes     = []
        self.val_episodes    = []
        self.losses          = []
        self.epsilon_history = []

        # Early stopping
        self.best_val_sharpe  = -np.inf
        self.best_model_state = None
        self.patience_counter = 0

        log.info(
            f"DDQNAgent создан: "
            f"параметров = {sum(p.numel() for p in self.online_net.parameters()):,}"
        )

    # ── Выбор действия ──────────────────────

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Epsilon-greedy выбор действия.

        Args:
            state  : np.array (39,)
            greedy : если True — всегда выбирает лучшее действие (для val/test)

        Returns:
            action : int [0..8]
        """
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, N_ACTIONS - 1)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.online_net.eval()
        with torch.no_grad():
            q_values = self.online_net(state_t)
        self.online_net.train()

        return q_values.argmax(dim=1).item()

    # ── Сохранение опыта ────────────────────

    def store(self, state, action, reward, next_state, done):
        """Сохраняет переход в replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1

    # ── Обучение на батче ───────────────────

    def learn(self) -> float | None:
        """
        Одна итерация обучения.
        Возвращает значение loss или None если буфер ещё мал.
        """
        if len(self.buffer) < self.cfg['batch_size']:
            return None

        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.cfg['batch_size'])

        # Переводим в тензоры
        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # ── Double DQN ──
        # 1. Online сеть выбирает лучшее действие для следующего состояния
        self.online_net.eval()
        with torch.no_grad():
            next_actions = self.online_net(next_states_t).argmax(dim=1)
        self.online_net.train()

        # 2. Целевая сеть оценивает выбранное действие
        with torch.no_grad():
            next_q = self.target_net(next_states_t)
            next_q_values = next_q.gather(1, next_actions.unsqueeze(1)).squeeze(1)

        # TD target
        targets = rewards_t + self.cfg['gamma'] * next_q_values * (1 - dones_t)

        # Текущие Q-значения
        current_q = self.online_net(states_t)
        current_q_values = current_q.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Huber loss (устойчивее к выбросам чем MSE)
        loss = F.smooth_l1_loss(current_q_values, targets.detach())

        # Шаг оптимизатора
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — стабилизирует обучение
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    # ── Мягкое обновление целевой сети ─────

    def soft_update_target(self):
        """Полиак-усреднение: target = τ·online + (1-τ)·target."""
        tau = self.cfg['tau']
        for online_p, target_p in zip(
            self.online_net.parameters(),
            self.target_net.parameters()
        ):
            target_p.data.copy_(
                tau * online_p.data + (1 - tau) * target_p.data
            )

    # ── Decay epsilon ────────────────────────

    def decay_epsilon(self):
        """Уменьшаем epsilon после каждого эпизода."""
        self.epsilon = max(
            self.cfg['epsilon_end'],
            self.epsilon * self.cfg['epsilon_decay'],
        )

    # ── Сохранение / загрузка ───────────────

    def save(self, path: str):
        """Сохраняет веса модели."""
        torch.save({
            'online_net':  self.online_net.state_dict(),
            'target_net':  self.target_net.state_dict(),
            'optimizer':   self.optimizer.state_dict(),
            'epsilon':     self.epsilon,
            'episode':     self.episode,
            'config':      self.cfg,
        }, path)
        log.info(f"Модель сохранена: {path}")

    def load(self, path: str):
        """Загружает веса модели."""
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint['online_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.episode = checkpoint['episode']
        log.info(f"Модель загружена: {path} (эпизод {self.episode})")

    def save_best(self):
        """Запоминает лучшие веса в памяти (для early stopping)."""
        self.best_model_state = {
            k: v.cpu().clone()
            for k, v in self.online_net.state_dict().items()
        }

    def restore_best(self):
        """Восстанавливает лучшие веса."""
        if self.best_model_state is not None:
            self.online_net.load_state_dict(self.best_model_state)
            log.info("Восстановлены лучшие веса модели.")


# ─────────────────────────────────────────────
# 4. Цикл обучения
# ─────────────────────────────────────────────

def train(
    agent:      DDQNAgent,
    env_train,
    env_val,
    n_episodes: int = 500,
    save_path:  str = './best_model.pt',
    verbose:    bool = True,
) -> dict:
    """
    Главный цикл обучения с early stopping по Sharpe на val.

    Args:
        agent      : DDQNAgent
        env_train  : PortfolioEnv (train split)
        env_val    : PortfolioEnv (val split, random_start=False)
        n_episodes : количество эпизодов обучения
        save_path  : путь для сохранения лучшей модели
        verbose    : печатать прогресс

    Returns:
        history : dict с историей обучения
    """
    from metrics import sharpe_ratio, max_drawdown, calmar_ratio

    cfg          = agent.cfg
    val_every    = cfg['val_every']
    patience     = cfg['patience']
    update_every = cfg['update_target_every']

    log.info(f"Начинаем обучение: {n_episodes} эпизодов")
    log.info(f"Валидация каждые {val_every} эпизодов, patience={patience}")

    history = {
        'train_rewards':   [],
        'train_navs':      [],
        'val_sharpes':     [],
        'val_episodes':    [],
        'losses':          [],
        'epsilons':        [],
    }

    for episode in range(1, n_episodes + 1):
        agent.episode = episode

        # ── Один обучающий эпизод ──
        obs, _ = env_train.reset()
        episode_reward = 0.0
        episode_losses = []
        done = False

        while not done:
            action             = agent.select_action(obs)
            next_obs, reward, done, _, info = env_train.step(action)
            agent.store(obs, action, reward, next_obs, done)

            loss = agent.learn()
            if loss is not None:
                episode_losses.append(loss)

            agent.soft_update_target()
            obs = next_obs
            episode_reward += reward

        # Decay epsilon после эпизода
        agent.decay_epsilon()

        # Обновляем целевую сеть жёстко каждые N эпизодов
        if episode % update_every == 0:
            agent.target_net.load_state_dict(agent.online_net.state_dict())

        # Сохраняем историю
        result = env_train.get_episode_result()
        final_nav  = result['nav'].iloc[-1]
        avg_loss   = np.mean(episode_losses) if episode_losses else 0.0

        history['train_rewards'].append(episode_reward)
        history['train_navs'].append(final_nav)
        history['losses'].append(avg_loss)
        history['epsilons'].append(agent.epsilon)
        agent.train_rewards.append(episode_reward)

        # Прогресс
        if verbose and episode % 10 == 0:
            avg_reward = np.mean(history['train_rewards'][-10:])
            avg_nav    = np.mean(history['train_navs'][-10:])
            print(
                f"Эп {episode:4d}/{n_episodes} | "
                f"Reward: {avg_reward:+.4f} | "
                f"NAV: {avg_nav:.4f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.5f}"
            )

        # ── Валидация ──
        if episode % val_every == 0:
            val_sharpe = evaluate(agent, env_val, n_runs=3)
            agent.scheduler.step(val_sharpe)

            history['val_sharpes'].append(val_sharpe)
            history['val_episodes'].append(episode)
            agent.val_sharpes.append(val_sharpe)
            agent.val_episodes.append(episode)

            if verbose:
                print(f"  → Val Sharpe: {val_sharpe:+.4f} "
                      f"(лучший: {agent.best_val_sharpe:+.4f})")

            # Early stopping
            if val_sharpe > agent.best_val_sharpe:
                agent.best_val_sharpe = val_sharpe
                agent.patience_counter = 0
                agent.save_best()
                agent.save(save_path)
                if verbose:
                    print(f"  ✓ Новый лучший Sharpe! Модель сохранена.")
            else:
                agent.patience_counter += 1
                if agent.patience_counter >= patience:
                    if verbose:
                        print(f"\nEarly stopping на эпизоде {episode}.")
                        print(f"Лучший Val Sharpe: {agent.best_val_sharpe:.4f}")
                    break

    # Восстанавливаем лучшую модель
    agent.restore_best()
    log.info("Обучение завершено.")

    return history


# ─────────────────────────────────────────────
# 5. Оценка агента
# ─────────────────────────────────────────────

def evaluate(
    agent,
    env,
    n_runs:  int  = 1,
    greedy:  bool = True,
) -> float:
    """
    Запускает агента на среде без обучения и возвращает средний Sharpe ratio.

    Args:
        agent  : DDQNAgent
        env    : PortfolioEnv
        n_runs : количество прогонов (усредняем результат)
        greedy : если True — epsilon=0 (чистая жадная политика)

    Returns:
        mean_sharpe : float
    """
    from metrics import sharpe_ratio

    sharpes = []

    for _ in range(n_runs):
        obs, _ = env.reset()
        done   = False

        while not done:
            action = agent.select_action(obs, greedy=greedy)
            obs, _, done, _, _ = env.step(action)

        result  = env.get_episode_result()
        returns = result['portfolio_return'].values
        sharpes.append(sharpe_ratio(returns))

    return float(np.mean(sharpes))


def full_evaluation(agent, env, split_name: str = 'test') -> dict:
    """
    Полная оценка на одном прогоне — все метрики для таблицы результатов.

    Returns:
        dict с метриками: sharpe, calmar, max_dd, annual_return, final_nav
    """
    from metrics import sharpe_ratio, max_drawdown, calmar_ratio, annual_return

    obs, _ = env.reset()
    done   = False

    while not done:
        action = agent.select_action(obs, greedy=True)
        obs, _, done, _, _ = env.step(action)

    result  = env.get_episode_result()
    returns = result['portfolio_return'].values
    navs    = result['nav'].values
    bh_navs = result['bh_nav'].values
    bh_rets = result['bh_nav'].pct_change().fillna(0).values

    metrics = {
        'split':          split_name,
        'sharpe':         sharpe_ratio(returns),
        'calmar':         calmar_ratio(navs),
        'max_drawdown':   max_drawdown(navs),
        'annual_return':  annual_return(returns),
        'final_nav':      navs[-1],
        'bh_sharpe':      sharpe_ratio(bh_rets),
        'bh_calmar':      calmar_ratio(bh_navs),
        'bh_max_dd':      max_drawdown(bh_navs),
        'bh_final_nav':   bh_navs[-1],
        'result_df':      result,
    }

    print(f"\n{'─'*50}")
    print(f"Оценка [{split_name}]")
    print(f"{'─'*50}")
    print(f"{'Метрика':<20} {'Агент':>10} {'Buy&Hold':>10}")
    print(f"{'─'*50}")
    print(f"{'Sharpe ratio':<20} {metrics['sharpe']:>10.4f} {metrics['bh_sharpe']:>10.4f}")
    print(f"{'Calmar ratio':<20} {metrics['calmar']:>10.4f} {metrics['bh_calmar']:>10.4f}")
    print(f"{'Max Drawdown':<20} {metrics['max_drawdown']:>10.2%} {metrics['bh_max_dd']:>10.2%}")
    print(f"{'Годовая доходность':<20} {metrics['annual_return']:>10.2%}")
    print(f"{'Финальный NAV':<20} {metrics['final_nav']:>10.4f} {metrics['bh_final_nav']:>10.4f}")
    print(f"{'─'*50}")

    return metrics


# ─────────────────────────────────────────────
# Быстрая проверка
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("Тест DDQNAgent")
    print("=" * 60)

    # Проверяем что сеть создаётся
    agent = DDQNAgent()
    print(f"Устройство: {agent.device}")
    print(f"Параметров в сети: {sum(p.numel() for p in agent.online_net.parameters()):,}")

    # Проверяем forward pass
    dummy_obs = np.random.randn(OBS_SIZE).astype(np.float32)
    action    = agent.select_action(dummy_obs)
    print(f"Тестовое действие: {action} (тип: {type(action).__name__})")

    # Проверяем что буфер работает
    for _ in range(200):
        s  = np.random.randn(OBS_SIZE).astype(np.float32)
        a  = random.randint(0, N_ACTIONS - 1)
        r  = float(np.random.randn())
        s2 = np.random.randn(OBS_SIZE).astype(np.float32)
        d  = False
        agent.store(s, a, r, s2, d)

    loss = agent.learn()
    print(f"Тестовый loss: {loss:.6f}")

    # Проверяем сохранение/загрузку
    agent.save('/tmp/test_model.pt')
    agent.load('/tmp/test_model.pt')

    print("\nТест пройден успешно!")
    print(f"\nАрхитектура сети:")
    print(agent.online_net)
