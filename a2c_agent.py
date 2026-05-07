"""
a2c_agent.py
============
Advantage Actor-Critic (A2C) агент для управления портфелем из 3 акций.

Отличие от DDQN:
    DDQN  — value-based:  учит Q(s,a), выбирает действие через argmax
    A2C   — policy-based: учит π(a|s) напрямую + V(s) как базовую линию

Архитектура:
    Общий энкодер (shared backbone):
        Ветка SBER  : Dense(64) + BatchNorm + ReLU
        Ветка LKOH  : Dense(64) + BatchNorm + ReLU
        Ветка GAZP  : Dense(64) + BatchNorm + ReLU
            │
        Concat(192) + корреляции + позиции = 198
            │
        Dense(256) + ReLU
        Dense(128) + ReLU
            │
        ┌───────────────┐
        │               │
    Actor π(a|s)    Critic V(s)
    Dense(64→8)     Dense(64→1)
    Softmax         (скаляр)

Обучение:
    Advantage = R_t - V(s_t)          ← насколько действие лучше среднего
    Actor loss  = -log π(a|s) * A     ← максимизируем вероятность хороших действий
    Critic loss = MSE(V(s), R_t)      ← учим предсказывать доходность
    Entropy     = -Σ π*log(π)         ← поощряем исследование
    Total loss  = actor + 0.5*critic - 0.01*entropy

Ключевые отличия от DDQN:
    - Нет replay buffer (online обучение на каждом шаге)
    - Нет epsilon-greedy (исследование через энтропию политики)
    - Обновление каждые N шагов (n-step returns)
    - Стохастическая политика (семплируем действие из распределения)
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

log = logging.getLogger(__name__)

N_ASSETS  = 3
N_ACTIONS = 8
OBS_SIZE  = 39

# Гиперпараметры по умолчанию
DEFAULT_CONFIG = {
    'lr':           3e-4,       # learning rate
    'gamma':        0.99,       # дисконт-фактор
    'n_steps':      5,          # количество шагов до обновления
    'entropy_coef': 0.01,       # коэффициент энтропийного бонуса
    'value_coef':   0.5,        # коэффициент функции ценности
    'max_grad_norm': 0.5,       # gradient clipping
    'branch_size':  64,
    'hidden_size':  256,
    # Early stopping
    'patience':     50,
    'val_every':    50,
}


# ─────────────────────────────────────────────
# 1. Нейронная сеть — Actor-Critic
# ─────────────────────────────────────────────

class ActorCriticNet(nn.Module):
    """
    Общая сеть с раздельными ветками на каждую акцию.
    Actor  → вероятности действий π(a|s)
    Critic → оценка состояния V(s)
    """

    def __init__(
        self,
        obs_size:    int   = OBS_SIZE,
        n_actions:   int   = N_ACTIONS,
        branch_size: int   = 64,
        hidden_size: int   = 256,
    ):
        super().__init__()

        # Индексы признаков (те же что в DDQN)
        self.sber_idx   = list(range(0,  11))
        self.lkoh_idx   = list(range(11, 22))
        self.gazp_idx   = list(range(22, 33))
        self.common_idx = list(range(33, 39))

        # Раздельные ветки
        self.branch_sber = self._make_branch(11, branch_size)
        self.branch_lkoh = self._make_branch(11, branch_size)
        self.branch_gazp = self._make_branch(11, branch_size)

        concat_size = branch_size * 3 + len(self.common_idx)

        # Общий энкодер
        self.shared = nn.Sequential(
            nn.Linear(concat_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
        )

        # Actor — вероятности действий
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

        # Critic — скалярная оценка состояния
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self._init_weights()


    def _make_branch(self, in_size: int, out_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_size, out_size),
            nn.LayerNorm(out_size),   # LayerNorm работает с batch_size=1
            nn.ReLU(),
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        # Последний слой actor — меньший gain для стабильности
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, x: torch.Tensor):
        """
        Returns:
            action_probs : (batch, n_actions) — вероятности действий
            value        : (batch, 1)         — оценка состояния
        """
        sber = self.branch_sber(x[:, self.sber_idx])
        lkoh = self.branch_lkoh(x[:, self.lkoh_idx])
        gazp = self.branch_gazp(x[:, self.gazp_idx])
        common = x[:, self.common_idx]

        merged = torch.cat([sber, lkoh, gazp, common], dim=1)
        shared = self.shared(merged)

        action_logits = self.actor(shared)
        action_probs  = F.softmax(action_logits, dim=-1)
        value         = self.critic(shared)

        return action_probs, value

    def get_action(self, x: torch.Tensor):
        """
        Семплирует действие из политики.
        Returns:
            action      : int
            log_prob    : torch.Tensor
            entropy     : torch.Tensor
            value       : torch.Tensor
        """
        action_probs, value = self.forward(x)
        dist    = Categorical(action_probs)
        action  = dist.sample()
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action.item(), log_prob, entropy, value


# ─────────────────────────────────────────────
# 2. A2C Агент
# ─────────────────────────────────────────────

class A2CAgent:
    """
    Advantage Actor-Critic агент.

    Пример использования:
        agent = A2CAgent()
        obs, _ = env.reset()
        action = agent.select_action(obs)
        next_obs, reward, done, _, info = env.step(action)
        agent.store(obs, action, reward, done)
        loss = agent.learn(next_obs, done)
    """

    def __init__(self, config: dict = None, device: str = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.net = ActorCriticNet(
            branch_size = self.cfg['branch_size'],
            hidden_size = self.cfg['hidden_size'],
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.net.parameters(),
            lr=self.cfg['lr'],
            eps=1e-5,
        )

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=30,
        )

        # Буфер для n-step rollout
        self._reset_rollout()

        # История
        self.episode       = 0
        self.train_rewards = []
        self.val_sharpes   = []
        self.val_episodes  = []

        # Early stopping
        self.best_val_sharpe  = -np.inf
        self.best_model_state = None
        self.patience_counter = 0

        log.info(
            f"A2CAgent создан: параметров = "
            f"{sum(p.numel() for p in self.net.parameters()):,}, "
            f"устройство = {self.device}"
        )

    def _reset_rollout(self):
        """Сбрасывает буфер rollout."""
        self.states    = []
        self.actions   = []
        self.rewards   = []
        self.dones     = []
        self.log_probs = []
        self.values    = []
        self.entropies = []

    # ── Выбор действия ──────────────────────

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Args:
            state  : np.array (39,)
            greedy : если True — выбирает действие с максимальной вероятностью
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.net.eval()
        with torch.no_grad():
            if greedy:
                action_probs, _ = self.net(state_t)
                action = action_probs.argmax(dim=1).item()
                return action
            else:
                action, log_prob, entropy, value = self.net.get_action(state_t)

        self.net.train()

        # Сохраняем для обучения
        self._last_log_prob = log_prob
        self._last_entropy  = entropy
        self._last_value    = value
        self._last_state    = state

        return action

    def store(self, state, action, reward, done):
        """Сохраняет переход в rollout буфер."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(self._last_log_prob)
        self.values.append(self._last_value)
        self.entropies.append(self._last_entropy)

    # ── Обучение ────────────────────────────

    def learn(self, next_state: np.ndarray, done: bool) -> float:
        """
        Обновляет параметры сети на основе накопленного rollout.

        Args:
            next_state : следующее состояние (для bootstrap)
            done       : завершён ли эпизод

        Returns:
            total_loss : float
        """
        n_steps = len(self.rewards)
        if n_steps == 0:
            return 0.0

        # Bootstrap — оценка последнего состояния
        if done:
            next_value = torch.tensor(0.0).to(self.device)
        else:
            next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            self.net.eval()
            with torch.no_grad():
                _, next_val = self.net(next_state_t)
            self.net.train()
            next_value = next_val.squeeze().detach()

        # Считаем returns (n-step discounted)
        returns = []
        R = next_value
        for reward, d in zip(reversed(self.rewards), reversed(self.dones)):
            R = reward + self.cfg['gamma'] * R * (1 - float(d))
            returns.insert(0, R.detach() if isinstance(R, torch.Tensor) else R)

        returns_t    = torch.FloatTensor(returns).to(self.device)

        states_t = torch.FloatTensor(
            np.array(self.states)
        ).to(self.device)
        actions_t = torch.LongTensor(self.actions).to(self.device)

        self.net.train()
        action_probs, values_t = self.net(states_t)
        dist      = torch.distributions.Categorical(action_probs)
        log_probs = dist.log_prob(actions_t)
        entropy   = dist.entropy()
        values_t  = values_t.squeeze()
        # Advantage = Returns - Value baseline
        advantages = returns_t - values_t.detach()

        # Нормализуем advantage (стабилизирует обучение)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Потери
        actor_loss  = -(log_probs * advantages).mean()
        critic_loss = F.mse_loss(values_t, returns_t)
        entropy_loss = -entropy.mean()

        total_loss = (
            actor_loss
            + self.cfg['value_coef']   * critic_loss
            + self.cfg['entropy_coef'] * entropy_loss
        )

        # Шаг оптимизатора
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            self.net.parameters(),
            self.cfg['max_grad_norm']
        )
        self.optimizer.step()

        # Сбрасываем rollout
        self._reset_rollout()

        return total_loss.item()

    # ── Сохранение / загрузка ───────────────

    def save(self, path: str):
        torch.save({
            'net':       self.net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'episode':   self.episode,
            'config':    self.cfg,
        }, path)
        log.info(f"A2C модель сохранена: {path}")

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint['net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.episode = checkpoint['episode']
        log.info(f"A2C модель загружена: {path} (эпизод {self.episode})")

    def save_best(self):
        self.best_model_state = {
            k: v.cpu().clone()
            for k, v in self.net.state_dict().items()
        }

    def restore_best(self):
        if self.best_model_state is not None:
            self.net.load_state_dict(self.best_model_state)
            log.info("A2C: восстановлены лучшие веса.")


# ─────────────────────────────────────────────
# 3. Цикл обучения A2C
# ─────────────────────────────────────────────

def train_a2c(
    agent:      A2CAgent,
    env_train,
    env_val,
    n_episodes: int  = 500,
    save_path:  str  = './best_a2c_model.pt',
    verbose:    bool = True,
) -> dict:
    """
    Цикл обучения A2C с early stopping по Sharpe на val.

    Returns:
        history : dict
    """
    from metrics import sharpe_ratio

    cfg       = agent.cfg
    val_every = cfg['val_every']
    patience  = cfg['patience']
    n_steps   = cfg['n_steps']

    history = {
        'train_rewards': [],
        'train_navs':    [],
        'val_sharpes':   [],
        'val_episodes':  [],
        'losses':        [],
    }

    log.info(f"A2C: начинаем обучение {n_episodes} эпизодов")

    for episode in range(1, n_episodes + 1):
        agent.episode = episode
        agent.net.train()

        obs, _ = env_train.reset()
        episode_reward = 0.0
        episode_losses = []
        done = False
        step = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, done, _, info = env_train.step(action)
            agent.store(obs, action, reward, done)

            episode_reward += reward
            step += 1

            # Обновляем каждые n_steps или в конце эпизода
            if step % n_steps == 0 or done:
                loss = agent.learn(next_obs, done)
                if loss:
                    episode_losses.append(loss)

            obs = next_obs

        result    = env_train.get_episode_result()
        final_nav = result['nav'].iloc[-1]
        avg_loss  = np.mean(episode_losses) if episode_losses else 0.0

        history['train_rewards'].append(episode_reward)
        history['train_navs'].append(final_nav)
        history['losses'].append(avg_loss)
        agent.train_rewards.append(episode_reward)

        if verbose and episode % 10 == 0:
            avg_r   = np.mean(history['train_rewards'][-10:])
            avg_nav = np.mean(history['train_navs'][-10:])
            print(
                f"A2C Эп {episode:4d}/{n_episodes} | "
                f"Reward: {avg_r:+.4f} | "
                f"NAV: {avg_nav:.4f} | "
                f"Loss: {avg_loss:.5f}"
            )

        # Валидация
        if episode % val_every == 0:
            val_sharpe = evaluate_a2c(agent, env_val, n_runs=3)
            agent.scheduler.step(val_sharpe)

            history['val_sharpes'].append(val_sharpe)
            history['val_episodes'].append(episode)
            agent.val_sharpes.append(val_sharpe)
            agent.val_episodes.append(episode)

            if verbose:
                print(
                    f"  → A2C Val Sharpe: {val_sharpe:+.4f} "
                    f"(лучший: {agent.best_val_sharpe:+.4f})"
                )

            if val_sharpe > agent.best_val_sharpe:
                agent.best_val_sharpe = val_sharpe
                agent.patience_counter = 0
                agent.save_best()
                agent.save(save_path)
                if verbose:
                    print(f"  ✓ A2C: новый лучший Sharpe! Модель сохранена.")
            else:
                agent.patience_counter += 1
                if agent.patience_counter >= patience:
                    if verbose:
                        print(f"\nA2C Early stopping на эпизоде {episode}.")
                    break

    agent.restore_best()
    log.info("A2C: обучение завершено.")
    return history


# ─────────────────────────────────────────────
# 4. Оценка
# ─────────────────────────────────────────────

def evaluate_a2c(agent: A2CAgent, env, n_runs: int = 1) -> float:
    """Запускает агента жадно и возвращает средний Sharpe."""
    from metrics import sharpe_ratio

    agent.net.eval()
    sharpes = []

    for _ in range(n_runs):
        obs, _ = env.reset()
        done   = False
        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, _, done, _, _ = env.step(action)

        result  = env.get_episode_result()
        returns = result['portfolio_return'].values
        sharpes.append(sharpe_ratio(returns))

    return float(np.mean(sharpes))


def full_evaluation_a2c(agent: A2CAgent, env, split_name: str = 'test') -> dict:
    """Полная оценка — все метрики для таблицы сравнения."""
    from metrics import sharpe_ratio, max_drawdown, calmar_ratio, annual_return

    agent.net.eval()
    obs, _ = env.reset()
    done   = False

    while not done:
        action = agent.select_action(obs, greedy=True)
        obs, _, done, _, _ = env.step(action)

    result  = env.get_episode_result()
    returns = result['portfolio_return'].values
    navs    = result['nav'].values
    bh_rets = result['bh_nav'].pct_change().fillna(0).values
    bh_navs = result['bh_nav'].values

    metrics = {
        'split':         split_name,
        'sharpe':        sharpe_ratio(returns),
        'calmar':        calmar_ratio(navs),
        'max_drawdown':  max_drawdown(navs),
        'annual_return': annual_return(returns),
        'final_nav':     navs[-1],
        'bh_sharpe':     sharpe_ratio(bh_rets),
        'bh_final_nav':  bh_navs[-1],
        'result_df':     result,
    }

    print(f"\n{'─'*55}")
    print(f"A2C Оценка [{split_name}]")
    print(f"{'─'*55}")
    print(f"{'Метрика':<22} {'A2C':>10} {'Buy&Hold':>10}")
    print(f"{'─'*55}")
    print(f"{'Sharpe ratio':<22} {metrics['sharpe']:>10.4f} {metrics['bh_sharpe']:>10.4f}")
    print(f"{'Calmar ratio':<22} {metrics['calmar']:>10.4f}")
    print(f"{'Max Drawdown':<22} {metrics['max_drawdown']:>10.2%}")
    print(f"{'Годовая доходность':<22} {metrics['annual_return']:>10.2%}")
    print(f"{'Финальный NAV':<22} {metrics['final_nav']:>10.4f} {metrics['bh_final_nav']:>10.4f}")
    print(f"{'─'*55}")

    return metrics


# ─────────────────────────────────────────────
# Быстрая проверка
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("Тест A2CAgent")
    print("=" * 60)

    agent = A2CAgent()
    print(f"Устройство: {agent.device}")
    print(f"Параметров: {sum(p.numel() for p in agent.net.parameters()):,}")

    # Тест forward pass
    dummy = np.random.randn(OBS_SIZE).astype(np.float32)
    action = agent.select_action(dummy)
    print(f"Тестовое действие: {action}")

    # Тест обучения
    for _ in range(10):
        s  = np.random.randn(OBS_SIZE).astype(np.float32)
        a  = agent.select_action(s)
        r  = float(np.random.randn() * 0.01)
        agent.store(s, a, r, False)

    s_next = np.random.randn(OBS_SIZE).astype(np.float32)
    loss = agent.learn(s_next, done=False)
    print(f"Тестовый loss: {loss:.6f}")

    print("\nАрхитектура:")
    print(agent.net)
    print("\nТест пройден успешно!")
