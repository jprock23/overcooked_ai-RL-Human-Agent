"""PyTorch behavior cloning on the 2019 human-human Overcooked data.
"""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from overcooked_ai_py.mdp.actions import Action

NUM_FEATURES = 96  # featurize_state_mdp length for 2 players, 2 pots

def load_human_data(layout, split, cache_dir=None):
    """Return (episodes) as a list of (obs[T, 96] float32, actions[T] int64) for one layout/split.

    Each human-human game yields two episodes, one from each player's perspective.
    Featurizing takes ~1 min, so results are cached as .npz in `cache_dir` if given.
    """
    cache = Path(cache_dir) / f"human_{layout}_{split}.npz" if cache_dir else None
    if cache is not None and cache.exists():
        data = np.load(cache)
        bounds = np.cumsum(data["lengths"])[:-1]
        return list(zip(np.split(data["obs"], bounds), np.split(data["actions"], bounds)))

    from human_aware_rl.human.process_dataframes import get_human_human_trajectories

    trajs = get_human_human_trajectories([layout], dataset_type=split,
                                         featurize_states=True, check_trajectories=False, silent=True)
    episodes = [(np.asarray(obs, dtype=np.float32).reshape(len(obs), -1),
                 np.asarray(acts, dtype=np.int64).reshape(-1))
                for obs, acts in zip(trajs["ep_states"], trajs["ep_actions"])]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, obs=np.concatenate([o for o, _ in episodes]),
                            actions=np.concatenate([a for _, a in episodes]),
                            lengths=np.array([len(a) for _, a in episodes]))
    return episodes


# model

class BCNet(nn.Module):
    def __init__(self, size=NUM_FEATURES, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, Action.NUM_ACTIONS))

    def forward(self, obs):
        return self.net(obs)


def train_bc(episodes, seed=0, epochs=100, batch_size=64, lr=1e-3, val_frac=0.15, patience=10,
             log_path=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(episodes))
    n_val = max(1, round(val_frac * len(episodes)))
    pick = lambda idx: (torch.from_numpy(np.concatenate([episodes[i][0] for i in idx])),
                        torch.from_numpy(np.concatenate([episodes[i][1] for i in idx])))
    (x_val, y_val), (x_tr, y_tr) = pick(order[:n_val]), pick(order[n_val:])

    model = BCNet(x_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(x_tr)).split(batch_size):
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_logits, val_logits = model(x_tr), model(x_val)
            row = dict(epoch=epoch,
                       train_loss=loss_fn(tr_logits, y_tr).item(),
                       train_acc=(tr_logits.argmax(1) == y_tr).float().mean().item(),
                       val_loss=loss_fn(val_logits, y_val).item(),
                       val_acc=(val_logits.argmax(1) == y_val).float().mean().item())
        history.append(row)
        if row["val_loss"] < best - 1e-4:
            best, stale = row["val_loss"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    if log_path is not None:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    return model, history


def save_bc(path, model, info):
    torch.save(dict(weights=model.state_dict(), info=info), path)


def load_bc(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = BCNet(saved["weights"]["net.0.weight"].shape[1])
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved["info"]


# agent

class BCAgent:
    """Plays one seat with a BC model, sampling from its action distribution."""

    def __init__(self, model, env, seat, stuck_time=3):
        self.model, self.env, self.seat, self.stuck_time = model, env, seat, stuck_time
        self.reset()

    def reset(self):
        self.history = []  # (pos_and_or, action_index)

    @torch.no_grad()
    def action_probs(self, state):
        obs = self.env.featurize_state_mdp(state)[self.seat]
        logits = self.model(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
        return torch.softmax(logits, -1).numpy().astype(np.float64)

    def act(self, state, rng):
        """Return an action index, drawing randomness from the numpy Generator `rng`."""
        probs = self.action_probs(state)
        here = state.players[self.seat].pos_and_or
        recent = self.history[-self.stuck_time:] if self.stuck_time else []
        if len(recent) == self.stuck_time and recent and all(p == here for p, _ in recent):
            probs[[a for _, a in recent]] = 0.0
            if probs.sum() <= 0:
                probs[:] = 1.0
                probs[[a for _, a in recent]] = 0.0
        probs /= probs.sum()
        action = int(rng.choice(Action.NUM_ACTIONS, p=probs))
        self.history.append((here, action))
        return action
