"""PPO_BC: PPO trained with a behavior-cloned human partner (Carroll et al., 2019), built on the
class PPO in class_project.py. The PPO code (network, rollout, GAE, clipped update, reward) is
reused unchanged.

    # 1. behavior cloning: BC from the human *train* split, human proxy (HP) from the *test* split
    python -m human_aware_rl.ppo.ppo_bc bc --out results/bc

    # 2. PPO with the BC chef as partner
    python -m human_aware_rl.ppo.ppo_bc train --out results/ppo/ppo_bc --bc results/bc/bc.pt --seed 7

    # 3. compare chefs with held-out partners (HP is the human stand-in no agent trained with)
    python -m human_aware_rl.ppo.ppo_bc evaluate --out results/ppo/ppo_bc_eval \
        --bc results/bc/bc.pt --hp results/bc/hp.pt \
        --models sp=results/ppo/main/policy.pt v2=results/ppo/human-v2/policy.pt \
                 ppo_bc=results/ppo/ppo_bc/policy.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from human_aware_rl.ppo.bc import BCAgent, load_bc, load_human_data, save_bc, train_bc
from human_aware_rl.ppo.class_project import (
    ActorCritic, Kitchen, collect, save_rows, seed_all, update,
)
from overcooked_ai_py.mdp.actions import Action


class BCKitchen(Kitchen):
    """Kitchen whose scripted partners also include BC models: partner mode 'bc' or 'hp'."""

    def __init__(self, layout, horizon, bc_paths=None, stuck_time=3):
        self.bc_paths, self.stuck_time = dict(bc_paths or {}), stuck_time
        self.bc_agents = {}
        super().__init__(layout, horizon)  # builds env + greedy bots, then calls reset()
        for mode, path in self.bc_paths.items():
            model, info = load_bc(path)
            if info["layout"] != layout:
                raise ValueError(f"{mode} model was trained on {info['layout']}, not {layout}")
            self.bc_agents[mode] = [BCAgent(model, self.env, seat, stuck_time) for seat in (0, 1)]

    def reset(self):
        super().reset()
        for agents in self.bc_agents.values():
            for agent in agents:
                agent.reset()

    def scripted(self, i, mode, rng):
        if mode in self.bc_agents:
            return self.bc_agents[mode][i].act(self.env.state, rng)
        return super().scripted(i, mode, rng)


# behavior cloning

def run_bc(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    rows = []
    for name, split in (("bc", "train"), ("hp", "test")):
        episodes = load_human_data(args.layout, split, cache)
        model, history = train_bc(episodes, seed=args.seed, epochs=args.epochs,
                                  log_path=args.out / f"{name}_training.csv")
        best = min(history, key=lambda r: r["val_loss"])
        info = dict(layout=args.layout, split=split, seed=args.seed, episodes=len(episodes),
                    samples=int(sum(len(a) for _, a in episodes)), best_epoch=best["epoch"],
                    val_loss=best["val_loss"], val_acc=best["val_acc"])
        save_bc(args.out / f"{name}.pt", model, info)
        rows.append(dict(model=name, **info))
        print(f"{name}: {info}")
    save_rows(args.out / "bc_summary.csv", rows)

    kitchen = BCKitchen(args.layout, args.horizon, {m: args.out / f"{m}.pt" for m in ("bc", "hp")})
    checks = []
    for pair in (("bc", "bc"), ("hp", "hp"), ("bc", "greedy"), ("hp", "greedy")):
        for ep in range(args.check_episodes):
            seat = ep % 2  # pair[0] plays `seat`
            orders = scripted_episode(kitchen, {seat: pair[0], 1 - seat: pair[1]}, args.seed + ep)
            checks.append(dict(pair="+".join(pair), seat=seat, seed=args.seed + ep, orders=orders))
    save_rows(args.out / "bc_rollouts.csv", checks)
    for pair in dict.fromkeys(r["pair"] for r in checks):
        print(pair, "mean orders:", np.mean([r["orders"] for r in checks if r["pair"] == pair]))


def scripted_episode(kitchen, modes, seed):
    seed_all(seed)
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    kitchen.reset()
    while True:
        joint = [kitchen.scripted(i, modes[i], rngs[i]) for i in (0, 1)]
        _, _, done = kitchen.step(joint)
        if done:
            return kitchen.orders()


# PPO with BC partner

def run_train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    kitchen = BCKitchen(args.layout, args.horizon, {"bc": args.bc}, args.stuck_time)
    model = ActorCritic(kitchen.obs().shape[1])
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["weights"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    rows, batches, start = [], [], time.monotonic()
    for ep in range(args.episodes):
        batch, metrics = collect(kitchen, model, "bc", ep % 2, rng)
        rows.append(dict(episode=ep + 1, seat=ep % 2, **metrics))
        batches.append(batch)
        if len(batches) == 4 or ep + 1 == args.episodes:
            update(model, opt, batches)
            batches.clear()
        if (ep + 1) % 100 == 0:
            recent = [r["orders"] for r in rows[-100:]]
            print(f"episode {ep + 1}: mean orders (last 100) {np.mean(recent):.2f}", flush=True)
    config = dict(layout=args.layout, horizon=args.horizon, episodes=args.episodes, seed=args.seed,
                  partner="bc", bc=str(args.bc), init=str(args.init) if args.init else None,
                  lr=args.lr, stuck_time=args.stuck_time, seconds=time.monotonic() - start)
    torch.save(dict(config=config, weights=model.state_dict()), args.out / "policy.pt")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    save_rows(args.out / "training.csv", rows)


#evaluation

@torch.no_grad()
def run_evaluate(args):
    """Every focal chef x every partner, alternating seats, same seeds for every pairing."""
    args.out.mkdir(parents=True, exist_ok=True)
    kitchen = BCKitchen(args.layout, args.horizon, {"bc": args.bc, "hp": args.hp}, args.stuck_time)
    focal = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"]["layout"] != args.layout:
            raise ValueError(f"{name} was trained on {saved['config']['layout']}")
        model = ActorCritic(kitchen.obs().shape[1])
        model.load_state_dict(saved["weights"])
        focal[name] = model
    focal_names = list(focal) + ["greedy", "random"]
    rows = []
    for partner in args.partners:
        for name in focal_names:
            for ep in range(args.episodes):
                seat, seed = ep % 2, args.seed + ep
                seed_all(seed)
                focal_rng, partner_rng = [np.random.default_rng(s)
                                          for s in np.random.SeedSequence(seed).spawn(2)]
                kitchen.reset()
                while True:
                    joint = [0, 0]
                    if name in focal:
                        joint[seat] = int(focal[name](kitchen.obs()[seat])[0].sample())
                    else:
                        joint[seat] = kitchen.scripted(seat, name, focal_rng)
                    joint[1 - seat] = kitchen.scripted(1 - seat, partner, partner_rng)
                    _, _, done = kitchen.step(joint)
                    if done:
                        break
                deliveries = kitchen.env.game_stats["soup_delivery"]
                rows.append(dict(focal=name, partner=partner, seat=seat, seed=seed,
                                 orders=kitchen.orders(), reward=20 * kitchen.orders(),
                                 focal_deliveries=len(deliveries[seat]),
                                 partner_deliveries=len(deliveries[1 - seat])))
    save_rows(args.out / "evaluation.csv", rows)

    summary = []
    for partner in args.partners:
        for name in focal_names:
            orders = np.array([r["orders"] for r in rows if r["focal"] == name and r["partner"] == partner])
            summary.append(dict(focal=name, partner=partner, episodes=len(orders),
                                orders_mean=orders.mean(), orders_se=orders.std(ddof=1) / np.sqrt(len(orders))))
    save_rows(args.out / "summary.csv", summary)
    width = max(map(len, focal_names))
    print(f"{'focal':<{width}}  " + "  ".join(f"{p:>14}" for p in args.partners))
    for name in focal_names:
        cells = [next(s for s in summary if s["focal"] == name and s["partner"] == p) for p in args.partners]
        print(f"{name:<{width}}  " + "  ".join(f"{c['orders_mean']:6.2f} ± {c['orders_se']:4.2f}" for c in cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("bc", "train", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--layout", default="cramped_room")
        s.add_argument("--horizon", type=int, default=200)
        s.add_argument("--stuck-time", type=int, default=3, help="BC unstuck rule. 0 disables")
    sub.choices["bc"].add_argument("--seed", type=int, default=0)
    sub.choices["bc"].add_argument("--epochs", type=int, default=100)
    sub.choices["bc"].add_argument("--check-episodes", type=int, default=20)
    t = sub.choices["train"]
    t.add_argument("--bc", type=Path, required=True)
    t.add_argument("--episodes", type=int, default=1600)
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--init", type=Path, help="optional checkpoint to start from")
    e = sub.choices["evaluate"]
    e.add_argument("--bc", type=Path, required=True)
    e.add_argument("--hp", type=Path, required=True)
    e.add_argument("--models", nargs="+", required=True, metavar="NAME=CHECKPOINT")
    e.add_argument("--partners", nargs="+", default=["hp", "bc", "imperfect"],
                   choices=["hp", "bc", "imperfect", "greedy", "random"])
    e.add_argument("--episodes", type=int, default=40)
    e.add_argument("--seed", type=int, default=10000)
    args = p.parse_args()
    {"bc": run_bc, "train": run_train, "evaluate": run_evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
