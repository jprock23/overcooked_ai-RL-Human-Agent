import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from human_aware_rl.ppo.bc import BCAgent, BCNet, NUM_FEATURES, load_bc, save_bc, train_bc
from human_aware_rl.ppo.class_project import ActorCritic, collect, seed_all
from human_aware_rl.ppo.ppo_bc import BCKitchen
from overcooked_ai_py.mdp.actions import Action


def fake_episodes(n=8, length=200, seed=0):
    """Synthetic data where the action is a deterministic function of the features."""
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n):
        obs = rng.normal(size=(length, NUM_FEATURES)).astype(np.float32)
        obs[:, 1:] *= 0.1  # feature 0 carries the signal, the rest is small noise
        eps.append((obs, (obs[:, 0] > 0).astype(np.int64) * 4))  # NORTH (0) or STAY (4)
    return eps


class BCTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        seed_all(3)
        self.tmp = Path(tempfile.mkdtemp())
        model, _ = train_bc(fake_episodes(), epochs=30, patience=30)
        self.path = self.tmp / "bc.pt"
        save_bc(self.path, model, dict(layout="cramped_room"))
        self.kitchen = BCKitchen("cramped_room", 12, {"bc": self.path})

    def test_bc_learns_and_reloads(self):
        model, history = train_bc(fake_episodes(), epochs=30, patience=30)
        self.assertGreater(max(r["val_acc"] for r in history), 0.9)
        loaded, info = load_bc(self.path)
        self.assertEqual(info["layout"], "cramped_room")
        x = torch.randn(5, NUM_FEATURES)
        self.assertEqual(loaded(x).shape, (5, Action.NUM_ACTIONS))

    def test_feature_shape_matches_human_data(self):
        obs = self.kitchen.env.featurize_state_mdp(self.kitchen.env.state)
        self.assertEqual(np.asarray(obs[0]).shape, (NUM_FEATURES,))

    def test_unstuck_rule(self):
        always_stay = BCNet()
        with torch.no_grad():
            for p in always_stay.parameters():
                p.zero_()
            always_stay.net[-1].bias[Action.ACTION_TO_INDEX[Action.STAY]] = 50.0
        agent = BCAgent(always_stay, self.kitchen.env, seat=0, stuck_time=3)
        state, rng = self.kitchen.env.state, np.random.default_rng(0)
        stay = Action.ACTION_TO_INDEX[Action.STAY]
        self.assertEqual([agent.act(state, rng) for _ in range(3)], [stay] * 3)
        self.assertNotEqual(agent.act(state, rng), stay)  # stuck 3 steps -> STAY is removed
        agent.reset()
        self.assertEqual(agent.act(state, rng), stay)

    def test_ppo_rollout_with_bc_partner(self):
        model = ActorCritic(self.kitchen.obs().shape[1])
        batch, metrics = collect(self.kitchen, model, "bc", 1, np.random.default_rng(0))
        self.assertEqual(metrics["steps"], 12)
        self.assertEqual(batch[0].shape[0], 12)  # only the PPO seat is recorded

    def test_bc_partner_is_seeded(self):
        def partner_actions(seed):
            self.kitchen.reset()
            rng = np.random.default_rng(seed)
            return [self.kitchen.scripted(1, "bc", rng) for _ in range(10)]
        self.assertEqual(partner_actions(5), partner_actions(5))

    def test_wrong_layout_rejected(self):
        with self.assertRaises(ValueError):
            BCKitchen("asymmetric_advantages", 12, {"bc": self.path})


if __name__ == "__main__":
    unittest.main()
