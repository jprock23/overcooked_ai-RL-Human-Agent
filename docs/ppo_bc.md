# PPO_BC: training the PPO chef with a behavior-cloned human partner

Self-play PPO learns to coordinate with a copy of itself, and its conventions do not have to suit people. PPO_BC (Carroll et al., 2019) replaces the self-play partner with a behavior-cloning (BC) model of human play. Everything else matches the self-play experiment in [the experiment report](experiment_report.md). The network, observations, GAE, clipped PPO update, shaped reward, horizon and learning rate all come from `class_project.py` unchanged.

On **Cramped Room**, with the same training budget (4,800 episodes, three seeds per method), PPO_BC delivered **2.48 orders per 200 steps** with a held-out human proxy. Self-play delivered **1.18** with the same proxy. With the scripted imperfect teammate the ranking reversed: self-play **4.19**, PPO_BC **3.18**. Training longer made self-play better with scripted partners and worse with human-like ones.

## Human models

`bc.py` reimplements the deprecated TensorFlow BC pipeline in PyTorch.

- **Data:** the cleaned 2019 human-human games on Cramped Room, which are already in `src/human_aware_rl/static/human_data/cleaned/`. These games were collected with the classic cooking rules, which match `old_dynamics=True` in our kitchen. Each game gives two training episodes, one from each player's perspective.
- **Observation:** the built-in 96-number hand-crafted features (`featurize_state_mdp`). These describe each chef's orientation, held object, distances to the nearest onion, dish, pot and serving tile, pot contents, and nearby walls.
- **Model:** a 96 → 64 → 64 → 6 ReLU MLP trained with cross-entropy, Adam (1e-3) and batch size 64. Validation games are held out by game, 15% of them. Training keeps the best validation loss and stops after 10 epochs without improvement.
- **Two separate models:**
  - **BC** is trained on the *train* split (28 episodes, 33,576 steps). It is the PPO_BC training partner.
  - **HP** (human proxy) is trained on the *test* split (10 episodes, 12,026 steps). It serves only for evaluation. No chef ever trains with it, so it stands in for a new human player.
- **Unstuck rule:** at play time a BC chef samples from its predicted distribution. Following the original paper, if a BC chef has not moved or turned for 3 steps, the actions it tried during those steps are excluded for that step. People often wait in the recordings, and without this rule two BC chefs can block each other indefinitely. `--stuck-time 0` disables the rule.

| Model | Validation accuracy | BC + BC orders | With greedy planner |
|---|---:|---:|---:|
| BC (train split) | 76.2% | 1.45 | 2.90 |
| HP (test split) | 74.2% | 1.30 (HP + HP) | 2.55 |

Orders are per 200-step episode, from 20 episodes alternating seats (`results/bc/bc_rollouts.csv`). Both models are much weaker teammates than the greedy planner. That matches the human data: people in these recordings move more slowly than a planner.

## PPO_BC training

`ppo_bc.py` adds a `BCKitchen` whose partner modes include `bc` and `hp`, then calls the existing `collect` and `update`. PPO controls seat `episode % 2` and the BC chef controls the other seat. The batch is 4 episodes, so the PPO chef learns from 800 decisions per update.

Each seed ran in two stages: 1,600 episodes from scratch, then 3,200 more from that checkpoint, with a new Adam optimizer at the start of stage 2. That gives **4,800 episodes (960k environment steps)** per seed. After stage 1 alone, PPO_BC was still improving and not yet clearly ahead of self-play (1.43 vs 1.36 orders with HP). Learning with a slow, noisy partner takes longer. Training orders with the BC partner reached 2.0–2.2 per episode by the end. Three seeds ran concurrently on a 2-core CPU, taking about 9 minutes for stage 1 and 18 minutes for stage 2.

**Equal-budget self-play control.** The main self-play checkpoint trained for only 800 episodes, and its training score was still rising at the end (2.58 → 2.70 orders over its last 200 episodes). To keep "different partner" separate from "more training", we also trained self-play for 4,800 episodes with seeds 7–9 (`class_project.py train --episodes 4800`, one stage). Self-play training scores leveled off at about 5 orders per episode after roughly 2,000 episodes.

## Results

Every focal chef played every partner for 40 episodes, 20 per seat, with seeds 10000–10039. All pairings used the same seeds. A cell shows mean orders per 200-step episode ± standard error. "SP 800" is the original 800-episode self-play setup (seed 7 is `results/ppo/main`). "SP 4800" is the equal-budget control.

| Focal chef | **Human proxy (HP)** | BC (training partner) | Imperfect greedy |
|---|---:|---:|---:|
| SP 800, seed 7 (main) | 1.25 ± 0.15 | 1.43 ± 0.15 | 3.58 ± 0.16 |
| SP 800, seed 8 | 1.62 ± 0.13 | 1.75 ± 0.12 | 3.17 ± 0.17 |
| SP 800, seed 9 | 1.20 ± 0.13 | 1.48 ± 0.14 | 3.08 ± 0.23 |
| SP 4800, seed 7 | 1.15 ± 0.14 | 1.02 ± 0.14 | 4.12 ± 0.06 |
| SP 4800, seed 8 | 0.78 ± 0.12 | 0.90 ± 0.13 | 4.20 ± 0.12 |
| SP 4800, seed 9 | 1.62 ± 0.17 | 1.40 ± 0.16 | 4.25 ± 0.09 |
| human-v2 (SP 800 + fine-tune) | 1.57 ± 0.11 | 1.45 ± 0.15 | 3.88 ± 0.06 |
| **PPO_BC 4800, seed 7** | **2.65 ± 0.13** | 2.23 ± 0.19 | 3.52 ± 0.14 |
| **PPO_BC 4800, seed 8** | **2.92 ± 0.17** | 2.20 ± 0.18 | 3.45 ± 0.17 |
| **PPO_BC 4800, seed 9** | **1.85 ± 0.15** | 2.08 ± 0.17 | 2.58 ± 0.22 |
| Greedy planner | 2.70 ± 0.19 | 2.98 ± 0.12 | 4.50 ± 0.08 |
| Random | 0.57 ± 0.08 | 0.50 ± 0.10 | 2.25 ± 0.19 |

Seed averages (min–max):

| Partner | SP 800 | SP 4800 | PPO_BC 4800 |
|---|---:|---:|---:|
| Human proxy | 1.36 (1.20–1.62) | 1.18 (0.78–1.62) | **2.48 (1.85–2.92)** |
| BC | 1.55 (1.43–1.75) | 1.11 (0.90–1.40) | **2.17 (2.08–2.23)** |
| Imperfect greedy | 3.27 (3.08–3.58) | **4.19 (4.12–4.25)** | 3.18 (2.58–3.53) |

**Summary:**

- **Human-like partners:** every PPO_BC seed beat every self-play seed with the held-out human proxy, at both training budgets. The two best PPO_BC seeds matched the hand-coded greedy planner. This is the paper's central finding: modeling humans during training helps when the partner behaves like a human.
- **More self-play hurts with people:** six times more self-play raised scores with the scripted planner (3.27 → 4.19) and lowered them with the human proxy (1.36 → 1.18) and with BC (1.55 → 1.11). The longer it trains, the more it settles into conventions that only a fast, precise partner shares.
- **Scripted partners favor self-play:** with the imperfect greedy partner, equal-budget self-play beat PPO_BC by about one order. A chef adapted to slow, human-like partners does not do better with a fast scripted planner. The imperfect planner is therefore a poor stand-in for a human teammate.
- **human-v2:** the fine-tune scored well with the imperfect greedy partner it was fine-tuned with, but with HP it was only slightly better than plain self-play.

**Limitations:**

- HP is trained on different games from BC, but it still comes from the same 2019 participant pool and the same model recipe. It is a proxy, not a person, so results with real players in the browser demo remain the decisive test.
- There are three seeds and one layout, and every chef sampled from its policy at evaluation time.
- PPO_BC trained in two stages with an optimizer reset. The self-play control trained in a single 4,800-episode stage.

## Reproduce

Needs `pandas` (to read the human data) plus the packages listed in the experiment report. Run from the repository root:

```bash
python -m unittest discover -s testing -p 'ppo_bc_test.py'

# 1. BC + human proxy (~1 min; caches featurized data in results/bc/cache/)
python -m human_aware_rl.ppo.ppo_bc bc --out results/bc

# 2. PPO_BC, two stages per seed (repeat with --seed 8 / 9 and matching output dirs)
python -m human_aware_rl.ppo.ppo_bc train --out results/ppo/ppo_bc_stage1 --bc results/bc/bc.pt --seed 7 --episodes 1600
python -m human_aware_rl.ppo.ppo_bc train --out results/ppo/ppo_bc --bc results/bc/bc.pt --seed 7 --episodes 3200 \
    --init results/ppo/ppo_bc_stage1/policy.pt

# equal-budget self-play control (repeat with --seed 8 / 9)
python -m human_aware_rl.ppo.class_project train --out results/ppo/sp_long_s7 --partner self --seed 7 --episodes 4800 --horizon 200

# 3. evaluation matrix (writes evaluation.csv and summary.csv, prints the table)
python -m human_aware_rl.ppo.ppo_bc evaluate --out results/ppo/ppo_bc_eval --bc results/bc/bc.pt --hp results/bc/hp.pt \
    --partners hp bc imperfect --models \
    sp_s7=results/ppo/main/policy.pt sp_s8=results/ppo/sp_s8/policy.pt sp_s9=results/ppo/sp_s9/policy.pt \
    sp_long_s7=results/ppo/sp_long_s7/policy.pt sp_long_s8=results/ppo/sp_long_s8/policy.pt \
    sp_long_s9=results/ppo/sp_long_s9/policy.pt \
    v2=results/ppo/human-v2/policy.pt ppo_bc_s7=results/ppo/ppo_bc/policy.pt \
    ppo_bc_s8=results/ppo/ppo_bc_s8/policy.pt ppo_bc_s9=results/ppo/ppo_bc_s9/policy.pt
```

To play with the PPO_BC chef in the browser demo, run `bash play-ppo.sh --model ppo_bc`. The checkpoint format is the same as the self-play chef's, so `class_ppo_agent.py` loads it unchanged.
