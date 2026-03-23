#!/usr/bin/env bash
# Single-task PPO experiment: BC init, 5 updates, 4 episodes per update, 4 PPO epochs.
# Logs every update: success_rate, mean_ep_reward, mean_steps, policy_loss, value_loss, entropy.
# Use --task_id 19 for YouTube task. Run from repo root:
#   ./bc_ppo/run_ppo_experiment.sh
#   or: python -m bc_ppo.train_ppo baseline/checkpoints/bc_final.pt --task_id 18 --n_episodes 4 --ppo_epochs 4 --num_updates 5 --headless

set -e
cd "$(dirname "$0")/.."
python -m bc_ppo.train_ppo baseline/checkpoints/bc_final.pt \
  --task_id 18 \
  --n_episodes 4 \
  --ppo_epochs 4 \
  --num_updates 5 \
  --out_dir bc_ppo/checkpoints \