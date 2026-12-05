# Gremlin & Guardian: Driver

The driving version of Gremlin & Guardian. It shows that the method also works outside robot arms.

A learned driving policy drives live in a highway sim. Gremlins break it. Each break saves as a test case that replays exactly. Guardians take the wheel and rescue it. Each rescue saves as a recovery demo in the policy's own observation and action space. A fine-tune on the rescues then targets the saved breaks.

## Run it

```bash
cd driver
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python highway-env stable-baselines3 aiohttp torch
.venv/bin/python app.py models/hf_dqn_1hz   # http://localhost:8790
```

## Play

- **Gremlin.** Click the road ahead to drop a cone. Press **B** to brake-check the car ahead. Press **C** to make a car cut in.
- **Guardian.** Press **T** (or any steering key) to take the wheel. **A / D** or the arrow keys change lane. **W / S** speed up or slow down. **H** hands the wheel back. Survive to the end of the 30 s run to save the rescue.

## What is real

| Part | Status |
|---|---|
| Driving policy | Real and learned. Pretrained SB3 DQN from Hugging Face, `manuelFabiano/highway-fast-v0` (MLP 256x256, gamma 0.9, 460k steps on clean `highway-fast-v0` traffic). No gremlins and no recovery data in its training. We load only its raw weights (`torch.load(weights_only=True)`) into a fresh DQN, so none of its pickled data runs. The upload has no model card, so we infer its config (5x5 kinematics observation, 1 decision per second) from its saved spaces. |
| Sim | Real. highway-env 3-lane highway, kinematic bicycle model, IDM traffic. The server is the single source of truth. |
| Browser view | Real poses. Three.js draws every car and cone from the sim's own (x, y, heading), streamed at 20 Hz and interpolated. The car models, trees and rails are decoration. |
| Breaks | Real. `data/breaks.jsonl` stores seed, attacks with sim step, break step and reason. `replay.py` replays them with no human and reproduces the crash. |
| Rescues | Real. `data/rescue_*.npz` stores the kinematics observation the policy sees (5x5 for the demo policy) and the guardian's action for every decision while the guardian drives. |
| Fine-tune | Real. `finetune.py` does an HG-DAgger style supervised update of the Q-network on rescues, plus an anchor on the base policy's own clean-traffic choices. |

## What is simplified or mocked

- **Meta-actions, not raw steering.** The policy and the guardian both choose from 5 meta-actions (lane left, lane right, faster, slower, hold). The policy decides once a second. A guardian key press acts at once. highway-env's low-level controller turns them into steering and throttle. We chose this so rescue data lands in the exact action space the policy uses.
- **Traffic cars do not collide with each other.** This is highway-env's `highway-fast` default. Only the ego car checks collisions.
- **Gremlin attacks are scripted effects** triggered by the player: a cone obstacle, a lead car that drops 10 m/s and holds 0 target speed, and an IDM car spawned 9 m ahead in the next lane that steers into the ego lane.
- **A takeover counts as a break.** If a guardian takes over after an attack and survives, the attack also saves as a test case (reason `takeover`), because a human judged it would fail.
- **Car models are boxes.** No sim meshes exist for highway-env vehicles.

## Files

- `app.py`: aiohttp server, sim loop, WebSocket, gremlin and guardian handling, saving.
- `index.html`: Three.js view and controls.
- `gremlins.py`: the three attacks, shared by the server and the replay.
- `common.py`: one env config for training, play and replay.
- `train_vec.py`: our own DQN / PPO training. Our 30 to 40 minute runs drove worse than the downloaded model, so the demo does not use them.
- `replay.py`: crash rate of any model on all saved breaks.
- `finetune.py`: fine-tune on rescues.

## Numbers

Clean traffic, no gremlins, 30 s runs, seeds 0 to 29, from `python replay.py --clean 30 <model>`:

| Policy | Crashes |
|---|---|
| Downloaded DQN (`hf_dqn_1hz`, used in the demo) | 4 / 30 (13%) |
| Our DQN, 30k steps (`dqn_base`) | 15 / 20 (75%) |
| Our DQN, 200k steps, gamma 0.9 (`dqn_g90`) | 20 / 30 (67%) |

Live tests in the browser: a cut-in and a cone attack each caused a crash that saved to `data/breaks.jsonl`. A takeover survived the run and saved 59 guardian decisions to a rescue file. `replay.py` reproduced 5 of 5 saved crashes with no human. Those tests ran on the old `dqn_base` policy. Their files are in `data/breaks_dqn_base_old.jsonl` and `data/old_base/`.

The retrain step (stretch) is built (`finetune.py`, `replay.py`) but has no before and after numbers yet. It needs rescues recorded on the demo policy.

## AI tools used

- Claude Code (Claude Opus 5.5) wrote the code, trained and compared policies, found the pretrained model and drove the browser to test it.
- No other AI tools.
