"""HG-DAgger style fine-tune: teach the DQN the guardians' recovery decisions.

The Q-network's outputs are treated as action logits. Loss = cross-entropy on rescue (obs, action) pairs
+ cross-entropy on the base policy's own choices in clean traffic (an anchor, so clean driving does not regress).

usage: python finetune.py models/dqn_base models/dqn_guarded
"""

import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN

from common import env_config, make_env

HERE = Path(__file__).parent


def rescue_data():
    obs, act = [], []
    for path in sorted(glob.glob(str(HERE / "data" / "rescue_*.npz"))):
        d = np.load(path)
        obs.append(d["obs"])
        act.append(d["action"])
    return np.concatenate(obs).astype(np.float32), np.concatenate(act).astype(np.int64)


def anchor_data(model, cfg, episodes=15):
    env = make_env(**cfg)
    obs = []
    for seed in range(1000, 1000 + episodes):
        o, _ = env.reset(seed=seed)
        done = trunc = False
        while not (done or trunc):
            obs.append(o)
            a, _ = model.predict(o, deterministic=True)
            o, _, done, trunc, _ = env.step(a)
    obs = np.stack(obs).astype(np.float32)
    with torch.no_grad():
        labels = model.q_net(torch.as_tensor(obs).flatten(1)).argmax(1).numpy()
    return obs, labels


def main(src, dst, epochs=400, rescue_weight=2.0):
    model = DQN.load(HERE / src, device="cpu")
    ho, ha = rescue_data()
    ao, aa = anchor_data(model, env_config(src))
    print(f"rescue decisions: {len(ha)} (non-hold: {(ha != 1).sum()}), anchor states: {len(aa)}")
    net = model.q_net
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    ho_t, ha_t, ao_t, aa_t = (torch.as_tensor(x) for x in (ho, ha, ao, aa))
    for epoch in range(epochs):
        idx = torch.randint(0, len(aa_t), (256,))
        loss = rescue_weight * F.cross_entropy(net(ho_t.flatten(1)), ha_t) + F.cross_entropy(net(ao_t[idx].flatten(1)), aa_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 100 == 0:
            with torch.no_grad():
                acc = (net(ho_t.flatten(1)).argmax(1) == ha_t).float().mean()
            print(f"epoch {epoch} loss {loss.item():.3f} rescue-agreement {acc:.2f}")
    model.q_net_target.load_state_dict(net.state_dict())
    model.save(HERE / dst)
    (HERE / f"{dst}.json").write_text((HERE / f"{src}.json").read_text() if (HERE / f"{src}.json").exists() else "{}")
    print(f"saved {dst}.zip")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
