"""PPO with an asymmetric (privileged) critic.

Actor inputs (deployable): proprio, goal, and in depth mode the preprocessed depth image + camera info.
  obs_mode="state": actor additionally gets `priv` (simulator state) -> DIAGNOSTIC policy only, never deployed.
Critic inputs: proprio, goal, priv (simulator state; training only).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        # robust to garbage rows (a block flung away in a simulation glitch once inflated a std ~2500x, which blinded
        # the policy to that input): drop non-finite rows and clamp; observations are scaled to O(1)
        x = x[torch.isfinite(x).all(-1)].clamp(-50.0, 50.0)
        if x.shape[0] == 0:
            return
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + n
        self.mean += delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class DepthEncoder(nn.Module):
    def __init__(self, in_ch, size, out=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
        )
        with torch.no_grad():
            n = self.net(torch.zeros(1, in_ch, size, size)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ELU())

    def forward(self, x):
        return self.fc(self.net(x))


class ResNetSmallEncoder(nn.Module):
    """ImageNet ResNet-18 truncated after layer2 (0.68 M params, about the size of DepthEncoder) + a stride-2 conv
    and FC -> out. conv1 is adapted to depth: RGB weights averaged, one copy per input channel (mask channel
    included). BatchNorm statistics are frozen once `freeze_bn` is set (RL: PPO ratios need a deterministic net)."""

    def __init__(self, in_ch, size, out=256, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data.mean(1, keepdim=True)                  # (64, 1, 7, 7)
        conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        conv1.weight.data = w.repeat(1, in_ch, 1, 1) / in_ch
        self.trunk = nn.Sequential(conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)   # 128 x size/8
        self.head = nn.Sequential(nn.Conv2d(128, 64, 3, 2, 1), nn.ELU())
        with torch.no_grad():
            n = self.head(self.trunk(torch.zeros(1, in_ch, size, size))).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ELU())
        self.freeze_bn = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.fc(self.head(self.trunk(x)))


def make_encoder(kind, in_ch, size, pretrained=True):
    return ResNetSmallEncoder(in_ch, size, pretrained=pretrained) if kind == "r18s" else DepthEncoder(in_ch, size)


def mlp(i, hs, o, act=nn.ELU):
    layers, d = [], i
    for h in hs:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def priv_fade_index(n_priv):
    """Entries of `priv` the depth actor may see while they fade out (privileged-information dropout):
    per block rel-to-TCP, rel-to-stack, yaw (sin/cos), tilt, in-stack, active; plus support top rel-to-TCP,
    support yaw, stack height. Never: contact flags, pending check, motor gain, friction, time, stage."""
    nb = (n_priv - 12) // 12
    idx = [12 * b + j for b in range(nb) for j in range(11)] + [12 * nb + j for j in range(6)]
    return torch.tensor(idx, dtype=torch.long)


class ActorCritic(nn.Module):
    def __init__(self, obs_space, act_dim, obs_mode="state", hidden=(256, 256), priv_fade=False, enc="cnn",
                 aux="v1", pretrained=True):
        """enc: "cnn" (DepthEncoder, random init) | "r18s" (ImageNet ResNet-18 up to layer2).
        aux: "v1" = original geometry head (Kinect latent -> all of priv, multi-view only).
             "v2" = geometry head on [latent, camera info] -> VISIBLE geometry only (priv_fade_index), for every
                    Kinect view, plus a wrist head (wrist latent -> gripper-frame block / support, masked by
                    visibility)."""
        super().__init__()
        self.obs_mode, self.enc_kind, self.aux = obs_mode, enc, aux
        dims = {k: v.shape for k, v in obs_space.spaces.items()}
        # depth actor with a fading copy of the block state ("pf" obs, built by the trainer). Without "pf" in
        # the observation (evaluation, hardware) the input is fully blanked: zeros + availability flag 0.
        self.priv_fade = bool(priv_fade and obs_mode == "depth")
        self.actor_vec_keys = ["proprio", "goal"] + (["cam"] if obs_mode == "depth" else ["priv"])
        self.critic_keys = ["proprio", "goal", "priv"]
        # motion history (env hist > 0): appended LAST to the actor and critic inputs, so a checkpoint without it
        # loads with zero-initialised extra input columns (scripts/train.py --init) and starts as the same policy
        self.has_hist = "hist" in dims
        if self.has_hist:
            self.critic_keys = self.critic_keys + ["hist"]
        self.norms = nn.ModuleDict({k: RunningNorm(dims[k][0]) for k in set(self.actor_vec_keys + self.critic_keys)})
        a_in = sum(dims[k][0] for k in self.actor_vec_keys)
        if obs_mode == "depth":
            c, s, _ = dims["depth"]
            self.encoder = make_encoder(enc, c, s, pretrained)
            a_in += 256
            self.encoder.freeze_bn = True        # RL default; the pretraining script unfreezes
        self.has_wrist = "wrist" in dims       # gripper camera: its own encoder (different geometry and statistics)
        if self.has_wrist:
            wc, ws, _ = dims["wrist"]
            self.wrist_encoder = make_encoder(enc, wc, ws, pretrained)
            a_in += 256
            self.wrist_encoder.freeze_bn = True
        self.multiview = "depth_b" in dims
        if self.priv_fade:
            self.register_buffer("pf_idx", priv_fade_index(dims["priv"][0]))
            a_in += len(self.pf_idx) + 1
        if self.has_hist:
            a_in += dims["hist"][0]
        if self.multiview:
            self.norms["cam_b"] = self.norms["cam"]          # same statistics for every view
        if obs_mode == "depth" and aux == "v2":
            self.register_buffer("geo_idx", priv_fade_index(dims["priv"][0]))
            self.geo = mlp(256 + dims["cam"][0], (256,), len(self.geo_idx))
            if self.has_wrist:
                self.wrist_geo = mlp(256, (256,), 8)
        elif self.multiview:                   # v1: robot-frame geometry from the depth latent (sim labels)
            self.geo = mlp(256, (256,), dims["priv"][0])
        self.actor = mlp(a_in, hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic = mlp(sum(dims[k][0] for k in self.critic_keys), hidden, 1)

    def update_norms(self, obs):
        for k, n in self.norms.items():
            if k != "cam_b":                  # shared with "cam"
                n.update(obs[k])

    def actor_features(self, obs, view: str = "", z=None, zw=None):
        """view "" = the acting camera; "_b" = the second camera of the same state (multi-view losses)."""
        x = [self.norms[k](obs[k + view] if k == "cam" else obs[k]) for k in self.actor_vec_keys]
        if self.obs_mode == "depth":
            x.append(self.encoder(obs["depth" + view]) if z is None else z)
        if self.has_wrist:                     # one wrist camera per state: shared by every Kinect view
            x.append(self.wrist_encoder(obs["wrist"]) if zw is None else zw)
        if self.priv_fade:
            x.append(self.pf_features(obs, x[0].shape[0], x[0].device))
        if self.has_hist:
            x.append(self.norms["hist"](obs["hist"]))
        return torch.cat(x, -1)

    def pf_features(self, obs, n, dev):
        """Normalised (noised) block state times its availability flag, plus the flag."""
        if "pf" not in obs:
            return torch.zeros(n, len(self.pf_idx) + 1, device=dev)
        pf, flag = obs["pf"][:, :-1], obs["pf"][:, -1:]
        nm = self.norms["priv"]
        z = torch.clamp((pf - nm.mean[self.pf_idx]) / torch.sqrt(nm.var[self.pf_idx] + 1e-8), -nm.clip, nm.clip)
        return torch.cat([z * flag, flag], -1)

    @torch.no_grad()
    def make_pf(self, priv, level, keep):
        """Trainer-side corruption, stored in the rollout so PPO's ratios use the same input.
        level in [0,1]: gaussian noise of 2*level std; keep: per-env bool (False = blanked this episode)."""
        nm = self.norms["priv"]
        p = priv[:, self.pf_idx]
        p = p + torch.randn_like(p) * (2.0 * level) * torch.sqrt(nm.var[self.pf_idx] + 1e-8)
        return torch.cat([p, keep.float()[:, None]], -1)

    def encode_all(self, obs):
        """Every image latent of a batch, computed once (PPO update: the policy, multi-view and geometry losses
        share them instead of re-running the encoders 5x / 4x per minibatch; identical values and gradients)."""
        c = {"": self.encoder(obs["depth"])}
        if self.multiview:
            c["_b"] = self.encoder(obs["depth_b"])
        if self.has_wrist:
            c["w"] = self.wrist_encoder(obs["wrist"])
        return c

    def geo_losses(self, obs, c=None):
        """v2 supervised auxiliary losses (sim labels; heads are discarded at deployment)."""
        out = {}
        # targets clipped to +-3 std + Huber: with 12 block slots (task_v3) the rarely filled slots have tiny
        # variance, so a present block is ~10 std out and a squared loss on it swamped the shared encoder
        # (aux_geo 4-20 vs ~0.05 with 6 slots; the student then could not fit the teacher at all)
        tgt = self.norms["priv"](obs["priv"])[:, self.geo_idx].clamp(-3.0, 3.0)
        views = [""] + (["_b"] if self.multiview else [])
        ls = []
        for v in views:
            z = self.encoder(obs["depth" + v]) if c is None else c[v]
            ls.append(F.smooth_l1_loss(self.geo(torch.cat([z, self.norms["cam"](obs["cam" + v])], -1)), tgt))
        out["geo"] = sum(ls) / len(ls)
        if self.has_wrist and "wrist_label" in obs:
            lab = obs["wrist_label"]
            pred = self.wrist_geo(self.wrist_encoder(obs["wrist"]) if c is None else c["w"])
            mb, mt = lab[:, 5:6], lab[:, 9:10]
            eb = ((pred[:, :5] - lab[:, :5]) ** 2 * mb).sum() / (5 * mb.sum() + 1e-6)
            et = ((pred[:, 5:8] - lab[:, 6:9]) ** 2 * mt).sum() / (3 * mt.sum() + 1e-6)
            out["wgeo"] = eb + et
        return out

    def multiview_losses(self, obs, c=None, mua=None):
        """Action consistency, robot-frame geometry prediction and latent consistency across two views."""
        za, zb = (self.encoder(obs["depth"]), self.encoder(obs["depth_b"])) if c is None else (c[""], c["_b"])
        zw = None if c is None else c.get("w")
        mua = self.actor(self.actor_features(obs, "", za, zw)) if mua is None else mua
        mub = self.actor(self.actor_features(obs, "_b", zb, zw))
        target = self.norms["priv"](obs["priv"])
        out = {"cons": ((mua - mub) ** 2).mean(), "lat": ((za - zb) ** 2).mean()}
        if self.aux == "v1":
            out["geo"] = 0.5 * (((self.geo(za) - target) ** 2).mean() + ((self.geo(zb) - target) ** 2).mean())
        return out

    def dist(self, obs, c=None):
        mu = self.actor(self.actor_features(obs) if c is None else self.actor_features(obs, "", c[""], c.get("w")))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.critic(torch.cat([self.norms[k](obs[k]) for k in self.critic_keys], -1)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)


class PPO:
    def __init__(self, model: ActorCritic, lr=3e-4, clip=0.2, epochs=5, minibatches=8, gamma=0.99, lam=0.95,
                 vf_coef=0.5, ent_coef=0.0, max_grad=0.5, target_kl=0.03, device="cpu",
                 mv_coef=(1.0, 0.5, 0.05)):
        self.m, self.dev = model.to(device), device
        self.opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        self.clip, self.epochs, self.mb = clip, epochs, minibatches
        self.gamma, self.lam, self.vf, self.ent, self.max_grad, self.target_kl = gamma, lam, vf_coef, ent_coef, max_grad, target_kl
        self.mv_coef = mv_coef               # (action consistency, geometry, latent consistency)
        self.bc_coef = 0.0                   # set by the trainer (annealed) when a teacher is given
        self.pg_coef = 1.0                   # 0 = pure distillation (DAgger): teacher matching + aux, no policy gradient
        self.max_log_std = None              # per-dim cap on the exploration noise (trainer --max-std)

    def clamp_std(self):
        if self.max_log_std is not None:
            with torch.no_grad():
                self.m.log_std.copy_(torch.minimum(self.m.log_std, self.max_log_std.to(self.m.log_std.device)))

    def gae(self, rew, val, next_val, terminal, boundary):
        """terminal: no bootstrap (true task end). boundary: episode ended (terminal OR truncated) -> cut the
        advantage chain; for truncations next_val holds V(final_obs) so the value is still bootstrapped."""
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = 0
        for t in reversed(range(T)):
            delta = rew[t] + self.gamma * next_val[t] * (1 - terminal[t]) - val[t]
            last = delta + self.gamma * self.lam * (1 - boundary[t]) * last
            adv[t] = last
        return adv, adv + val

    def update(self, batch):
        obs, act, logp_old, adv, ret = batch["obs"], batch["act"], batch["logp"], batch["adv"], batch["ret"]
        N = act.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
        n_upd = 0
        for ep in range(self.epochs):
            perm = torch.randperm(N, device=self.dev)
            for idx in perm.chunk(self.mb):
                o = {k: v[idx] for k, v in obs.items()}
                c = self.m.encode_all(o) if self.m.obs_mode == "depth" else None
                d = self.m.dist(o, c)
                logp = d.log_prob(act[idx]).sum(-1)
                ratio = (logp - logp_old[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                v = self.m.value(o)
                vl = 0.5 * ((v - ret[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = self.pg_coef * pg + self.vf * vl - self.ent * ent
                if "teacher_mu" in batch and self.bc_coef > 0:   # teacher action matching (privileged teacher)
                    t_mu = batch["teacher_mu"][idx]
                    diff = d.mean - t_mu
                    # actions are clipped to [-1, 1]: past the limit in the teacher's direction is the same action
                    diff = torch.where(((t_mu >= 0.999) & (diff > 0)) | ((t_mu <= -0.999) & (diff < 0)),
                                       torch.zeros_like(diff), diff)
                    se = (diff ** 2).mean(-1)
                    if "teacher_mask" in batch:      # imitate only where the teacher is valid
                        w = batch["teacher_mask"][idx]
                        bc = (se * w).sum() / w.sum().clamp(min=1.0)
                    else:
                        bc = se.mean()
                    loss = loss + self.bc_coef * bc
                    stats["bc"] = stats.get("bc", 0.0) + bc.item()
                if getattr(self.m, "multiview", False):
                    mv = self.m.multiview_losses(o, c, d.mean)
                    loss = loss + self.mv_coef[0] * mv["cons"] + self.mv_coef[1] * mv.get("geo", 0.0) + self.mv_coef[2] * mv["lat"]
                    for k_, v_ in mv.items():
                        stats["mv_" + k_] = stats.get("mv_" + k_, 0.0) + v_.item()
                if getattr(self.m, "aux", "v1") == "v2" and self.m.obs_mode == "depth":
                    gl = self.m.geo_losses(o, c)
                    loss = loss + self.mv_coef[1] * sum(gl.values())
                    for k_, v_ in gl.items():
                        stats["aux_" + k_] = stats.get("aux_" + k_, 0.0) + v_.item()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.m.parameters(), self.max_grad)
                self.opt.step()
                self.clamp_std()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - logp_old[idx])).mean().item()
                    stats["pi_loss"] += pg.item(); stats["v_loss"] += vl.item(); stats["entropy"] += ent.item()
                    stats["kl"] += kl; stats["clipfrac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                    n_upd += 1
            if self.pg_coef > 0 and stats["kl"] / max(1, n_upd) > self.target_kl:
                break
        return {k: v / max(1, n_upd) for k, v in stats.items()}
