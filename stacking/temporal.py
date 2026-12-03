"""Build student (stage 6): a camera-only policy with a ~3 s observation history.

Per control step t a token e_t = MLP([Kinect depth latent, wrist latent, proprio, camera info]) is formed (proprio
already carries the previous action and the joint velocity). A causal dilated temporal convolution over the last
CONTEXT tokens (kernel 3, dilations 1-2-4-8: 31 steps = 3.1 s at 10 Hz) gives h_t; the action is MLP([h_t, e_t]).
No block positions, tower level or task state go in (env stage 6 makes the goal vector constant), so the policy has
to see what is left to stack, and decides by itself to go home and hold (the done state) when nothing is.

Why history: with the camera pose randomised per episode (wide viewpoints, pose hidden half the time) a single
frame does not tell how the image relates to the arm; a few seconds of the arm moving in view does.

Same code in training (sequences: scripts/build_dagger.py) and at run time (TokenBuffer, one step at a time). At an
episode start the buffer is filled with copies of the first token; training pads windows the same way.
Auxiliary heads (sim labels, discarded at deployment): Kinect / wrist geometry (as ActorCritic aux v2) and a build
head on h_t predicting [done state, tower level, pickable blocks left, holding] (env obs "build_label").
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ppo import RunningNorm, make_encoder, mlp, priv_fade_index

DILATIONS = (1, 2, 4, 8)
CONTEXT = 1 + 2 * sum(DILATIONS)          # receptive field in steps (31)
VEC_KEYS = ("proprio", "cam")


class CausalBlock(nn.Module):
    def __init__(self, d, dil):
        super().__init__()
        self.dil = dil
        self.conv = nn.Conv1d(d, d, 3, dilation=dil)
        self.proj = nn.Conv1d(d, d, 1)

    def forward(self, x):                  # x (B, d, T) -> (B, d, T - 2 dil): "valid" causal convolution
        y = self.proj(F.elu(self.conv(x)))
        return F.elu(x[:, :, 2 * self.dil:] + y)


class TemporalStudent(nn.Module):
    def __init__(self, dims: dict, d: int = 256, enc: str = "r18s", pretrained: bool = True, act_dim: int = 5):
        """dims: obs key -> shape (from the env observation space)."""
        super().__init__()
        self.d = d
        self.norms = nn.ModuleDict({k: RunningNorm(dims[k][0]) for k in VEC_KEYS + ("priv",)})
        c, s, _ = dims["depth"]
        self.encoder = make_encoder(enc, c, s, pretrained)
        wc, ws, _ = dims["wrist"]
        self.wrist_encoder = make_encoder(enc, wc, ws, pretrained)
        for e in (self.encoder, self.wrist_encoder):
            e.freeze_bn = True
        n_vec = sum(dims[k][0] for k in VEC_KEYS)
        self.token = nn.Sequential(nn.Linear(256 + 256 + n_vec, d), nn.ELU(), nn.Linear(d, d), nn.ELU())
        self.tcn = nn.ModuleList([CausalBlock(d, k) for k in DILATIONS])
        self.head = mlp(2 * d, (256, 256), act_dim)
        # auxiliary heads (training only)
        self.register_buffer("geo_idx", priv_fade_index(dims["priv"][0]))
        self.geo = mlp(256 + dims["cam"][0], (256,), len(self.geo_idx))
        self.wrist_geo = mlp(256, (256,), 8)
        self.build_head = mlp(d, (128,), 4)
        # aim head on [h, token]: gripper-frame offset to the expert's goal (block to grasp / support top while holding),
        # yaw error, close-now, holding (env obs "aim_label"); sharpens the features exactly where the student hovers
        self.aim_head = mlp(2 * d, (256,), 7)

    # ------------------------------------------------------------------ per step
    def latents(self, obs):
        return self.encoder(obs["depth"]), self.wrist_encoder(obs["wrist"])

    def tokens(self, obs, z=None, zw=None):
        """obs: batch of single steps (B, ...) -> tokens (B, d)."""
        if z is None:
            z, zw = self.latents(obs)
        x = torch.cat([z, zw] + [self.norms[k](obs[k]) for k in VEC_KEYS], -1)
        return self.token(x)

    def temporal(self, tok_seq):
        """tok_seq (B, T, d) with T >= CONTEXT -> h (B, T - CONTEXT + 1, d) for the last positions."""
        x = tok_seq.transpose(1, 2)
        for b in self.tcn:
            x = b(x)
        return x.transpose(1, 2)

    def act_from(self, h, tok):
        return self.head(torch.cat([h, tok], -1))

    # ------------------------------------------------------------------ sequences (training)
    def forward_windows(self, obs_seq, n_ctx: int):
        """obs_seq: dict of (B, n_ctx + L, ...) windows (context frames first, already padded at episode starts).
        Context frames are encoded without gradient. Returns actions (B, L, A), h (B, L, d), latents of the L frames."""
        B, T = obs_seq["proprio"].shape[:2]
        L = T - n_ctx
        flat = lambda x: x.reshape(B * x.shape[1], *x.shape[2:])
        ctx = {k: flat(v[:, :n_ctx]) for k, v in obs_seq.items()}
        cur = {k: flat(v[:, n_ctx:]) for k, v in obs_seq.items()}
        with torch.no_grad():
            t_ctx = self.tokens(ctx).reshape(B, n_ctx, -1) if n_ctx else None
        z, zw = self.latents(cur)
        t_cur = self.tokens(cur, z, zw).reshape(B, L, -1)
        seq = t_cur if t_ctx is None else torch.cat([t_ctx, t_cur], 1)
        h = self.temporal(seq)[:, -L:]
        return self.act_from(h, t_cur), h, z, zw

    def aux_losses(self, cur, z, zw, h, build_label):
        """cur: flat (B*L) step obs; h (B, L, d); build_label (B*L, 4)."""
        tgt = self.norms["priv"](cur["priv"])[:, self.geo_idx].clamp(-3.0, 3.0)
        out = {"geo": F.smooth_l1_loss(self.geo(torch.cat([z, self.norms["cam"](cur["cam"])], -1)), tgt)}
        lab = cur["wrist_label"]
        pred = self.wrist_geo(zw)
        mb, mt = lab[:, 5:6], lab[:, 9:10]
        out["wgeo"] = ((pred[:, :5] - lab[:, :5]) ** 2 * mb).sum() / (5 * mb.sum() + 1e-6) + \
            ((pred[:, 5:8] - lab[:, 6:9]) ** 2 * mt).sum() / (3 * mt.sum() + 1e-6)
        bp = self.build_head(h.reshape(-1, h.shape[-1]))
        out["build"] = F.binary_cross_entropy_with_logits(bp[:, 0], build_label[:, 0]) + \
            F.binary_cross_entropy_with_logits(bp[:, 3], build_label[:, 3]) + \
            5.0 * F.mse_loss(bp[:, 1:3], build_label[:, 1:3])
        return out

    def aim_loss(self, h, tok, lab):
        """lab (N, 8): offset x10 (3), sin/cos 2 dyaw (2), valid, close-now, holding."""
        pr = self.aim_head(torch.cat([h, tok], -1))
        m = lab[:, 5:6]
        off = (F.smooth_l1_loss(pr[:, :5], lab[:, :5], reduction="none") * m).sum() / (5 * m.sum() + 1e-6)
        return off * 10.0 + F.binary_cross_entropy_with_logits(pr[:, 5], lab[:, 6]) + \
            F.binary_cross_entropy_with_logits(pr[:, 6], lab[:, 7])

    def update_norms(self, obs):
        for k, n in self.norms.items():
            n.update(obs[k])


class TokenBuffer:
    """Run-time history: the last CONTEXT tokens per environment (sim vec envs or the robot, n = 1)."""

    def __init__(self, model: TemporalStudent, n: int, device):
        self.m, self.n = model, n
        self.buf = torch.zeros(n, CONTEXT, model.d, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)

    def reset(self, mask=None):
        """Mark environments whose NEXT observation starts an episode."""
        if mask is None:
            self.fresh[:] = True
        else:
            self.fresh |= torch.as_tensor(mask, dtype=torch.bool, device=self.buf.device)

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        """obs: batch dict of tensors for the n envs (one step) -> mean action (n, A)."""
        tok = self.m.tokens(obs)
        self.buf = torch.cat([self.buf[:, 1:], tok[:, None]], 1)
        if self.fresh.any():                       # episode start: history = copies of the first token
            self.buf[self.fresh] = tok[self.fresh][:, None].expand(-1, CONTEXT, -1)
            self.fresh[:] = False
        h = self.m.temporal(self.buf)[:, -1]
        return self.m.act_from(h, tok)

    @torch.no_grad()
    def build_probe(self) -> torch.Tensor:
        """Build-head prediction for the latest step (diagnostics: done prob, level, left, holding)."""
        h = self.m.temporal(self.buf)[:, -1]
        p = self.m.build_head(h)
        return torch.cat([torch.sigmoid(p[:, :1]), p[:, 1:3] * 6, torch.sigmoid(p[:, 3:])], -1)


HOME_REL = np.array([0.16 - 0.185, 0.10, 0.07])   # task_v3 build.home_tcp_m minus the nominal stack centre


def go_home_action(proprio) -> np.ndarray:
    """Deployable go-home action from proprio only (controller-frame TCP rel. the nominal stack centre, tool yaw):
    open jaws, rise clear of a tower first, servo to home, yaw 0."""
    tcp = proprio[6:9]
    yaw = float(np.arctan2(proprio[11], proprio[12]))
    a = np.zeros(5, np.float32)
    d = HOME_REL - tcp
    if np.hypot(tcp[0], tcp[1]) < 0.07 and tcp[2] < 0.085:
        d = np.array([0.0, 0.0, 0.095 - tcp[2]])
    a[:3] = np.clip(d / 0.01, -1, 1)
    a[3] = np.clip(-yaw / np.deg2rad(8.0), -1, 1)
    a[4] = 1.0
    return a


class StopRule:
    """Stop as classification (default since 2026-12-03): the build head, not the action head, decides when the build is
    over. Fires once p(done) > p_done and p(holding) < 0.5 for `confirm` consecutive steps; from then on the episode's
    actions are the scripted go-home (the env / robot then sees the usual done state: home + hold 3 s). Before it fires
    the env's done state is suppressed (done_gate False), so the student idling at home never counts as a stop.
    Same code in sim evaluation, DAgger rollouts and on the robot."""

    def __init__(self, n, p_done=0.5, confirm=5):
        self.n, self.p_done, self.confirm = n, p_done, confirm
        self.cnt = np.zeros(n, int)
        self.fired = np.zeros(n, bool)

    def reset(self, mask=None):
        m = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        self.cnt[m] = 0
        self.fired[m] = False

    def apply(self, idx, actions, probe, proprio):
        """Same as __call__ for the envs `idx` of a larger set (vec-env groups)."""
        idx = np.asarray(idx)
        ok = (probe[:, 0] > self.p_done) & (probe[:, 3] < 0.5)
        self.cnt[idx] = np.where(ok, self.cnt[idx] + 1, 0)
        self.fired[idx] |= self.cnt[idx] >= self.confirm
        out = np.array(actions, np.float32, copy=True)
        for j, e in enumerate(idx):
            if self.fired[e]:
                out[j] = go_home_action(proprio[j])
        return out, [None if self.fired[e] else False for e in idx]

    def __call__(self, actions, probe, proprio):
        """actions (n, 5), probe (n, 4) = TokenBuffer.build_probe(), proprio (n, 29) -> actions, done_gate per env."""
        ok = (probe[:, 0] > self.p_done) & (probe[:, 3] < 0.5)
        self.cnt = np.where(ok, self.cnt + 1, 0)
        self.fired |= self.cnt >= self.confirm
        out = np.array(actions, np.float32, copy=True)
        for j in np.nonzero(self.fired)[0]:
            out[j] = go_home_action(proprio[j])
        return out, [None if f else False for f in self.fired]
