"""Autoregressive model fitting, frozen-model BPTT, imagined TD(lambda).

Equations 1-3 of SuperMimic (arXiv:2610.28480v2). Reward/contact heads are
learned for this PhysX task; executed commands, clocks, dwell, holding windows,
observations, command costs and timeout are analytic. No PPO likelihood update.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .networks import WorldModel, Bundle, fixed_parameters
from .adapter import frozen_frame


def lambda_returns(rewards, dones, values, gamma=.995, lam=.95):
    target = values[-1]
    result = []
    for t in reversed(range(len(rewards))):
        target = rewards[t] + gamma * (1 - dones[t]) * ((1 - lam) * values[t + 1] + lam * target)
        result.append(target)
    return torch.stack(result[::-1])


def finite(name, value):
    if not torch.isfinite(value).all(): raise FloatingPointError(f'Nonfinite {name}')


class Agent:
    def __init__(self, adapter, ready, std, cfg, device):
        self.adapter, self.cfg = adapter, cfg
        self.model = WorldModel(adapter, cfg['wm_hidden'], cfg.get('amp', True)).to(device)
        self.bundle = Bundle(adapter, ready, std, cfg['seed'], cfg.get('amp', True)).to(device)
        self.model_opt = torch.optim.Adam(self.model.parameters(), lr=cfg['wm_lr'])
        self.actor_opts = [torch.optim.Adam(p.actor.parameters(), lr=lr) for p, lr in
                           zip(self.bundle.policies, cfg['actor_lr_by_stage'])]
        self.critic_opts = [torch.optim.Adam(p.critic.parameters(), lr=cfg['critic_lr']) for p in self.bundle.policies]
        self.model_updates = 0
        self.policy_updates = [0] * 4
        self.fit_batches = cfg['wm_batches']

    @torch.no_grad()
    def observe(self, record, train_worlds, fit_actor_norm=True):
        valid = record['valid'][:train_worlds].bool()
        frame = {k: record[k][:train_worlds][valid] for k in ('s', 'aux', 'c', 'ref', 'stage')}
        command, _ = self.adapter.command(record['action'][:train_worlds][valid], frame['stage'])
        self.model.in_norm.update(self.adapter.inputs(frame, command))
        self.model.out_norm.update(self.adapter.targets(frame['s'], record['next_s'][:train_worlds][valid]))
        if fit_actor_norm:
            for k, policy in enumerate(self.bundle.policies):
                mask = frame['stage'] == k
                if mask.any():
                    sub = {name: value[mask] for name, value in frame.items()}
                    policy.norm.update(self.adapter.observation(sub, k))
                    policy.critic_norm.update(self.adapter.critic_input(sub, k))

    def model_loss(self, window):
        frame = {key: window[key][0] for key in ('s', 'aux', 'c', 'ref', 'stage')}
        active = torch.ones_like(window['dense'][0])
        losses = []; state_errors = []; head_errors = []; weights = []
        scale = torch.maximum(self.model.out_norm.std(), self.adapter.error_floor)
        for t in range(len(window['action'])):
            # The last valid transition is retained; only later rows are masked.
            valid = active * window['valid'][t]
            frame, _, _, heads = self.model(frame, window['action'][t])
            truth = window['next_s'][t]
            error = self.adapter.targets(truth, frame['s'])
            error = torch.cat((error[:, :104], error[:, 104:] - truth[:, 107:]), -1)
            dynamics = (error / scale).square().mean(-1)
            dense = (heads[:, 0] - window['dense'][t]).square()
            events = F.binary_cross_entropy_with_logits(heads[:, 1:], window['events'][t], reduction='none').mean(-1)
            losses.append((dynamics + dense + events) * valid)
            state_errors.append(dynamics.detach() * valid)
            head_errors.append((dense.detach() + events.detach()) * valid)
            weights.append(valid)
            active = valid * (~window['boundary'][t]).float()
        total = torch.stack(weights).sum().clamp_min(1)
        return torch.stack(losses).sum() / total, torch.stack(state_errors).sum() / total, torch.stack(head_errors).sum() / total

    def fit(self, replay):
        rows = []
        used_batches = self.fit_batches
        for _ in range(used_batches):
            window = replay.windows(self.cfg['wm_batch_size'], self.cfg['wm_window'])
            loss, state_loss, head_loss = self.model_loss(window)
            finite('world-model loss', loss)
            self.model_opt.zero_grad(set_to_none=True); loss.backward()
            grad = nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
            finite('world-model gradient', grad); self.model_opt.step()
            self.model_updates += 1
            rows.append((float(loss.detach()), float(state_loss), float(head_loss)))
        self.model_opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            validation = replay.windows(self.cfg['wm_batch_size'], self.cfg['wm_window'], validation=True)
            val, val_state, val_head = self.model_loss(validation)
            first = {k: v[:1] for k, v in validation.items()}
            _, val_step, _ = self.model_loss(first)
            frame = {key: validation[key][0] for key in ('s', 'aux', 'c', 'ref', 'stage')}
            prediction, _, _, heads = self.model(frame, validation['action'][0])
            truth = validation['next_s'][0]
            error = self.adapter.targets(truth, prediction['s'])
            error = torch.cat((error[:, :104], error[:, 104:] - truth[:, 107:]), -1)
            error = error / torch.maximum(self.model.out_norm.std(), self.adapter.error_floor)
            valid = validation['valid'][0]
            reward_rmse = .1 * (((heads[:, 0] - validation['dense'][0]).square() * valid).sum() / valid.sum().clamp_min(1)).sqrt()
            predicted_gate = heads[:, 1].sigmoid() >= .5
            native_gate = validation['events'][0, :, 0] >= .5
            negative = (~native_gate).float() * valid; positive = native_gate.float() * valid
            gate_false_positive = (predicted_gate.float() * negative).sum() / negative.sum().clamp_min(1)
            gate_false_negative = ((~predicted_gate).float() * positive).sum() / positive.sum().clamp_min(1)
        result = dict(wm_loss=sum(x[0] for x in rows) / len(rows),
                      wm_state_loss=sum(x[1] for x in rows) / len(rows),
                      wm_head_loss=sum(x[2] for x in rows) / len(rows),
                      wm_val_loss=float(val), wm_val_state_loss=float(val_state),
                      wm_val_head_loss=float(val_head), wm_val_step_loss=float(val_step),
                      wm_val_dense_reward_rmse=float(reward_rmse),
                      wm_val_gate_false_positive_rate=float(gate_false_positive),
                      wm_val_gate_false_negative_rate=float(gate_false_negative),
                      wm_updates=self.model_updates, wm_fit_batches=used_batches)
        for name, lo, hi in [('q', 0, 46), ('qd', 46, 92), ('position', 92, 95),
                             ('rotation', 95, 98), ('velocity', 98, 104), ('contact', 104, 118)]:
            result['wm_val_' + name + '_loss'] = float((error[:, lo:hi].square().mean(-1) * valid).sum() / valid.sum().clamp_min(1))
        finite('world-model validation', val)
        reliable = (float(val_step) < self.cfg['max_wm_val_step_loss'] and
                    float(val_state) < self.cfg['max_wm_val_rollout_loss'] and
                    float(reward_rmse) < self.cfg.get('max_wm_val_dense_rmse', 1.))
        self.fit_batches = (max(self.cfg['wm_batches'], used_batches // 2) if reliable else
                            min(self.cfg.get('wm_max_batches', used_batches), used_batches * 2))
        return result

    def improve(self, replay):
        cfg, mdp = self.cfg, self.adapter
        stats = {}
        for k, policy in enumerate(self.bundle.policies):
            initial = replay.starts(k, cfg['imagination_batch_size'])
            if initial is None: continue
            frame = initial
            anchor_obs = mdp.observation(initial, k)
            with torch.no_grad(): anchor_action = policy(anchor_obs).clone()
            rewards = []; dones = []; values = []; critic_inputs = []
            survival = frame['s'].new_ones(len(frame['s']))
            objective = frame['s'].new_zeros(len(frame['s']))
            discount = 1.
            actor_opt, critic_opt = self.actor_opts[k], self.critic_opts[k]
            saved_actor = copy.deepcopy(policy.actor.state_dict())
            saved_adam = copy.deepcopy(actor_opt.state_dict())
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            with fixed_parameters(self.model, policy.critic):
                for _ in range(cfg['imagination_horizon']):
                    ci = mdp.critic_input(frame, k)
                    critic_inputs.append(ci.detach()); values.append(policy.value(ci).detach())
                    action = policy(mdp.observation(frame, k))
                    frame, reward, done, _ = self.model(frame, action)
                    finite('imagined state', frame['s'])
                    objective = objective + discount * survival * reward
                    survival = survival * (1 - done)
                    discount *= cfg['gamma']
                    rewards.append(reward.detach()); dones.append(done.detach())
                # Freeze critic weights, preserving its derivative to the final state.
                bootstrap = policy.value(mdp.critic_input(frame, k))
                objective = objective + discount * survival * bootstrap
                values.append(bootstrap.detach())
                loss = -objective.mean() / cfg['imagination_horizon']
                finite('analytic policy loss', loss); loss.backward()
                grad = nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.)
                finite('analytic policy gradient', grad); actor_opt.step()
            with torch.no_grad():
                after = policy(anchor_obs)
                drift = ((after - anchor_action) / policy.std.clamp_min(.001)).square().mean().sqrt()
            accepted = bool(torch.isfinite(drift) and drift <= cfg['max_action_drift_std'])
            if not accepted:
                policy.actor.load_state_dict(saved_actor); actor_opt.load_state_dict(saved_adam)
                for group in actor_opt.param_groups: group['lr'] = max(3e-7, group['lr'] * .5)
            else: self.policy_updates[k] += 1
            # TD(lambda) regression uses detached targets from this same rollout.
            rewards, dones, values = torch.stack(rewards), torch.stack(dones), torch.stack(values)
            targets = lambda_returns(rewards, dones, values, cfg['gamma'], cfg['gae_lambda']).detach().flatten()
            ci = torch.stack(critic_inputs).flatten(0, 1)
            for _ in range(cfg['critic_epochs']):
                value_loss = (policy.value(ci) - targets).square().mean()
                finite('critic loss', value_loss)
                critic_opt.zero_grad(set_to_none=True); value_loss.backward()
                vgrad = nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.)
                finite('critic gradient', vgrad); critic_opt.step()
            stats[k] = dict(policy_loss=float(loss.detach()), actor_gradient_norm=float(grad),
                            accepted=accepted, action_drift_std=float(drift),
                            actor_lr=actor_opt.param_groups[0]['lr'], policy_updates=self.policy_updates[k],
                            critic_loss=float(value_loss.detach()), imagined_reward=float(rewards.mean()),
                            imagined_survival=float(survival.detach().mean()))
        return stats

    def state_dict(self):
        return dict(model=self.model.state_dict(), bundle=self.bundle.state_dict(),
                    model_opt=self.model_opt.state_dict(), actor_opts=[o.state_dict() for o in self.actor_opts],
                    critic_opts=[o.state_dict() for o in self.critic_opts], model_updates=self.model_updates,
                    policy_updates=self.policy_updates, fit_batches=self.fit_batches)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model']); self.bundle.load_state_dict(state['bundle'])
        self.model_opt.load_state_dict(state['model_opt'])
        for opt, saved in zip(self.actor_opts, state['actor_opts']): opt.load_state_dict(saved)
        for opt, saved in zip(self.critic_opts, state['critic_opts']): opt.load_state_dict(saved)
        self.model_updates, self.policy_updates = state['model_updates'], list(state['policy_updates'])
        self.fit_batches = state.get('fit_batches', self.cfg['wm_batches'])
