"""Autoregressive model fitting, frozen-model BPTT, native TD(lambda).

Equations 1-3 of SuperMimic (arXiv:2610.28480v2). Reward/contact heads are
learned for this PhysX task; executed commands, clocks, dwell, holding windows,
observations, command costs and timeout are analytic. No PPO likelihood update.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .networks import WorldModels, Bundle, fixed_parameters
from .adapter import frozen_frame
from .contact import contact_loss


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
    def __init__(self, adapter, ready, std, cfg, device, physical_rewards=None):
        self.adapter, self.cfg = adapter, cfg
        self.physical_rewards = physical_rewards
        self.horizons = cfg.get('imagination_horizon_by_stage', [cfg['imagination_horizon']] * 4)
        scope, sampling = cfg.get('wm_scope', 'shared'), cfg.get('wm_sampling', 'pooled')
        if sampling not in ('pooled', 'balanced') or (scope == 'per_stage' and sampling != 'balanced'):
            raise ValueError('Private world models require balanced stage sampling')
        if sampling == 'balanced' and (cfg['wm_batches'] % 4 or cfg['wm_batches'] < 4):
            raise ValueError('Balanced fitting needs a positive multiple of four TOTAL batches')
        self.model = WorldModels(adapter, cfg['wm_hidden'], cfg.get('amp', True), scope, cfg['seed']).to(device)
        self.bundle = Bundle(adapter, ready, std, cfg['seed'], cfg.get('amp', True)).to(device)
        self.model_opts = [torch.optim.Adam(m.parameters(), lr=cfg['wm_lr']) for m in self.model.members]
        self.model_opt = self.model_opts[0]  # legacy diagnostic convenience
        self.model_updates_by_stage = [0] * 4
        self.actor_opts = [torch.optim.Adam(p.actor.parameters(), lr=lr) for p, lr in
                           zip(self.bundle.policies, cfg['actor_lr_by_stage'])]
        self.critic_opts = [torch.optim.Adam(p.critic.parameters(), lr=cfg['critic_lr']) for p in self.bundle.policies]
        self.model_updates = 0
        self.policy_updates = [0] * 4
        self.fit_batches = cfg['wm_batches']
        self.critic_updates = [0] * 4
        self.guard_best = [None] * 4
        self.guard_rollbacks = [0] * 4

    @torch.no_grad()
    def observe(self, record, train_worlds, fit_actor_norm=True):
        valid = record['valid'][:train_worlds].bool()
        frame = {k: record[k][:train_worlds][valid] for k in ('s', 'aux', 'c', 'ref', 'stage')}
        command, _ = self.adapter.command(record['action'][:train_worlds][valid], frame['stage'])
        inputs = self.adapter.inputs(frame, command)
        targets = self.adapter.targets(frame['s'], record['next_s'][:train_worlds][valid])
        for k, model in enumerate(self.model.members):
            mask = frame['stage'] == k if self.model.scope == 'per_stage' else torch.ones_like(frame['stage'], dtype=torch.bool)
            model.in_norm.update(inputs[mask]); model.out_norm.update(targets[mask])
        if fit_actor_norm:
            for k, policy in enumerate(self.bundle.policies):
                mask = frame['stage'] == k
                if mask.any():
                    sub = {name: value[mask] for name, value in frame.items()}
                    policy.norm.update(self.adapter.observation(sub, k))
                    policy.critic_norm.update(self.adapter.critic_input(sub, k))

    def model_loss(self, window, stage=None):
        frame = {key: window[key][0] for key in ('s', 'aux', 'c', 'ref', 'stage')}
        model = self.model.for_stage(stage) if stage is not None else self.model
        active = torch.ones_like(window['dense'][0])
        losses = []; state_errors = []; head_errors = []; weights = []
        scale = torch.maximum(self.model.scales(frame['stage']), self.adapter.error_floor)
        for t in range(len(window['action'])):
            # The last valid transition is retained; only later rows are masked.
            valid = active * window['valid'][t]
            frame, _, _, heads = model(frame, window['action'][t])
            truth = window['next_s'][t]
            error = self.adapter.targets(truth, frame['s'])
            error = torch.cat((error[:, :104], error[:, 104:] - truth[:, 107:]), -1)
            dynamics = (error / scale).square().mean(-1)
            if self.cfg.get('contact_loss_weight', 0) and stage in (0, 1):
                dynamics = dynamics + self.cfg['contact_loss_weight'] * contact_loss(frame['s'], truth, frame['c'])
            dense = (heads[:, 0] - window['dense'][t]).square()
            events = F.binary_cross_entropy_with_logits(heads[:, 1:], window['events'][t], reduction='none').mean(-1)
            losses.append((dynamics + dense + events) * valid)
            state_errors.append(dynamics.detach() * valid)
            head_errors.append((dense.detach() + events.detach()) * valid)
            weights.append(valid)
            active = valid * (~window['boundary'][t]).float()
        total = torch.stack(weights).sum().clamp_min(1)
        return torch.stack(losses).sum() / total, torch.stack(state_errors).sum() / total, torch.stack(head_errors).sum() / total

    @torch.no_grad()
    def validate_model(self, validation, stage=None):
        model = self.model.for_stage(stage) if stage is not None else self.model
        val, val_state, val_head = self.model_loss(validation, stage)
        first = {k: v[:1] for k, v in validation.items()}
        _, val_step, _ = self.model_loss(first, stage)
        frame = {key: validation[key][0] for key in ('s', 'aux', 'c', 'ref', 'stage')}
        prediction, _, _, heads = model(frame, validation['action'][0])
        truth = validation['next_s'][0]
        error = self.adapter.targets(truth, prediction['s'])
        error = torch.cat((error[:, :104], error[:, 104:] - truth[:, 107:]), -1)
        error = error / torch.maximum(self.model.scales(frame['stage']), self.adapter.error_floor)
        valid = validation['valid'][0]
        reward_rmse = .1 * (((heads[:, 0] - validation['dense'][0]).square() * valid).sum() / valid.sum().clamp_min(1)).sqrt()
        predicted_gate = heads[:, 1].sigmoid() >= .5
        native_gate = validation['events'][0, :, 0] >= .5
        negative = (~native_gate).float() * valid; positive = native_gate.float() * valid
        positives, negatives = int(positive.sum()), int(negative.sum())
        gate_false_positive = (predicted_gate.float() * negative).sum() / negative.sum().clamp_min(1)
        gate_false_negative = ((~predicted_gate).float() * positive).sum() / positive.sum().clamp_min(1)
        audit = {key: validation[key][0] for key in ('s', 'aux', 'c', 'ref', 'stage')}
        alive = torch.ones_like(valid); position_error = torch.zeros_like(valid); position_count = 0.
        for t in range(len(validation['action'])):
            audit, _, _, _ = model(audit, validation['action'][t])
            mask = alive * validation['valid'][t]
            position_error += (audit['s'][:, 92:95] - validation['next_s'][t, :, 92:95]).square().mean(-1) * mask
            position_count += mask.sum()
            alive = mask * (~validation['boundary'][t]).float()
        position_rmse = (position_error.sum() / position_count.clamp_min(1)).sqrt()
        result = dict(wm_val_loss=float(val), wm_val_state_loss=float(val_state),
                  wm_val_head_loss=float(val_head), wm_val_step_loss=float(val_step),
                  wm_val_dense_reward_rmse=float(reward_rmse),
                  wm_val_gate_positive_rows=positives, wm_val_gate_negative_rows=negatives,
                  wm_val_gate_false_positive_rate=float(gate_false_positive) if negatives else None,
                  wm_val_gate_false_negative_rate=float(gate_false_negative) if positives else None,
                  wm_val_position_rollout_rmse=float(position_rmse))
        for name, lo, hi in [('q', 0, 46), ('qd', 46, 92), ('position', 92, 95),
                         ('rotation', 95, 98), ('velocity', 98, 104), ('contact', 104, 118)]:
            result['wm_val_' + name + '_loss'] = float((error[:, lo:hi].square().mean(-1) * valid).sum() / valid.sum().clamp_min(1))
        if self.physical_rewards is not None and stage in (0, 1):
            action = validation['action'][0]
            _, cost = self.adapter.command(action, frame['stage'])
            dense, _ = self.physical_rewards(stage, prediction, action, frame['aux'][:, 4])
            native = .1 * validation['dense'][0] - cost
            result['wm_val_actor_dense_rmse'] = float(((dense - native).square() * valid).sum().div(valid.sum().clamp_min(1)).sqrt())
        finite('world-model validation', val)
        result['ready'] = (float(val_step) < self.cfg['max_wm_val_step_loss'] and
                    float(val_state) < self.cfg['max_wm_val_rollout_loss'] and
                    result.get('wm_val_actor_dense_rmse', float(reward_rmse)) < self.cfg.get('max_wm_val_dense_rmse', 1.) and
                    float(position_rmse) < self.cfg['max_wm_position_rmse'])
        return result

    def fit(self, replay, contact_replay=None):
        rows = []; used_batches = self.fit_batches
        balanced = self.cfg.get('wm_sampling', 'pooled') == 'balanced'
        for batch in range(used_batches):
            stage = batch % 4 if balanced else None
            size, length = self.cfg['wm_batch_size'], self.cfg['wm_window']
            if contact_replay is not None and stage in (0, 1):
                archive = contact_replay.windows(size // 2, length, stage=stage)
                online = replay.windows(size - size // 2, length, stage=stage)
                if online is None:
                    window = archive
                else:
                    window = {key: torch.cat((online[key], archive[key]), 1)
                              for key in online.keys() & archive.keys()}
            else:
                window = replay.windows(size, length, stage=stage)
            if window is None: continue
            member = self.model.for_stage(stage or 0)
            opt = self.model_opts[stage if self.model.scope == 'per_stage' else 0]
            loss, state_loss, head_loss = self.model_loss(window, stage)
            finite('world-model loss', loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            grad = nn.utils.clip_grad_norm_(member.parameters(), 1.)
            finite('world-model gradient', grad); opt.step(); opt.zero_grad(set_to_none=True)
            self.model_updates += 1
            if stage is not None: self.model_updates_by_stage[stage] += 1
            rows.append((float(loss.detach()), float(state_loss), float(head_loss)))
        if not rows: raise ValueError('No valid world-model training windows')
        by_stage = {}
        for stage in range(4):
            length = self.horizons[stage] if self.physical_rewards is not None else self.cfg['wm_window']
            window = replay.windows(self.cfg['wm_batch_size'], min(length, replay.steps), validation=True, stage=stage)
            by_stage[stage] = self.validate_model(window, stage) if window is not None else dict(ready=False)
            if contact_replay is not None and stage in (0, 1):
                from .contact_experiment import validate_contact
                contact = self.cfg['contact']
                audit = validate_contact(self, contact_replay.validation_window(
                    stage, length, self.cfg['wm_batch_size'], self.cfg['seed'] + stage), stage)
                row = by_stage[stage]
                row['ready'] = (row['ready'] and audit['positive'] >= contact['min_validation_positives'] and
                                audit['negative'] >= contact['min_validation_positives'] and
                                audit['oracle_mismatches'] == 0 and audit['recall'] >= contact['min_gate_recall'] and
                                audit['false_positive_rate'] <= contact['max_gate_false_positive'])
                row.update({f'wm_physical_gate_{key}': value for key, value in audit.items() if value is not None})
        if balanced:
            present = [row for row in by_stage.values() if 'wm_val_loss' in row]
            result = {key: sum(row[key] for row in present) / len(present)
                      for key in present[0] if key != 'ready' and all(isinstance(row.get(key), (int, float)) for row in present)} if present else {}
        else:
            result = self.validate_model(replay.windows(self.cfg['wm_batch_size'], self.cfg['wm_window'], validation=True))
            result.pop('ready')
        result.update(wm_loss=sum(x[0] for x in rows) / len(rows),
                      wm_state_loss=sum(x[1] for x in rows) / len(rows),
                      wm_head_loss=sum(x[2] for x in rows) / len(rows),
                      wm_by_stage=by_stage, wm_ready_by_stage=[by_stage[k]['ready'] for k in range(4)],
                      wm_updates=self.model_updates, wm_updates_by_stage=list(self.model_updates_by_stage),
                      wm_fit_batches=len(rows), wm_requested_batches=used_batches)
        reliable = all(result['wm_ready_by_stage'])
        if self.cfg.get('wm_adaptive_batches', True):
            self.fit_batches = (max(self.cfg['wm_batches'], used_batches // 2) if reliable else
                                min(self.cfg.get('wm_max_batches', used_batches), used_batches * 2))
            if balanced: self.fit_batches = max(4, self.fit_batches // 4 * 4)
        return result

    def fit_critics(self, replay, stages=None):
        """Ground values in native deterministic-policy transitions, never fantasies.

        Native terminal states are captured before reset. Success/failure/timeout
        and every skill handoff cut targets. Exploration rows train the dynamics
        but do not redefine the value of the deterministic deployed policy.
        """
        cfg = self.cfg; result = {}
        length = min(cfg['critic_window'], replay.steps, replay.capacity)
        for k, policy in enumerate(self.bundle.policies):
            if stages is not None and k not in stages: continue
            window = replay.windows(cfg['critic_batch_size'], length, stage=k, deterministic_only=True)
            if window is None: continue
            shape = window['reward'].shape
            frame = {key: window[key].flatten(0, 1) for key in ('s', 'aux', 'c', 'ref', 'stage')}
            next_frame = dict(frame, s=window['next_s'].flatten(0, 1), aux=window['next_aux'].flatten(0, 1))
            ci = self.adapter.critic_input(frame, k)
            with torch.no_grad():
                next_values = policy.value(self.adapter.critic_input(next_frame, k), target=True).reshape(shape)
                padded = torch.cat((torch.zeros_like(next_values[:1]), next_values))
                targets = lambda_returns(window['reward'], window['boundary'].float(), padded,
                                         cfg['gamma'], cfg['gae_lambda']).clamp_max(40.2)
                continuing = (~window['boundary']).float() * window['valid']
                before = torch.cat((torch.ones_like(continuing[:1]), torch.cumprod(continuing, 0)[:-1]))
                weights = (before * window['valid']).flatten()
                targets = targets.flatten(); count = weights.sum().clamp_min(1)
            if not (weights > 0).any(): continue
            opt = self.critic_opts[k]
            for _ in range(cfg['critic_epochs']):
                value = policy.value(ci)
                loss = (F.smooth_l1_loss(value, targets, reduction='none') * weights).sum() / count
                finite('native critic loss', loss)
                opt.zero_grad(set_to_none=True); loss.backward()
                grad = nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.)
                finite('native critic gradient', grad); opt.step(); self.critic_updates[k] += 1
            policy.update_target(cfg['critic_target_tau'])
            with torch.no_grad():
                value = policy.value(ci)
                mse = ((value - targets).square() * weights).sum() / count
            result[k] = dict(critic_loss=float(mse), critic_optimization_loss=float(loss.detach()),
                            critic_value_mean=float((value * weights).sum() / count),
                            critic_value_max=float(value[weights > 0].max()),
                            critic_target_mean=float((targets * weights).sum() / count),
                            critic_target_max=float(targets[weights > 0].max()),
                            critic_native_rows=int(count), critic_updates=self.critic_updates[k],
                            critic_native_terminals=int((before * window['valid'] * window['boundary']).sum()),
                            critic_native_successes=int((before * window['valid'] * window['success']).sum()))
        return result

    def improve(self, replay, ready=None):
        cfg, mdp = self.cfg, self.adapter
        stats = {}
        for k, policy in enumerate(self.bundle.policies):
            if ready is not None and not ready[k]: continue
            model = self.model.for_stage(k) if hasattr(self.model, 'for_stage') else self.model
            initial = replay.starts(k, cfg['imagination_batch_size'],
                                    deterministic_only=not cfg.get('actor_starts_include_exploration', False))
            horizon = self.horizons[k]
            if initial is None: continue
            frame = initial
            anchor_obs = mdp.observation(initial, k)
            with torch.no_grad(): anchor_action = mdp.policy_action(initial, policy(anchor_obs)).clone()
            rewards = []
            survival = frame['s'].new_ones(len(frame['s']))
            objective = frame['s'].new_zeros(len(frame['s']))
            discount = 1.
            actor_opt = self.actor_opts[k]
            saved_actor = copy.deepcopy(policy.actor.state_dict())
            saved_adam = copy.deepcopy(actor_opt.state_dict())
            actor_opt.zero_grad(set_to_none=True)
            self.critic_opts[k].zero_grad(set_to_none=True)
            with fixed_parameters(model, policy.target_critic):
                for _ in range(horizon):
                    action = mdp.policy_action(frame, policy(mdp.observation(frame, k)))
                    if self.physical_rewards is not None and k in (0, 1):
                        frame, reward, done, _ = model(frame, action, self.physical_rewards, k)
                    else:
                        frame, reward, done, _ = model(frame, action)
                    finite('imagined state', frame['s'])
                    objective = objective + discount * survival * reward
                    survival = survival * (1 - done)
                    discount *= cfg['gamma']
                    rewards.append(reward.detach())
                # Freeze critic weights, preserving its derivative to the final state.
                bootstrap = policy.value(mdp.critic_input(frame, k), target=True)
                terminal_value = discount * survival * bootstrap
                total_objective = objective + terminal_value
                if total_objective.detach().max() > 40.201:
                    raise FloatingPointError('Imagined skill return exceeded its native upper bound')
                reward_loss = -objective.mean() / horizon
                value_loss = -terminal_value.mean() / horizon
                loss = reward_loss + value_loss
                finite('analytic policy loss', loss)
                params = list(policy.actor.parameters())
                reward_grads = torch.autograd.grad(reward_loss, params, retain_graph=True, allow_unused=True)
                value_grads = torch.autograd.grad(value_loss, params, allow_unused=True)
                def norm(grads):
                    return torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt()
                reward_norm, value_norm = norm(reward_grads), norm(value_grads)
                budget = cfg['max_bootstrap_grad_ratio'] * reward_norm.clamp_min(cfg['bootstrap_grad_floor'])
                value_scale = (budget / value_norm.clamp_min(1e-12)).clamp_max(1.)
                value_scale = value_scale * cfg.get('bootstrap_gradient_weight_by_stage', [1.] * 4)[k]
                for param, gr, gv in zip(params, reward_grads, value_grads):
                    param.grad = ((torch.zeros_like(param) if gr is None else gr) +
                                  value_scale * (torch.zeros_like(param) if gv is None else gv)).detach()
                grad = nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.)
                finite('analytic policy gradient', grad); actor_opt.step()
            with torch.no_grad():
                after = mdp.policy_action(initial, policy(anchor_obs))
                drift = ((after - anchor_action) / policy.std.clamp_min(.001)).square().mean().sqrt()
            accepted = bool(torch.isfinite(drift) and drift <= cfg['max_action_drift_std'])
            if not accepted:
                policy.actor.load_state_dict(saved_actor); actor_opt.load_state_dict(saved_adam)
                for group in actor_opt.param_groups: group['lr'] = max(3e-7, group['lr'] * .5)
            else: self.policy_updates[k] += 1
            rewards = torch.stack(rewards)
            stats[k] = dict(policy_loss=float(loss.detach()), actor_gradient_norm=float(grad),
                            accepted=accepted, action_drift_std=float(drift),
                            actor_lr=actor_opt.param_groups[0]['lr'], policy_updates=self.policy_updates[k],
                            reward_gradient_norm=float(reward_norm), bootstrap_gradient_norm=float(value_norm),
                            bootstrap_gradient_scale=float(value_scale),
                            imagined_reward_return=float(objective.detach().mean()),
                            imagined_bootstrap_return=float(terminal_value.detach().mean()),
                            imagined_objective_max=float(total_objective.detach().max()),
                            imagined_terminal_value_mean=float(bootstrap.detach().mean()),
                            imagined_terminal_value_max=float(bootstrap.detach().max()),
                            imagined_reward=float(rewards.mean()),
                            imagined_survival=float(survival.detach().mean()))
        return stats

    def native_guard(self, report):
        """Restore a private learner after a material native-evaluation regression."""
        if report.get('object_write_attempts', 0) or report.get('training_state_restore_max_error', 0) > 5e-5:
            raise ValueError('Native evaluation failed its physical-state audit')
        decisions = []
        for k, policy in enumerate(self.bundle.policies):
            row = report['stages'].get(k, report['stages'].get(str(k)))
            rate = row['successes'] / row['candidates']; previous = self.guard_best[k]
            rollback = (previous is not None and previous['rate'] >= self.cfg['guard_min_success'] and
                        rate < previous['rate'] - self.cfg['guard_max_drop'])
            if rollback:
                current_lrs = [group['lr'] for group in self.actor_opts[k].param_groups]
                policy.load_state_dict(previous['policy'])
                self.actor_opts[k].load_state_dict(copy.deepcopy(previous['actor_opt']))
                self.critic_opts[k].load_state_dict(copy.deepcopy(previous['critic_opt']))
                for group, lr in zip(self.actor_opts[k].param_groups, current_lrs):
                    group['lr'] = max(3e-7, min(lr, group['lr']) * .5)
                self.guard_rollbacks[k] += 1
            elif previous is None or rate > previous['rate']:
                self.guard_best[k] = dict(rate=rate, policy=copy.deepcopy(policy.state_dict()),
                    actor_opt=copy.deepcopy(self.actor_opts[k].state_dict()),
                    critic_opt=copy.deepcopy(self.critic_opts[k].state_dict()))
            decisions.append(dict(stage=k, success_rate=rate, best_rate=self.guard_best[k]['rate'],
                                  rollback=rollback, rollbacks=self.guard_rollbacks[k]))
        return decisions

    def state_dict(self):
        return dict(model=self.model.state_dict(), bundle=self.bundle.state_dict(),
                    model_opts=[o.state_dict() for o in self.model_opts], actor_opts=[o.state_dict() for o in self.actor_opts],
                    critic_opts=[o.state_dict() for o in self.critic_opts], model_updates=self.model_updates,
                    policy_updates=self.policy_updates, fit_batches=self.fit_batches,
                    model_updates_by_stage=self.model_updates_by_stage,
                    critic_updates=self.critic_updates, guard_best=self.guard_best, guard_rollbacks=self.guard_rollbacks)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model']); self.bundle.load_state_dict(state['bundle'])
        if len(state['model_opts']) != len(self.model_opts): raise ValueError('World-model ownership differs')
        for opt, saved in zip(self.model_opts, state['model_opts']): opt.load_state_dict(saved)
        self.model_updates_by_stage = list(state['model_updates_by_stage'])
        for opt, saved in zip(self.actor_opts, state['actor_opts']): opt.load_state_dict(saved)
        for opt, saved in zip(self.critic_opts, state['critic_opts']): opt.load_state_dict(saved)
        self.model_updates, self.policy_updates = state['model_updates'], list(state['policy_updates'])
        self.fit_batches = state.get('fit_batches', self.cfg['wm_batches'])
        self.critic_updates = list(state['critic_updates'])
        self.guard_best, self.guard_rollbacks = state['guard_best'], list(state['guard_rollbacks'])
