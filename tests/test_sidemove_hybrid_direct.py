"""Direct BBC execution, discrete learning and duration-correct replay contracts."""
from types import SimpleNamespace
import unittest
import torch
from ar5.tasks.side_move.hybrid.dqn import Agent,Replay,smdp_target
from ar5.tasks.side_move.hybrid.env import HybridEnv


class FakeJoint:
    """Small physics-call spy: the real PhysX path is checked separately."""
    def __init__(self):
        self.num_envs=4;self.device='cpu';self.stage=torch.arange(4)
        self.base=SimpleNamespace(targets=torch.zeros(4,26))
        self.scale=torch.tensor([.5,1.,2.,3.])[:,None].repeat(1,26)
        self.opened=torch.zeros(4,dtype=torch.bool)
        self.hold_window=SimpleNamespace(history=torch.zeros(4,150,dtype=torch.bool),cursor=0,
            count=torch.zeros(4,dtype=torch.long),gap=torch.zeros(4,dtype=torch.long),elapsed=torch.zeros(4,dtype=torch.long))
        self.pos=torch.zeros(4,3)

    def state(self):
        return dict(pos=self.pos,weight=torch.ones(4),stage1_start_y=torch.zeros(4),stage1_span=torch.ones(4),
            bottom_load=torch.full((4,2),.2),left_gap=torch.zeros(4),clearance=torch.zeros(4),platform_load=torch.ones(4))

    def observation(self,state=None):return torch.zeros(4,165)

    def advance(self,action):
        self.base.targets=action*self.scale[self.stage]
        z=torch.zeros(4,dtype=torch.bool)
        return torch.zeros(4),z,z,z,dict(state=self.state(),gate=z)


class FakeBBC:
    def __init__(self):self.command=torch.tensor([-.4,.6,-.2,.9])[:,None].repeat(1,26)
    def targets(self,env,skill):return self.command[skill].clone()


class HybridContracts(unittest.TestCase):
    def make_env(self):
        e=FakeJoint();bbc=FakeBBC()
        return HybridEnv(e,bbc),e,bbc

    def test_skill_switch_executes_new_bbc_immediately(self):
        h,e,bbc=self.make_env();ids=torch.arange(4);skills=torch.tensor([3,2,1,0])
        h.select(ids,skills);obs,_,_,info=h.tick()
        torch.testing.assert_close(e.base.targets,bbc.command[skills])
        self.assertEqual(obs.shape,(4,354));self.assertLess(float(info['direct_command_max_error'].max()),1e-6)
        skills=torch.tensor([0,1,2,3]);h.select(ids,skills);h.tick()
        torch.testing.assert_close(e.base.targets,bbc.command[skills])

    def test_selection_only_changes_skill_metadata(self):
        h,e,_=self.make_env();targets=e.base.targets.clone();phase=e.stage.clone();age=h.age.clone()
        h.select(torch.tensor([1,3]),torch.tensor([3,0]))
        torch.testing.assert_close(e.base.targets,targets);torch.testing.assert_close(e.stage,phase)
        torch.testing.assert_close(h.age,age)
        self.assertEqual(h.skill.tolist(),[-1,3,-1,0])

    def test_same_skill_does_not_restart_its_clock_or_filter_targets(self):
        h,e,bbc=self.make_env();ids=torch.arange(4);skills=ids.clone()
        h.select(ids,skills);h.tick();age=h.switch_age.clone()
        self.assertFalse(h.select(ids,skills).any());torch.testing.assert_close(h.switch_age,age)
        bbc.command+=.3;h.tick()
        torch.testing.assert_close(e.base.targets,bbc.command)

    def test_tick_requires_valid_skill_for_every_environment(self):
        h,_,_=self.make_env()
        with self.assertRaisesRegex(RuntimeError,'Select a BBC'):h.tick()

    def test_reversing_progress_does_not_pay_twice(self):
        h,e,_=self.make_env();e.stage.zero_();h.select(torch.arange(4),torch.zeros(4,dtype=torch.long))
        h.best[:,0]=.2;e.pos[:,1]=-.4
        _,_,_,first=h.tick();torch.testing.assert_close(first['terms']['progress'],torch.full((4,),.025))
        e.pos[:,1]=-.1;_,_,_,back=h.tick()
        e.pos[:,1]=-.4;_,_,_,again=h.tick()
        torch.testing.assert_close(back['terms']['progress'],torch.zeros(4))
        torch.testing.assert_close(again['terms']['progress'],torch.zeros(4))

    def test_real_duration_and_terminal_bootstrapping(self):
        gamma=.995**.1;duration=torch.tensor([1,10,3]);done=torch.tensor([False,False,True])
        actual=smdp_target(torch.ones(3),gamma**duration,done,torch.full((3,),10.))
        self.assertGreater(float(actual[0]),float(actual[1]));self.assertEqual(float(actual[2]),1.)
        self.assertGreater(abs(float(actual[0]-actual[1])),.04)

    def test_replay_preserves_terminal_state_and_selected_bbc(self):
        r=Replay(5,2,'cpu');obs=torch.arange(8.).reshape(4,2)
        r.add(obs,torch.arange(4),torch.arange(4.),obs+100,torch.full((4,),.99),torch.tensor([False,True,False,False]))
        s,k,reward,ns,discount,done=r.sample(50)
        torch.testing.assert_close(ns,s+100);torch.testing.assert_close(reward,k.float())
        self.assertTrue(torch.equal(done,k==1));self.assertEqual(s.shape[0],50)
        r.add(obs[:3]+200,torch.arange(3),torch.zeros(3),obs[:3]+300,torch.ones(3),torch.zeros(3,dtype=torch.bool))
        self.assertEqual(r.count,5);self.assertEqual(r.cursor,2)

    def test_four_discrete_q_outputs_and_one_fresh_optimizer(self):
        a=Agent(354,'cpu',dict(critic_lr=.0003,target_tau=.005))
        obs=torch.randn(512,354);skills=a.act(obs,epsilon=1.)
        self.assertEqual(a.q(obs).shape,(512,4));self.assertEqual(skills.shape,(512,))
        self.assertEqual(set(skills.tolist()),{0,1,2,3})
        self.assertEqual(set(a.state_dict()),{'q','q_target','qopt','updates'})
        self.assertFalse(a.qopt.state);self.assertTrue(all(not p.requires_grad for p in a.q_target.parameters()))

    def test_double_dqn_selects_online_and_values_target(self):
        a=Agent(9,'cpu',dict(critic_lr=.0003,target_tau=.005))
        with torch.no_grad():
            for net in (a.q,a.q_target):
                for p in net.parameters():p.zero_()
            a.q[-1].bias.copy_(torch.tensor([1.,3.,2.,0.]))
            a.q_target[-1].bias.copy_(torch.tensor([20.,4.,80.,40.]))
        obs=torch.zeros(8,9)
        stats=a.update((obs,torch.ones(8,dtype=torch.long),torch.zeros(8),obs,torch.full((8,),.5),torch.zeros(8,dtype=torch.bool)))
        self.assertEqual(stats['target'],2.)
        self.assertEqual(a.updates,1);self.assertTrue(a.qopt.state)
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in stats.values()))


if __name__=='__main__':unittest.main()
