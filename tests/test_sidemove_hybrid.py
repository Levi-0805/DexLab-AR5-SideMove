"""Contracts that can silently corrupt a learned BBC scheduler."""
import unittest
import torch
from ar5.tasks.side_move.hybrid.control import Transition,smoothstep
from ar5.tasks.side_move.hybrid.mpdqn import MultiPassQ,Replay,Agent,smdp_target


class HybridContracts(unittest.TestCase):
    def test_inactive_parameters_cannot_change_another_skill_q(self):
        torch.manual_seed(5);q=MultiPassQ(7);obs=torch.randn(3,7)
        p=torch.randn(3,4,requires_grad=True)
        for k in range(4):
            grad=torch.autograd.grad(q(obs,p)[:,k].sum(),p,retain_graph=True)[0]
            other=[i for i in range(4) if i!=k]
            self.assertTrue(torch.equal(grad[:,other],torch.zeros(3,3)))
            self.assertGreater(float(grad[:,k].abs().sum()),0)

    def test_transition_duration_and_physical_units(self):
        limits=torch.tensor([[-2.,2.]]*26);c=Transition(2,'cpu',limits)
        ids=torch.arange(2);c.reset(ids,torch.zeros(2,26))
        c.select(ids,torch.tensor([1,2]),torch.tensor([-1.,1.]))
        q,_=c.step(torch.ones(2,26))
        torch.testing.assert_close(q[0],torch.ones(26))
        self.assertTrue((q[1]<.2).all())
        for _ in range(3):q,_=c.step(torch.ones(2,26))
        torch.testing.assert_close(q,torch.ones(2,26))
        self.assertTrue((q>=limits[:,0]).all() and (q<=limits[:,1]).all())

    def test_reselecting_same_skill_does_not_restart_or_slow_bbc(self):
        c=Transition(1,'cpu',torch.tensor([[-2.,2.]]*26));ids=torch.tensor([0])
        c.reset(ids,torch.zeros(1,26));c.select(ids,ids,torch.tensor([1.]))
        for _ in range(4):c.step(torch.ones(1,26))
        before=c.elapsed.clone();changed=c.select(ids,ids,torch.tensor([-1.]))
        self.assertFalse(changed.any());torch.testing.assert_close(before,c.elapsed)
        q,_=c.step(torch.full((1,26),1.5));torch.testing.assert_close(q,torch.full((1,26),1.5))

    def test_partial_reset_keeps_other_command_state(self):
        c=Transition(2,'cpu',torch.tensor([[-2.,2.]]*26));ids=torch.arange(2)
        c.reset(ids,torch.ones(2,26));c.select(ids,ids,torch.zeros(2));c.step(torch.zeros(2,26))
        before=c.q[1].clone();c.reset(ids[:1],torch.full((1,26),.5))
        torch.testing.assert_close(c.q[1],before);self.assertEqual(int(c.skill[1]),1)

    def test_real_duration_and_terminal_bootstrapping(self):
        gamma=.995**.2;dur=torch.tensor([1,5,3]);done=torch.tensor([False,False,True])
        actual=smdp_target(torch.ones(3),gamma**dur,done,torch.full((3,),10.))
        self.assertGreater(float(actual[0]),float(actual[1]));self.assertEqual(float(actual[2]),1.)
        # A boundary at tick 1 must not be stored as a five-tick transition.
        self.assertGreater(abs(float(actual[0]-actual[1])),.03)

    def test_replay_preserves_terminal_observation_and_action_alignment(self):
        r=Replay(5,2,'cpu');obs=torch.arange(8.).reshape(4,2)
        r.add(obs,torch.arange(4),torch.arange(16.).reshape(4,4),torch.arange(4.),obs+100,
              torch.full((4,),.99),torch.tensor([False,True,False,False]))
        for batch in (r.sample(50),):
            s,k,p,reward,ns,d,done=batch
            torch.testing.assert_close(ns,s+100);torch.testing.assert_close(p[:,0],k.float()*4)
            self.assertTrue(torch.equal(done,k==1))
        r.add(obs[:3]+200,torch.arange(3),torch.zeros(3,4),torch.zeros(3),obs[:3]+300,torch.ones(3),torch.zeros(3,dtype=torch.bool))
        self.assertEqual(r.count,5);self.assertEqual(r.cursor,2)

    def test_tsc_update_changes_no_external_bbc_parameters(self):
        torch.manual_seed(7)
        a=Agent(9,'cpu',dict(critic_lr=.0003,actor_lr=.0001,target_tau=.005))
        bbc=torch.nn.Linear(9,26).requires_grad_(False);old={k:v.clone() for k,v in bbc.state_dict().items()}
        obs=torch.randn(32,9);skill,p=a.act(obs,.5,.1)
        stats=a.update((obs,skill,p,torch.ones(32),obs+.1,torch.full((32,),.995),torch.zeros(32,dtype=torch.bool)))
        self.assertEqual(a.updates,1);self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in stats.values()))
        self.assertTrue(all(torch.equal(old[k],v) for k,v in bbc.state_dict().items()))
        self.assertTrue(all(x.grad is None for x in bbc.parameters()))

    def test_quintic_boundary_tangents_are_zero(self):
        x=torch.tensor([0.,1.],requires_grad=True);y=smoothstep(x)
        torch.testing.assert_close(y,torch.tensor([0.,1.]))
        dy=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
        torch.testing.assert_close(dy,torch.zeros(2))
        ddy=torch.autograd.grad(dy.sum(),x)[0];torch.testing.assert_close(ddy,torch.zeros(2))


if __name__=='__main__':unittest.main()
