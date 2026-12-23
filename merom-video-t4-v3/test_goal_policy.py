"""Offline decision and measurement regressions for the Merom apple goal."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE),str(REPO/'OmniGibson/Benchmark')]
import container_place
import validate
from policy import assess_goal, outcome_verified, SUPPORT_ROOTS


def recorded_result():
    return dict(within_budget=True, released=True, carry_joint_present=False, stable=True, inside=False, on_top=False,
                basket_probe=dict(xy_error_m=.012630296089960951, gap_m=0., floor_enclosed=True,
                   floor_source='/World/breakfast_table_skczfi_0/base_link/collisions/breakfast_table_skczfi_base_link_0'))


class GoalTests(unittest.TestCase):
    def test_recorded_v19_result_keeps_native_disagreement(self):
        raw = recorded_result()
        decision = assess_goal(raw)
        self.assertEqual(raw,recorded_result())
        self.assertFalse(decision['native_relation_verified'])
        self.assertTrue(decision['physical_containment_verified'])
        self.assertEqual(decision['verification_basis'],'physical_containment')
        self.assertEqual(decision['goal_blockers'],[])
        self.assertTrue(outcome_verified(raw))

    def test_native_alone_cannot_override_missing_probe(self):
        for predicate in ('inside','on_top'):
            raw = recorded_result()
            raw[predicate] = True
            self.assertEqual(assess_goal(raw)['verification_basis'],'both')
            del raw['basket_probe']
            self.assertEqual(assess_goal(raw)['verification_basis'],'none')
            self.assertFalse(outcome_verified(raw))

    def test_neither_route_bypasses_release_or_stability(self):
        for native in (True,False):
            for override in (dict(released=False),dict(stable=False),dict(stable=None),
                             dict(carry_joint_present=True),dict(released=None)):
                raw=dict(recorded_result(),inside=native,**override)
                self.assertFalse(outcome_verified(raw))
                self.assertEqual(assess_goal(raw)['verification_basis'],'none')

    def test_missing_budget_or_joint_evidence_is_not_success(self):
        for field in ('within_budget','carry_joint_present'):
            raw = recorded_result()
            del raw[field]
            self.assertFalse(outcome_verified(raw))

    def test_exact_geometric_boundaries(self):
        for root in SUPPORT_ROOTS:
            for gap in (-.001,0.,.001):
                raw=recorded_result()
                raw['basket_probe'].update(gap_m=gap,xy_error_m=.04,floor_source=root+'/base_link/mesh')
                self.assertTrue(outcome_verified(raw))

    def test_impostor_paths_unknown_measurements_and_bad_geometry(self):
        for key,values in [
                ('floor_source',[None,'','/World/other_table/mesh',SUPPORT_ROOTS[1]+'1/base_link',
                                 SUPPORT_ROOTS[0]+'_other/mesh']),
                ('floor_enclosed',[None,False,1,'true']),
                ('xy_error_m',[None,-.01,.040001,float('nan'),float('inf'),True,'0']),
                ('gap_m',[None,-.001001,.001001,.005,float('nan'),float('inf'),False,'0'])]:
            for value in values:
                with self.subTest(key=key,value=value):
                    raw=recorded_result()
                    raw['basket_probe'][key]=value
                    self.assertFalse(outcome_verified(raw))
                    self.assertIn('basket_relation_unconfirmed',assess_goal(raw)['goal_blockers'])
                    self.assertTrue(assess_goal(raw)['physical_issues'])

    def test_missing_probe_or_error_cannot_reuse_a_previous_verdict(self):
        for update in (dict(basket_probe=None),dict(basket_probe_error='no rays'),dict(basket_probe={})):
            raw=recorded_result()
            raw.update(assess_goal(raw))
            raw.update(update)
            self.assertFalse(outcome_verified(raw))

    def test_wall_evidence_is_specific_to_the_requested_basket(self):
        basket,table=SUPPORT_ROOTS
        fruit='/World/'+validate.APPLE
        center=np.array([-.55283958,7.781851])
        p=np.array([-.56540763,7.78059864,.838853])
        bounds=(np.r_[center-.08,.809],np.r_[center+.08,.837824])
        for missing in [None,(0,-1),(0,1),(1,-1),(1,1)]:
            def ray(a,b,only_closest):
                direction=(b-a)/np.linalg.norm(b-a)
                if direction[2]:
                    root=fruit if direction[2]>0 else table
                    pt=np.r_[a[:2],.8094195127]
                else:
                    axis=int(np.argmax(abs(direction)))
                    sign=direction[axis]
                    root=basket if (axis,sign)!=missing else basket+'_other'
                    pt=a.copy()
                    pt[axis]=center[axis]+sign*.08
                return [dict(rigidBody=root+'/base_link',collision=root+'/mesh',
                             position=pt,normal=-direction,distance=np.linalg.norm(pt-a))]
            obs=container_place.measure(ray,fruit,basket,p,bounds)
            raw=recorded_result()
            raw['basket_probe'].update(floor_enclosed=obs['enclosed'],floor_source=obs['source'],
                                       gap_m=obs['gap'],xy_error_m=float(np.linalg.norm(p[:2]-obs['center_xy'])))
            self.assertEqual(outcome_verified(raw),missing is None)

    def test_live_goal_evidence_uses_final_read_and_real_stability_window(self):
        basket=NS(name=validate.BASKET)
        apple=NS(name=validate.APPLE,states={k:NS(get_value=lambda obj:False) for k in ('in','on')})
        agent=NS(name='franka_0',attached_prim_list=[])
        env=NS(agents=[agent],scene=NS(objects=[apple,basket]))
        modules={'omnigibson':NS(sim=NS(stage=NS(GetPrimAtPath=lambda path:NS(IsValid=lambda:False)))),
                 'omnigibson.object_states':NS(Inside='in',OnTop='on')}
        p=np.array([-.56540763,7.78059864,.838853])
        obs=dict(center_xy=np.array([-.55283958,7.781851]),gap=0.,enclosed=True,
                 source=SUPPORT_ROOTS[1]+'/base_link/mesh')
        samples=[dict(valid=True,position_m=p.tolist(),linear_velocity_m_s=[0.,0.,0.],
                      angular_velocity_rad_s=[0.,0.,0.]) for _ in range(20)]
        with patch.dict(sys.modules,modules), patch.object(container_place,'observe',return_value=(p,obs)) as read:
            def observed(window):
                return dict(validate.goal_evidence(env,window),within_budget=True)
            evidence=observed(samples)
            read.assert_called_once_with('/World/'+validate.APPLE,SUPPORT_ROOTS[0])
            self.assertTrue(outcome_verified(evidence))
            self.assertFalse(outcome_verified(observed(samples[:-1])))
            for field,value in [('linear_velocity_m_s',.05),('angular_velocity_rad_s',.5),('position_m',.031)]:
                altered=[dict(s) for s in samples]
                altered[-1][field]=(np.asarray(altered[-1][field])+[value,0.,0.]).tolist()
                self.assertFalse(outcome_verified(observed(altered)))
            agent.attached_prim_list=['/World/'+validate.APPLE]
            self.assertFalse(outcome_verified(observed(samples)))
            agent.attached_prim_list=[]
            read.side_effect=RuntimeError('probe unavailable')
            self.assertFalse(outcome_verified(observed(samples)))
