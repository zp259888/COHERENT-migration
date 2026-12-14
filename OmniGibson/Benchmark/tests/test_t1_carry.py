"""Exercise the real three agents' apple ownership methods without loading Isaac."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apple_constraint import APPLE, basket_contacts


def carrier(kind):
    file = ROOT/'agents'/(kind+'_agent.py')
    tree = ast.parse(file.read_text(encoding='utf8'))
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef)
               and any(isinstance(m, ast.FunctionDef) and m.name=='attach' for m in c.body))
    cls.bases = []
    cls.body = [m for m in cls.body if isinstance(m, ast.FunctionDef)
                and m.name in ('attach','detach','set_attach_prim')]
    tree.body = [cls]
    ns = {}
    exec(compile(tree, str(file), 'exec'), ns)
    obj = ns[cls.name]()
    obj.prim_path = '/World/'+kind+'_0'
    obj.attached_prim_list = []
    return obj


class CarryTests(unittest.TestCase):
    def test_place_releases_only_after_measured_open(self):
        from test_t1_execution import Harness
        for robot, arm in [('franka', 'franka'), ('aliengo', 'aliengo_arm')]:
            with self.subTest(robot=robot):
                name = robot+'_0'
                h = Harness(name=name)
                h.agent.set_attach_prim(APPLE)
                h.aliengo_dog_stand_still = lambda name: None
                setattr(h, arm+'_move_with_waypoints', lambda *args: (True, True, {}))
                place = getattr(h, arm+'_place')
                import numpy as np
                target = '/World/receiver'
                contacts = []
                h._placement_observation = lambda *args: (np.zeros(3), contacts, dict(geometry_supported=False))
                setattr(h, '_'+arm+'_move_to_pose', lambda *args, **kwargs: (True, True, {}))
                tick = lambda: place(name, [[0,0,0]], [[0,0,0,1]], 0, target)
                h.agent.gripper.target = 0
                for _ in range(6):
                    self.assertFalse(tick()[0])
                    self.assertEqual(h.agent.gripper.target, 0)
                    self.assertIn(APPLE, h.agent.attached_prim_list)
                contacts.append(target+'/base_link')
                for _ in range(3):
                    self.assertFalse(tick()[0])
                    self.assertEqual(h.agent.gripper.target, 0)
                h.agent.is_gripper_fully_opened = lambda: False
                self.assertFalse(tick()[0])
                self.assertIn(APPLE, h.agent.attached_prim_list)
                h.agent.is_gripper_fully_opened = lambda: True
                self.assertFalse(tick()[0])
                self.assertEqual(h.agent.attached_prim_list, [])
                for _ in range(4):
                    self.assertFalse(tick()[0])
                self.assertTrue(tick()[1])

    def test_support_lost_while_opening_prevents_detach(self):
        import numpy as np
        from test_t1_execution import Harness
        h = Harness()
        h.agent.set_attach_prim(APPLE)
        target = '/World/wicker_basket_dgkhyn_0'
        contacts = [target+'/base_link']
        h._placement_observation = lambda *args: (np.zeros(3), contacts, dict(geometry_supported=False))
        h.franka_move_with_waypoints = lambda *args: (True, True, {})
        tick = lambda: h._supported_place('franka_0', [[0,0,0]], [[1,0,0,0]], 0,'franka',target)
        for _ in range(4):
            self.assertFalse(tick()[0])
        contacts.clear()
        done, ok, info = tick()
        self.assertTrue(done)
        self.assertFalse(ok)
        self.assertEqual(info['reason'], 'placement_support_lost')
        self.assertIn(APPLE, h.agent.attached_prim_list)

    def test_v10_pose_needs_matching_surfaces_before_opening(self):
        import numpy as np
        from t1_skills import _basket_clearance
        from test_t1_execution import Harness
        p = np.array([-.549034, 7.782291, .839353])
        target = '/World/wicker_basket_dgkhyn_0'
        def hit(body, z, normal):
            return dict(rigidBody=body+'/base_link', collision=body+'/base_link/mesh',
                        position=[p[0],p[1],z], normal=[0,0,normal], distance=abs(z-p[2]))
        underside = hit(APPLE, .817, -1)
        receiver = hit(target, .816, 1)
        def rays(a,b,only_closest):
            return [underside] if b[2]>a[2] else [receiver]
        h = Harness()
        h.agent.set_attach_prim(APPLE)
        h.franka_move_with_waypoints = lambda *args: (True, True, {})
        h._placement_observation = lambda *args: (p, [], _basket_clearance(rays,p,APPLE,target))
        h.agent.is_gripper_fully_opened = lambda: True
        tick = lambda: h._supported_place('franka_0',[p.tolist()],[[1,0,0,0]],0,'franka',target)
        for _ in range(4):
            self.assertFalse(tick()[0])
        self.assertIn(APPLE,h.agent.attached_prim_list)
        self.assertFalse(tick()[0])
        self.assertFalse(h.agent.attached_prim_list)
        for _ in range(4): self.assertFalse(tick()[0])
        self.assertTrue(tick()[1])
        for receiver in [hit('/World/table',.816,1),hit(target,.804,1),hit(target,.816,.2)]:
            self.assertFalse(_basket_clearance(rays,p,APPLE,target)['geometry_supported'])

    def test_v11_logged_table_gap_requires_inside_and_multiple_surfaces(self):
        import numpy as np
        from t1_skills import _basket_footprint
        from test_t1_execution import Harness
        p = np.array([-.551194787, 7.78770542, .84067273])
        basket = '/World/wicker_basket_dgkhyn_0'
        table = '/World/breakfast_table_skczfi_0'
        def assess(inside, points, body=table, gap=.0013697):
            def rays(a,b,only_closest):
                up = b[2] > a[2]
                if not up and not points(a-p): return []
                height = .810789-gap*(not up)
                path = APPLE if up else body
                return [dict(position=[a[0],a[1],height],normal=[0,0,-1 if up else 1],
                             distance=abs(a[2]-height),rigidBody=path+'/base_link',collision=path+'/mesh')]
            return _basket_footprint(rays,p,APPLE,basket,inside)
        all_points = lambda offset: True
        accepted = assess(True, all_points)
        self.assertTrue(accepted['geometry_supported'])
        self.assertFalse(assess(False, all_points)['geometry_supported'])
        self.assertFalse(assess(True, lambda d: abs(d[1]) < .001)['geometry_supported'])
        self.assertFalse(assess(True, all_points, gap=.014)['geometry_supported'])
        self.assertFalse(assess(True, all_points, body='/World/other_table')['geometry_supported'])
        h=Harness()
        h.agent.set_attach_prim(APPLE)
        h.agent.is_gripper_fully_opened=lambda: True
        h.franka_move_with_waypoints=lambda *args:(True,True,{})
        h._placement_observation=lambda *args:(p,[],accepted)
        tick=lambda:h._supported_place('franka_0',[p.tolist()],[[1,0,0,0]],0,'franka',basket)
        for _ in range(4): self.assertFalse(tick()[0])
        self.assertIn(APPLE,h.agent.attached_prim_list)
        self.assertFalse(tick()[0])
        self.assertFalse(h.agent.attached_prim_list)
        for _ in range(4): self.assertFalse(tick()[0])
        self.assertTrue(tick()[1])

    def test_outside_contact_cannot_bypass_realignment(self):
        import numpy as np
        from test_t1_execution import Harness
        h=Harness()
        h.agent.set_attach_prim(APPLE)
        h.franka_move_with_waypoints=lambda *args:(True,True,{})
        h._franka_move_to_pose=lambda *args,**kwargs:(False,False,{})
        site=np.array([0.,0.,.84])
        target='/World/wicker_basket_dgkhyn_0'
        evidence=dict(inside_basket=False,geometry_supported=False,supported_points=5,
                      center_xy_m=[0.,0.],rim_z_m=.9)
        h._placement_observation=lambda *args:(site,[target+'/rim'],evidence)
        tick=lambda:h._supported_place('franka_0',[[0,0,.95]],[[1,0,0,0]],0,'franka',target)
        tick()
        self.assertEqual(tick()[2]['placement_action'],'raise_above_rim')
        site[:] = [.02,0.,.975]
        self.assertEqual(tick()[2]['placement_action'],'realign_above_center')
        site[0]=0.
        evidence['supported_points']=0
        self.assertEqual(tick()[2]['placement_action'],'lower_over_center')
        evidence['supported_points']=5
        site[2]=.84
        self.assertEqual(tick()[2]['reason'],'outside_receiver_after_realignment')
        self.assertIn(APPLE,h.agent.attached_prim_list)

    def test_wall_probe_requires_four_inner_faces(self):
        import numpy as np
        from t1_skills import _basket_wall_center
        p = np.array([-.55,7.78,.84])
        bounds=(p-.1,p+.1)
        target='/World/wicker_basket_dgkhyn_0'
        missing=[]
        def rays(a,b,only_closest):
            direction=(b-a)/np.linalg.norm(b-a)
            if tuple(direction) in missing: return []
            return [dict(rigidBody=target+'/base_link',position=a+direction*.08,
                         normal=-direction,distance=.08)]
        np.testing.assert_allclose(_basket_wall_center(rays,p,target,bounds),p[:2])
        missing.append((0.,1.,0.))
        self.assertIsNone(_basket_wall_center(rays,p,target,bounds))
        self.assertIsNone(_basket_wall_center(rays,p+1,target,bounds))

    def test_v12_displaced_apple_has_fixed_absolute_return_target(self):
        import numpy as np
        from t1_skills import _basket_reference
        site = np.array([-.935762,7.813969,.900351])
        ee = np.array([-.935691,7.818254,.901877])
        center = [-.55284,7.781851]
        evidence = dict(center_xy_m=center, rim_z_m=.837824, inside_basket=False, supported_points=0)
        state = dict(basket_mode='align', safe_z=.912824, retried=True)
        goal, info = _basket_reference(state,site,ee,evidence)
        np.testing.assert_allclose(goal[:2],center+(ee-site)[:2])
        shifted, _ = _basket_reference(state,site-[.03,0,0],ee-[.03,0,0],evidence)
        np.testing.assert_allclose(shifted,goal)
        for _ in range(50):
            _, info = _basket_reference(state,site,ee,evidence)
        self.assertEqual(info['reason'],'basket_trajectory_not_tracking')

    def test_shallow_basket_only_accepts_supported_fruit_with_wall_overlap(self):
        import numpy as np
        from t1_skills import _shallow_basket_probe
        site = np.array([-.55,7.78,.84067])
        target = '/World/wicker_basket_dgkhyn_0'
        bounds = [np.array([-.65,7.68,.809]),np.array([-.45,7.88,.837824])]
        table = '/World/breakfast_table_skczfi_0'
        def rays(a,b,only_closest):
            direction = (b-a)/np.linalg.norm(b-a)
            if direction[2]:
                up = direction[2]>0
                z = site[2]-.02988 if up else .80942
                body = APPLE if up else table
                pos = [a[0],a[1],z]
                normal = [0,0,-1 if up else 1]
                distance = abs(a[2]-z)
            else:
                if not bounds[0][2] < a[2] < bounds[1][2]: return []
                body=target
                pos=a+direction*.08
                normal=-direction
                distance=.08
            return [dict(position=pos,normal=normal,distance=distance,collision=body+'/mesh',rigidBody=body+'/base_link')]
        def observe():
            return _shallow_basket_probe(rays,site,APPLE,target,bounds,False)
        self.assertTrue(observe()['geometry_supported'])
        self.assertLess(observe()['wall_probe_z_m'], bounds[1][2])
        site[2]+=.06
        self.assertFalse(observe()['geometry_supported'])
        site[2]-=.06
        site[0]-=.38
        self.assertFalse(observe()['geometry_supported'])

    def test_placement_ik_preserves_joint_selection_and_limits_jump(self):
        import numpy as np
        from t1_skills import _limit_placement_joint_step
        q=np.array([.1,.2,.3,.4])
        agent=SimpleNamespace(get_joint_positions=lambda joint_indices:q[joint_indices])
        cmd=SimpleNamespace(joint_indices=[2,0],joint_positions=np.array([1.1,-.3]))
        self.assertAlmostEqual(_limit_placement_joint_step(agent,cmd),.1)
        np.testing.assert_allclose(cmd.joint_positions,[.38,.06])

    def test_three_holders_bind_once_and_release_once(self):
        with patch('apple_constraint.bind') as bind, patch('apple_constraint.unbind') as unbind:
            for name, link in [('aliengo','gripperStator'),('quadrotor','basket'),('franka','panda_hand')]:
                obj = carrier(name)
                obj.set_attach_prim(APPLE)
                obj.attach()
                obj.set_attach_prim(APPLE)
                bind.assert_called_with(obj.prim_path+'/'+link)
                obj.detach()
                obj.detach()
                self.assertEqual(obj.attached_prim_list, [])
            self.assertEqual(bind.call_count, 3)
            self.assertEqual(unbind.call_count, 3)

    def test_failed_binding_never_sets_owner(self):
        obj = carrier('aliengo')
        with patch('apple_constraint.bind', side_effect=ValueError('missing rigid body')):
            with self.assertRaises(ValueError):
                obj.set_attach_prim(APPLE)
        self.assertFalse(obj.attached_prim_list)

    def test_only_own_basket_contact_qualifies(self):
        agent = carrier('quadrotor')
        for target, ok in [(agent.prim_path+'/basket',True),('/World/quadrotor_1/basket',False),
                           (agent.prim_path+'/body',False)]:
            hit = SimpleNamespace(body0=APPLE+'/base_link',body1=target)
            obj = SimpleNamespace(links={'apple':SimpleNamespace(contact_list=lambda:[hit])})
            self.assertEqual(bool(basket_contacts(agent,obj)),ok)

    def test_receiver_takes_ownership_only_at_verified_contact(self):
        from test_t1_execution import Harness, pick, ExecutionRunner
        h = Harness(name='franka_0')
        drone = carrier('quadrotor')
        h.agents_dict['quadrotor_0'] = drone
        # In the real batch the drone is idle while the Franka closes.
        h.attach = lambda: None
        with patch('apple_constraint.bind'), patch('apple_constraint.unbind'):
            drone.set_attach_prim(APPLE)
            assign = h.agent.set_attach_prim
            def acquire(path):
                self.assertFalse(drone.attached_prim_list)
                assign(path)
            h.agent.set_attach_prim = acquire
            result = ExecutionRunner(h, h.agent.step).run(pick(path=APPLE))
            self.assertTrue(result['franka_0']['success'], result)
            drone.detach()
            self.assertIn(APPLE, h.agent.attached_prim_list)
