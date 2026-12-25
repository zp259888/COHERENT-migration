import numpy as np
import os
import math
import argparse
from tkinter import _flatten
import omnigibson as og
from omnigibson.macros import gm

from omni.isaac.core.utils.prims import get_prim_at_path
from scipy.spatial.transform import Rotation as R
from omni.isaac.core.utils.rotations import euler_angles_to_quat
from omni.isaac.quadruped.utils.rot_utils import get_xyz_euler_from_quaternion, get_quaternion_from_euler

from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
from omni.isaac.core.utils.stage import get_current_stage



from haskillset import SkillSet, LogSet
from execution_runtime import ExecutionRunner, append_execution_event
import worldmodel
from constants import *
from tasks import TASKSET, TASK_OCCUPANCY_MAP_CONFIG
from agents import *
import time
from tqdm import tqdm
duration = 5
# Don't use GPU dynamics and use flatcache for performance boost
gm.USE_GPU_DYNAMICS = True
# gm.ENABLE_FLATCACHE = False
gm.ENABLE_HQ_RENDERING = True


from ros2_transport import SocketActionTransport


from multiprocessing import Process  
import omni
from omni.isaac.occupancy_map import _occupancy_map


# def get_occupancy_map(task_name):
#     physx = omni.physx.acquire_physx_interface()
#     stage_id = omni.usd.get_context().get_stage_id()

#     generator = _occupancy_map.Generator(physx, stage_id)
#     # 0.05m cell size, output buffer will have 4 for occupied cells, 5 for unoccupied, and 6 for cells that cannot be seen
#     # this assumes your usd stage units are in m, and not cm
#     generator.update_settings(1, 0, 255, 255)
#     print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
#     # Set location to map from and the min and max bounds to map to
#     if "Merom_1_int" in task_name:
#         generator.set_transform((0, 0, 0), (-2, -2, 1), (5, 9, 2))
#         '''
#             Top Left: (4.925000286102295, -1.975)		 Top Right: (-1.975, -1.975)
#             Bottom Left: (4.925000286102295, 8.924999809265136)		 Bottom Right: (-1.975, 8.924999809265136)
#             Coordinates of top left of image (pixel 0,0) as origin, + X down, + Y right:
#             (1.975, 4.925000286102295)
#             Image size in pixels: 139, 219
#         '''
#     generator.generate2d()
#     # Get locations of the occupied cells in the stage
#     points = generator.get_occupied_positions()
#     # Get dimensions for 2d buffer
#     dims = generator.get_dimensions()
#     print(dims)
#     # Get computed 2d occupancy buffer
#     buffer = generator.get_buffer()
#     print(np.array(buffer).shape)
#     print("***********************************************************")




# def create_cube(agent, cube_name, color=np.array([0, 0, 1.0])):
#     # _quat_cube2world_back = R.from_euler('XYZ', [-180, 0, 180], degrees=True)
    
    
#     if agent.name == "franka":
#         base_pos = agent._init_position
#         _quat_cube2world_front = euler_angles_to_quat(np.array([-np.pi, 0, np.pi]))
#     if agent.name == "aliengo":
#         base_pos, base_ori = agent.get_arm_base_position_orientation()
#         _quat_cube2world_front = base_ori

#     return FixedCuboid(
#             prim_path="/World/" + cube_name,
#             name=cube_name,
#             position=base_pos + np.array([0.5, 0.3, 0.5]),
#             orientation=_quat_cube2world_front,
#             scale=np.array([0.02, 0.02, 0.02]),
#             color=color,
#         )



class HASimulationSystem:
    def __init__(self, task_name, env):
        if os.environ.get('COHERENT_T4_MODE') == 'vlm':
            raise ValueError('Visual control requires merom-video-t4-v3/run.sh all, not the ROS world model')
        self.task_name = task_name
        self.env = env
        

        if len(env.agents) == 0:
            raise ValueError("Cannot execute a task without agents")
        
        self.world_entity_name = self.getWorldEntityName(env.config)
        # print(self.world_entity_name)
        # print("+++++++++++++++++++++++++++++++++++++++++++++")
        for _ in range(50):
            # step simulation
            og.sim.step()

        with tqdm(total=duration, desc="Wait 5 sec before the sim start.", unit="s") as pbar:
            start_time = time.time()
            while True:

                og.sim.step()
                self.update_worldmodel()
                elapsed_time = time.time() - start_time
                pbar.update(elapsed_time - pbar.n)
                
                # Check if 5 seconds have passed
                if elapsed_time > duration:
                    print("5 seconds have passed, exiting loop.")
                    break
        self.update_worldmodel()

        self.skillset = SkillSet(self.task_name, env.agents)
        evidence = None
        output = os.environ.get('COHERENT_T4_DIR')
        if output and task_name == 'Merom_1_int_Task1':
            from t4_camera import RobotCamera
            from t4_evidence import live_evidence
            evidence = live_evidence(output, RobotCamera(og, env), self.skillset)
        self.execution_runner = ExecutionRunner(self.skillset, og.sim.step, record=append_execution_event,
                                                evidence=evidence)
        print(env.agents)
        # input('stop')
        self.logger = LogSet()


        self.simnode = SocketActionTransport(task_name)


        try:
            while og.app.is_running() and not self.simnode.disconnected():
                command = self.simnode.next_command
                if command:
                    self.running_next_step_action(command)
                else:
                    for aliengo_name in self.skillset.aliengo_name_list:
                        self.skillset.aliengo_dog_stand_still(aliengo_name)
                    for quadrotor_name in self.skillset.quadrotor_name_list:
                        self.skillset.quadrotor_hover(quadrotor_name)
                self.skillset.attach()
                og.sim.step()
        finally:
            self.simnode.close()

    def getWorldEntityName(self, env_config):
        robot_config = env_config['robots']
        agent_config = env_config['agents']
        object_config = env_config['objects']


        world_entity_name = []

        for i in range(len(robot_config)):
            entity = robot_config[i]
            world_entity_name.append(entity['name'])
            
        for i in range(len(agent_config)):
            entity = agent_config[i]
            world_entity_name.append(entity['name'])
            
        for i in range(len(object_config)):
            entity = object_config[i]
            world_entity_name.append(entity['name'])
            
        return world_entity_name

    def update_worldmodel(self):
        
        state = dict()

        # print('******Current World Model***********')
        for entity_name in self.world_entity_name:
            prim_path = '/World/' + entity_name
            xform = get_current_stage().GetPrimAtPath(prim_path)
            translate = xform.GetAttribute('xformOp:translate').Get()
            orient = xform.GetAttribute('xformOp:orient').Get()  # scalar-first
            quat_imaginery = np.array(orient.GetImaginary())
            # print(orient.GetReal())
            # print(orient.GetImaginary())
            # print(np.array(orient))
            # print(np.array(orient)[0])
            # import time
            # time.sleep(3)
            state[entity_name] = [np.array(translate)[0], np.array(translate)[1], np.array(translate)[2], 
                                  quat_imaginery[0], quat_imaginery[1], quat_imaginery[2], orient.GetReal()]
            
            # print(xform.GetAuthoredAttributes())
            # print('translate:', xform.GetAttribute('xformOp:translate').Get())
            # print('orient:', xform.GetAttribute('xformOp:orient').Get())
            
            # print('entity name', entity_name)
            # print('translate:', translate)
            # print('orient (scalar-first):', orient)
            # print(state[entity_name])

            if "aliengo" in entity_name:
                arm_base_pos, arm_base_ori = self.env.agents[1].get_arm_base_position_orientation()
                arm_base_pos = arm_base_pos.tolist()
                arm_base_ori = arm_base_ori.tolist()
                state[entity_name].extend([arm_base_pos[0], arm_base_pos[1], arm_base_pos[2], 
                                           arm_base_ori[1], arm_base_ori[2], arm_base_ori[3], arm_base_ori[0]])

              
        worldmodel.set_state(state, self.task_name)

    

    def running_next_step_action(self, command):
        def commit():
            self.logger.action_round_plus1()
            self.update_worldmodel()
        self.simnode.execute(self.execution_runner, command, commit)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_name', type=str, default='Merom_1_int_Task1')


    return parser.parse_args()


def main(args):

    cfg = TASKSET[args.task_name]

    env = og.Environment(configs=cfg, physics_timestep=1/400., action_timestep=16/400.)

    og.sim.enable_viewer_camera_teleoperation()
    # Update the simulator's viewer camera's pose so it points towards the robot


    if 'Merom_1_int' in args.task_name:
        # original Merom_1_int
        # og.sim.viewer_camera.set_position_orientation(
        #     position=np.array([4.86, 7.85, 1.05]),
        #     orientation=np.array([0.4576,0.46,0.54,0.536]),  # (x,y,z,w)

        # )

        # original Merom_1_int (franka back)
        og.sim.viewer_camera.set_position_orientation(
            position=np.array([-2.10719494,  6.81360779,  1.55880719]),
            orientation=np.array([0.47629345, -0.38766603, -0.49748654,  0.61267181]),  # (x,y,z,w)

        )

    
    if 'house_double_floor_lower' in args.task_name:
        # original house_double_floor (garden)
        # og.sim.viewer_camera.set_position_orientation(
        #     position=np.array([20.53, 14.6, 3.1]),
        #     orientation=np.array([0.31,0.537,0.68,0.4]),  # (x,y,z,w)

        # )

        # original house_double_floor (far from fridge)
        og.sim.viewer_camera.set_position_orientation(
            position=np.array([8.25, 3.35, 1.05]),
            orientation=np.array([0.19,0.6,0.737,0.23]),  # (x,y,z,w)
    
        )

        # original house_double_floor (in front of the fridge)
        # og.sim.viewer_camera.set_position_orientation(
        #     position=np.array([5, 2.235, 1.46]),
        #     orientation=np.array([0.058,0.535,0.84,0.075]),  # (x,y,z,w)
          
        # )


        # original house_double_floor (outside)
        # og.sim.viewer_camera.set_position_orientation(
        #     position=np.array([13.43361232, 10.73460434,  1.65867802]),
        #     orientation=np.array([0.57089634, -0.34936513, -0.39396453, 0.62993121]),  # (x,y,z,w)
        # #    
        # )
    ss = HASimulationSystem(task_name=args.task_name, env=env)





if __name__ == '__main__':
    args = parse_args()
    main(args)

