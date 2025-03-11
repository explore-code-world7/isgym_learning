"""
Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto. Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.


Apply Forces At Positions (apply_forces_at_pos.py)
----------------------------
This example shows how to apply rigid body forces at given positions using the tensor API.

"""

from isaacgym import gymutil
from isaacgym import gymapi
from isaacgym import gymtorch

import numpy as np
import torch

# initialize gym
gym = gymapi.acquire_gym()

# parse arguments
args = gymutil.parse_arguments(
    description="Example of applying forces to bodies at given positions")

# configure sim
sim_params = gymapi.SimParams()
sim_params.up_axis = gymapi.UP_AXIS_Z
sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
if args.physics_engine == gymapi.SIM_PHYSX:
    sim_params.substeps = 1
    sim_params.physx.solver_type = 1
    sim_params.physx.num_position_iterations = 4
    sim_params.physx.num_velocity_iterations = 1
    sim_params.physx.num_threads = args.num_threads
    sim_params.physx.use_gpu = args.use_gpu
elif args.physics_engine == gymapi.SIM_FLEX and not args.use_gpu_pipeline:
    sim_params.flex.shape_collision_margin = 0.25
    sim_params.flex.num_outer_iterations = 4
    sim_params.flex.num_inner_iterations = 10
else:
    raise Exception("GPU pipeline is only available with PhysX")

args.use_gpu_pipeline = False
sim_params.use_gpu_pipeline = args.use_gpu_pipeline
device = args.sim_device if args.use_gpu_pipeline else 'cpu'

sim = gym.create_sim(args.compute_device_id, args.graphics_device_id, args.physics_engine, sim_params)
if sim is None:
    raise Exception("Failed to create sim")

# add ground plane
plane_params = gymapi.PlaneParams()
plane_params.normal = gymapi.Vec3(0, 0, 1)
gym.add_ground(sim, plane_params)

# create viewer
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    raise Exception("Failed to create viewer")

# load ball asset
asset_root = "../../assets"
asset_file = "mjcf/nv_ant.xml"
asset = gym.load_asset(sim, asset_root, asset_file, gymapi.AssetOptions())

num_bodies = gym.get_asset_rigid_body_count(asset)
print('num_bodies', num_bodies)

# default pose
pose = gymapi.Transform()
pose.p.z = 1.0

# set up the env grid
num_envs = 4
num_per_row = int(np.sqrt(num_envs))
env_spacing = 2.0
env_lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
env_upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)

# set random seed
np.random.seed(17)


envs = []
handles = []
restore_list = []
dof_list = []
for i in range(num_envs):
    # env *4, ahandle是env中的句柄
    # create env
    env = gym.create_env(sim, env_lower, env_upper, num_per_row)
    envs.append(env)

    # generate random bright color
    c = 0.5 + 0.5 * np.random.random(3)
    color = gymapi.Vec3(c[0], c[1], c[2])

    # ahandle是创建actor返回的句柄,int ...
    ahandle = gym.create_actor(env, asset, pose, "actor", i, 1)
    # print(f"ahandle = {ahandle}")
    actor_state = gym.get_actor_rigid_body_states(env, ahandle, gymapi.STATE_ALL)
    print(f"actor_state = {actor_state}")

    # print("()"*100)
    # print(f"env {i},\n actor.pos.p = {actor_state['pose']['p']}\n actor.pos.r={actor_state['pose']['r']}")
    # print(f"actor.vel.linear = {actor_state['vel']['linear']}\n angular={actor_state['vel']['angular']}\n")

    index = gym.find_actor_rigid_body_index(env, ahandle, "front_left_leg", gymapi.DOMAIN_ACTOR)
    index2 = gym.find_actor_rigid_body_index(env, ahandle, "front_right_leg", gymapi.DOMAIN_ACTOR)
    # print(f"actor_index = {index, index2}")

    # dof_states=(pos,velocity)
    dof_states = gym.get_actor_dof_states(env, ahandle, gymapi.STATE_ALL)
    # print(f"dof_states = {dof_states}")
    # print(f"front_left_leg.state = {dof_states[index]}, front_right_leg.state = {dof_states[index2]}")
    dof_list.append(dof_states)

    restore_list.append(actor_state)

    handles.append(ahandle)
    # print(f"methods on actor handle is \n{dir(ahandle)}")
    gym.set_rigid_body_color(env, ahandle, 0, gymapi.MESH_VISUAL_AND_COLLISION, color)

mid = 0.5 * env_spacing * (num_per_row - 1)
gym.viewer_camera_look_at(viewer, None, gymapi.Vec3(20, mid, 5), gymapi.Vec3(0, mid, 1))


# test env,有哪些接口
# print(env)
print(dir(env))
print(f"handles={handles}")
print(f"restore_list={restore_list}")

env_states = gym.get_env_rigid_body_states(env, gymapi.STATE_ALL)
sim_states = gym.get_sim_rigid_body_states(sim, gymapi.STATE_ALL)
# (position, transform)*9
# print(f"env.states = {env_states}")
# print(f"sim_states = {sim_states}")

# initialize the internal data structures used by the tensor API
gym.prepare_sim(sim)

rb_tensor = gym.acquire_rigid_body_state_tensor(sim)
rb_states = gymtorch.wrap_tensor(rb_tensor)
rb_positions = rb_states[:, 0:3].view(num_envs, num_bodies, 3)

force_offset = 0.2

frame_count = 0
while not gym.query_viewer_has_closed(viewer):

    if (frame_count - 99) % 200 == 0:
        gym.refresh_rigid_body_state_tensor(sim)

        _root_tensor = gym.acquire_actor_root_state_tensor(sim)
        root_tensor = gymtorch.wrap_tensor(_root_tensor)
        print(f"len of root_tensor = {len(root_tensor)}")
        root_position = root_tensor[:, 0:3]
        root_orientation = root_tensor[:, 3:7]
        root_linvels = root_tensor[:, 7:10]
        root_angvels = root_tensor[:, 10:13]
        print(f"root_position =\n {root_position}")
        print(f"root_orientation =\n {root_orientation}")
        print(f"root_linvels =\n {root_linvels}")
        print(f"root_angvels =\n {root_angvels}")

        # set forces and force positions for ant root bodies (first body in each env)
        forces = torch.zeros((num_envs, num_bodies, 3), device=device, dtype=torch.float)
        force_positions = rb_positions.clone()
        forces[:, 0, 2] = 400
        force_positions[:, 0, 1] += force_offset
        gym.apply_rigid_body_force_at_pos_tensors(sim, gymtorch.unwrap_tensor(forces), gymtorch.unwrap_tensor(force_positions), gymapi.ENV_SPACE)

        force_offset = -force_offset

        index = gym.find_actor_rigid_body_index(env, ahandle, "front_left_leg", gymapi.DOMAIN_ACTOR)
        index2 = gym.find_actor_rigid_body_index(env, ahandle, "front_right_leg", gymapi.DOMAIN_ACTOR)
        print(f"actor_index = {index, index2}")

        # dof_states=(pos,velocity)
        dof_states = gym.get_actor_dof_states(env, ahandle, gymapi.STATE_ALL)
        # print(f"dof_states = {dof_states}")
        print(f"front_left_leg.state = {dof_states[index]}, front_right_leg.state = {dof_states[index2]}")

        # gym.set_env_rigid_body_states(env, torch.tensor(sim_states), gymapi.STATE_ALL)
        # [Error] [carb.gym.plugin] Function GymSetEnvRigidBodyStates cannot be used with the GPU pipeline after simulation starts.  Please use the tensor API if possible.  See docs/programming/tensors.html for more info.

    if (frame_count - 199) % 200 == 0:
        # envs = gym.get_env(sim)
        # for i in range(num_envs):
        for i in range(gym.get_env_count(sim)):
            env = gym.get_env(sim, i)
            print(f"restore state = {restore_list[i]},{type(restore_list[i])}")

            gym.set_actor_rigid_body_states(env, handles[i], restore_list[i], gymapi.STATE_ALL)
            gym.set_actor_rigid_body_states(envs[i], handles[i], restore_list[i], gymapi.STATE_ALL)
            gym.set_actor_dof_states(env, handles[i], dof_states[i], gymapi.STATE_ALL)
        # gym.set_actor_rigid_body_states(env, handles[1], restore_list[1], gymapi.STATE_ALL)
        # gym.set_actor_rigid_body_states(env, handles[2], restore_list[2], gymapi.STATE_ALL)
        # gym.set_actor_rigid_body_states(env, handles[3], restore_list[3], gymapi.STATE_ALL)

    # actor_0_state = gym.get_actor_rigid_body_states(env, handles[0], gymapi.STATE_ALL)
    # [Error] [carb.gym.plugin] Function GymGetActorRigidBodyStates cannot be used with the GPU pipeline after simulation starts.  Please use the tensor API if possible.  See docs/programming/tensors.html for more info.

    # step the physics
    gym.simulate(sim)
    gym.fetch_results(sim, True)

    # update the viewer
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)

    # Wait for dt to elapse in real time.
    # This synchronizes the physics simulation with the rendering rate.
    gym.sync_frame_time(sim)

    frame_count += 1

gym.destroy_viewer(viewer)
gym.destroy_sim(sim)
