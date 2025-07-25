"""
Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto. Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.

Actor Scaling
------------
- Loads a handful of MJCF and URDF assets and scales them using the runtime scaling API
"""

import math
import numpy as np
from isaacgym import gymapi, gymutil
import pdb
from isaacgym import gymtorch
import torch

class AssetDesc:
    def __init__(self, file_name, flip_visual_attachments=False):
        self.file_name = file_name
        self.flip_visual_attachments = flip_visual_attachments


asset_descriptors = [
    # AssetDesc("urdf/sektion_cabinet_model/urdf/sektion_cabinet.urdf", False),
    # AssetDesc("urdf/franka_description/robots/franka_panda.urdf", True),
    # AssetDesc("urdf/kinova_description/urdf/kinova.urdf", False),
    # AssetDesc("urdf/anymal_b_simple_description/urdf/anymal.urdf", True),
    # AssetDesc("urdf/kuka_allegro_description/kuka_allegro.urdf", False),
    # AssetDesc("mjcf/open_ai_assets/hand/shadow_hand.xml", False),
    # AssetDesc("urdf/objects/cube_multicolor.urdf", True),
    # AssetDesc("urdf/g1_description/g1_12dof.urdf", False),
    # AssetDesc("urdf/h1_description/urdf/h1.urdf", True),
    # AssetDesc("urdf/h1_2_description/h1_2.urdf", False),
    # AssetDesc("urdf/h1_2_description/h1_2_handless.urdf", False),
    # AssetDesc("urdf/h1_description/urdf/thumb_proximal.urdf", True),
    # AssetDesc("urdf/h1_description/urdf/h1_with_thumb.urdf", True),
    AssetDesc("urdf/h1_description/urdf/h1_with_hand_pruned.urdf", True),
    # AssetDesc("urdf/h1_description/urdf/hand.urdf", True),
    # AssetDesc("urdf/h1_description/urdf/hand_base.urdf", True),
    # AssetDesc("urdf/h1_description/urdf/h1_with_hand_wrist.urdf", True),
]

args = gymutil.parse_arguments(
    description="Actor scaling. Demonstrates runtime scaling of actors",
    custom_parameters=[
        {"name": "--min_scale", "type": float, "default": 0.5, "help": "Lower scale value"},
        {"name": "--max_scale", "type": float, "default": 2.0, "help": "Upper scale value"},
        {"name": "--num_columns", "type": int, "default": 4, "help": "Number of actors from the same asset in one row"}
    ]
)

# initialize gym
gym = gymapi.acquire_gym()

# configure sim
sim_params = gymapi.SimParams()
sim_params.dt = dt = 1.0 / 60.0
if args.physics_engine == gymapi.SIM_FLEX:
    pass
elif args.physics_engine == gymapi.SIM_PHYSX:
    sim_params.physx.solver_type = 1
    sim_params.physx.num_position_iterations = 6
    sim_params.physx.num_velocity_iterations = 0
    sim_params.physx.num_threads = args.num_threads
    sim_params.physx.use_gpu = args.use_gpu

sim_params.use_gpu_pipeline = False
if args.use_gpu_pipeline:
    print("WARNING: Forcing CPU pipeline.")

sim = gym.create_sim(args.compute_device_id, args.graphics_device_id, args.physics_engine, sim_params)

# add ground plane
plane_params = gymapi.PlaneParams()
gym.add_ground(sim, plane_params)

# create viewer
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    print("*** Failed to create viewer")
    quit()

# load asset
asset_root = "../../assets"

assets = []
for asset_desc in asset_descriptors:
    asset_file = asset_desc.file_name

    asset_options = gymapi.AssetOptions()
    asset_options.fix_base_link = True
    asset_options.flip_visual_attachments = asset_desc.flip_visual_attachments
    asset_options.use_mesh_materials = True
    asset_options.replace_cylinder_with_capsule = True

    print("Loading asset '%s' from '%s'" % (asset_file, asset_root))
    assets.append(gym.load_asset(sim, asset_root, asset_file, asset_options))

dof_dict = gym.get_asset_dof_dict(assets[0])


elbow_names = ["left_elbow_joint", "right_elbow_joint"]
elbow_indexes = [dof_dict[elbow_name] for elbow_name in elbow_names]
elbow_target = 1.30

shoulder_pitch_dof_names = ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
shoulder_pitch_dof_indexes = [dof_dict[_name] for _name in shoulder_pitch_dof_names]
shoulder_pitch_target = [-1.3, -1.3]

shoulder_roll_dof_names = ["left_shoulder_roll_joint", "right_shoulder_roll_joint"]
shoulder_roll_dof_indexes = [dof_dict[_name] for _name in shoulder_roll_dof_names]
shoulder_roll_target = 0.0

shoulder_yaw_dof_names = ["left_shoulder_yaw_joint", "right_shoulder_yaw_joint"]
shoulder_yaw_dof_indexes = [dof_dict[_name] for _name in shoulder_yaw_dof_names]
shoulder_yaw_target = [0.3, -0.3]
# shoulder_yaw_target = [-1.3, 1.3]
"""
[0.0, 0.0]会内八;
[-1.3, 1.3]会内八到底； + pi/2 = 0.27, 差不多正常
"""

rigid_body_dict = gym.get_asset_rigid_body_dict(assets[0])
# elbow_Still=1.30
# forward_wave = -1.25
# backward_wave = 2.61
ankle_names = ["left_ankle_link", "right_ankle_link"]
elbow_links = ["left_elbow_link", "right_elbow_link"]
ankle_indexes = [rigid_body_dict[ankle_name] for ankle_name in ankle_names]
elbow_link_indexes = [rigid_body_dict[ankle_name] for ankle_name in elbow_links]

# set up the env grid
spacing = 1
env_lower = gymapi.Vec3(-spacing, 0.0, -spacing)
env_upper = gymapi.Vec3(spacing, spacing, spacing)

# position the camera
cam_pos = gymapi.Vec3(5.0, 2.51, 0)
cam_target = gymapi.Vec3(3.0, 2.5, 1)
gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

# cache useful handles
envs = []
actor_handles = []

scale_range = args.max_scale - args.min_scale
if args.num_columns == 1:
    scales = [args.min_scale]
else:
    scales = [args.min_scale + scale_range * c / (args.num_columns - 1) for c in range(args.num_columns)]

for i, asset in enumerate(assets):
    for s_id, scale in enumerate(scales):
        # create env
        env = gym.create_env(sim, env_lower, env_upper, args.num_columns)
        envs.append(env)

        # add actor
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 3, 0.0)

        if s_id <2:
            pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        else:
            pose.r = gymapi.Quat(-0.707107, 0.0, 0.0, 0.707107)

        # create actor
        actor_handle = gym.create_actor(env, asset, pose, "actor", i, 0)
        actor_handles.append(actor_handle)

        gym.set_actor_scale(env, actor_handle, scale)
        gym.set_rigid_body_color(env, actor_handle, elbow_link_indexes[0], gymapi.MESH_VISUAL_AND_COLLISION, gymapi.Vec3(1.0, 1.0, 1.0))
        gym.set_rigid_body_color(env, actor_handle, elbow_link_indexes[1], gymapi.MESH_VISUAL_AND_COLLISION, gymapi.Vec3(1.0, 1.0, 1.0))

num_env = len(envs)

dof_state = gym.acquire_dof_state_tensor(sim)
dof_state_tensor = gymtorch.wrap_tensor(dof_state)
dof_state_tensor_view = dof_state_tensor.view(num_env, -1, 2)
# dof_state_tensor_view[:, elbow_indexes, 0] = elbow_target
# dof_state_tensor_view[:, shoulder_roll_dof_indexes, 0] = shoulder_roll_target
print(shoulder_yaw_dof_indexes)
print(shoulder_pitch_dof_indexes)
print(shoulder_roll_dof_indexes)

dof_state_tensor_view[:, shoulder_yaw_dof_indexes[0], 0] = shoulder_yaw_target[0]
dof_state_tensor_view[:, shoulder_yaw_dof_indexes[1], 0] = shoulder_yaw_target[1]
dof_state_tensor_view[:, shoulder_pitch_dof_indexes[0], 0] = shoulder_pitch_target[0]
dof_state_tensor_view[:, shoulder_pitch_dof_indexes[1], 0] = shoulder_pitch_target[1]
gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state_tensor))

frame_no = 0

# print base_quat
while not gym.query_viewer_has_closed(viewer):
    # step the physics
    # if frame_no <= 1:
    #     gym.simulate(sim)
    if frame_no == 10:
        rigid_body_state = gym.acquire_rigid_body_state_tensor(sim)
        rigid_body_state_tensor = gymtorch.wrap_tensor(rigid_body_state).view(num_env, -1, 13)
        feet_poses = rigid_body_state_tensor[:, ankle_indexes, :3]
        feet_distance = torch.norm(feet_poses[:,0,:] - feet_poses[:, 1, :], p=2, dim=1)
        print(f"feet_distances = {feet_distance}") # =0.403

    gym.fetch_results(sim, True)

    # update the viewer
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)

    # Wait for dt to elapse in real time.
    # This synchronizes the physics simulation with the rendering rate.
    gym.sync_frame_time(sim)
    frame_no+=1

print("Done")

gym.destroy_viewer(viewer)
gym.destroy_sim(sim)
