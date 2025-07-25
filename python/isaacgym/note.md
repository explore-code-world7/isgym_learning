# torch_utils
1. quat_apply和quat_rotate都用于旋转， 但I/O不同, 
quat_apply: ([num_envs*4], [num_envs*3])
quat_rotate: ([num_envs, 4], [num_envs, 3])
* quat_rotate_inverse逆向罢了
* 其他，四元数-轴角-euler-rotate_matrix转化


2. quat_conjugate:

3. quat_multiply: batch realize for quat multiply

4. tf_apply+vector: batch transform+rotate
* tf_combine: blend
* tf_inverse: reverse a transform

5. get_euler_xyz+quat_from_euler_xyz: 

6. scale/random_float_dir_2/tensor_clamp: 放缩、随机生成

