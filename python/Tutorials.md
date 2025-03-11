## Draw a line 

```python
    gym.step_graphics(sim)

    # 绘制坐标轴
    env_origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    axis_length = 2.0  # 坐标轴长度

    # 定义线段顶点（起点和终点）
    vertices = np.array([
        env_origin, [axis_length, 0, 0],  # X轴
        env_origin, [0, axis_length, 0],  # Y轴
        env_origin, [0, 0, axis_length]   # Z轴
    ], dtype=np.float32).flatten()

    # 定义颜色（RGB）
    colors = np.array([
        [1, 0, 0], 
        [0, 1, 0], 
        [0, 0, 1]
    ], dtype=np.float32).flatten()

    # 添加线段（3条）
    gym.add_lines(
        viewer,
        envs[0],
        3,  # 线段数量
        vertices,
        colors
    )

    gym.draw_viewer(viewer, sim, True)
```