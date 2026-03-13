import matplotlib.pyplot as plt
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap

# 1. 初始化 NuScenes 数据集 (确保路径正确)
nusc = NuScenes(version='v1.0-mini', dataroot='/workspace/data/nuscenes', verbose=False)

# 2. 选择一个场景并获取地图名称
scene = nusc.scene[0] 
log_token = scene['log_token']
log_info = nusc.get('log', log_token)
map_name = log_info['location'] 

# 3. 初始化地图 API
nusc_map = NuScenesMap(dataroot='/workspace/data/nuscenes', map_name=map_name)

# 4. 提取该场景中所有的 ego_poses (轨迹)
# 我们需要遍历场景中的每一个 sample，并获取其对应的 ego_pose
scene_poses = []
sample_token = scene['first_sample_token']
while sample_token != '':
    sample = nusc.get('sample', sample_token)
    # 获取该 sample 对应的 lidar 数据的位姿（作为车辆中心位姿）
    lidar_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
    scene_poses.append(ego_pose)
    sample_token = sample['next']

fig, ax = nusc_map.render_layers(nusc_map.non_geometric_layers, figsize=1)

# 6. 绘制车辆轨迹
for pose in scene_poses:
    # pose['translation'] 是 [x, y, z]
    ax.plot(pose['translation'][0], pose['translation'][1], 'ro', markersize=3)

# 绘制起点（绿色）和终点（蓝色）
ax.plot(scene_poses[0]['translation'][0], scene_poses[0]['translation'][1], 'gx', markersize=10, label='Start')
ax.plot(scene_poses[-1]['translation'][0], scene_poses[-1]['translation'][1], 'bx', markersize=10, label='End')

plt.title(f"Scene: {scene['name']} in {map_name}")
plt.legend()
plt.axis('equal')
# plt.show()

# 如果在无界面服务器运行，请取消下行注释保存图片
plt.savefig('map_trajectory.png')