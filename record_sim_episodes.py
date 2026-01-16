import time
import os
import numpy as np
import argparse
import matplotlib.pyplot as plt
import h5py

from constants import PUPPET_GRIPPER_POSITION_NORMALIZE_FN, SIM_TASK_CONFIGS
from ee_sim_env import make_ee_sim_env
from sim_env import make_sim_env, BOX_POSE
from scripted_policy import PickAndTransferPolicy, InsertionPolicy

import IPython
e = IPython.embed


def main(args):
    """
    Generate demonstration data in simulation.
    First rollout the policy (defined in ee space) in ee_sim_env. Obtain the joint trajectory.
    Replace the gripper joint positions with the commanded joint position.
    Replay this joint trajectory (as action sequence) in sim_env, and record all observations.
    Save this episode of data, and continue to next episode of data collection.
    生成模拟中的演示数据。
    首先在端效应器（end-effector） ee_sim_env 中运行策略（在 ee 空间中定义）。获得关节轨迹。
    用命令的关节位置替换夹持器关节位置。
    在 sim_env 中重放此关节轨迹（作为动作序列），并记录所有观察结果。
    保存此数据集为HDF5格式，并继续下一个数据集的收集
    """

    task_name = args['task_name']
    dataset_dir = args['dataset_dir']
    num_episodes = args['num_episodes']
    onscreen_render = args['onscreen_render']
    inject_noise = False
    render_cam_name = 'top'

    if not os.path.isdir(dataset_dir):
        os.makedirs(dataset_dir, exist_ok=True)

    episode_len = SIM_TASK_CONFIGS[task_name]['episode_len']
    camera_names = SIM_TASK_CONFIGS[task_name]['camera_names']
    
    #不同任务，不同策略
    if task_name == 'sim_transfer_cube_scripted':
        policy_cls = PickAndTransferPolicy
    elif task_name == 'sim_insertion_scripted':
        policy_cls = InsertionPolicy
    elif task_name == 'sim_transfer_cube_scripted_mirror':
        policy_cls = PickAndTransferPolicy
    else:
        raise NotImplementedError

    success = []

    #循环遍历多个episode，每个episode代表一次完整的任务执行
    for episode_idx in range(num_episodes):
        print(f'{episode_idx=}')
        print('Rollout out EE space scripted policy')
        # setup the environment
        #调用函数，创建模拟环境
        env = make_ee_sim_env(task_name)
        #重置环境，获取初始时间步，ts包含观测数据（如图像、关节位置）和奖励等
        ts = env.reset()
        #创建列表，存储整个episode的时间步数据，将初始时间步加入列表
        episode = [ts]
        #创建策略对象，传入是否注入噪声的参数
        policy = policy_cls(inject_noise)
        # setup plotting 设置绘图（用于可视化）
        if onscreen_render:
            #创建matplotlib 子图，用于显示图像
            ax = plt.subplot()
            #显示初始观测图像，imshow用于显示图像数据
            plt_img = ax.imshow(ts.observation['images'][render_cam_name])
            #开启交互模式，允许实时更新图像而不阻塞代码执行
            plt.ion()
        # 内层循环
        for step in range(episode_len):
            #时间步-策略-动作，动作-环境执行-将观测数据加入episode列表
            action = policy(ts)
            ts = env.step(action)
            episode.append(ts)
            if onscreen_render:
                #更新显示的图像数据为当前时间步的观测图像
                plt_img.set_data(ts.observation['images'][render_cam_name])
                #暂停0.002秒，允许图像刷新
                plt.pause(0.002)
        # 关闭绘图窗口，清理资源
        plt.close()

        #计算episode的总奖励,跳过初始时间步,因为初始步通常无奖励
        episode_return = np.sum([ts.reward for ts in episode[1:]])
        #计算episode中的最大奖励
        episode_max_reward = np.max([ts.reward for ts in episode[1:]])
        #如果最大奖励等于任务的最大奖励，表示任务成功
        if episode_max_reward == env.task.max_reward:
            print(f"{episode_idx=} Successful, {episode_return=}")
        else:
            print(f"{episode_idx=} Failed")

        #关节轨迹列表，包含每个时间步的关节位置，qpos是关节位置观测数据（14维数组，包括左右手臂关节和夹持器）
        # episode包含初始时间步，长度为episode_len + 1，joint_traj长度也是episode_len + 1
        joint_traj = [ts.observation['qpos'] for ts in episode]
        # replace gripper pose with gripper control
        #提取夹持器控制轨迹
        gripper_ctrl_traj = [ts.observation['gripper_ctrl'] for ts in episode]
        
        
        for joint, ctrl in zip(joint_traj, gripper_ctrl_traj):
            #计算左夹持器和右夹持器的归一化位置，PUPPET_GRIPPER_POSITION_NORMALIZE_FN是归一化函数
            #将原始控制信号 ctrl[0]（左夹持器）转换为关节位置
            left_ctrl = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[0])
            right_ctrl = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[2])
            #将左夹持器的标准化位置赋值给关节轨迹的第7个元素
            joint[6] = left_ctrl
            #将右夹持器的标准化位置赋值给关节轨迹的第14个元素（索引13，对应右夹持器关节）
            joint[6+7] = right_ctrl
        #用于后续
        subtask_info = episode[0].observation['env_state'].copy() # box pose at step 0

        # clear unused variables
        del env
        del episode
        del policyjoint_traj

        # setup the environment
        print('Replaying joint commands')
        env = make_sim_env(task_name)
        #？？
        BOX_POSE[0] = subtask_info # make sure the sim_env has the same object configurations as ee_sim_env
        ts = env.reset()

        # episode_replay存放初始时间步
        episode_replay = [ts]
        # setup plotting
        if onscreen_render:
            ax = plt.subplot()
            plt_img = ax.imshow(ts.observation['images'][render_cam_name])
            plt.ion()

        # joint_traj长度为episode_len + 1,所以经过下面，episode_replay长度为episode_len + 2
        for t in range(len(joint_traj)): # note: this will increase episode length by 1
            action = joint_traj[t]
            ts = env.step(action)
            episode_replay.append(ts)
            if onscreen_render:
                plt_img.set_data(ts.observation['images'][render_cam_name])
                plt.pause(0.02)

        episode_return = np.sum([ts.reward for ts in episode_replay[1:]])
        episode_max_reward = np.max([ts.reward for ts in episode_replay[1:]])
        if episode_max_reward == env.task.max_reward:
            success.append(1)
            print(f"{episode_idx=} Successful, {episode_return=}")
        else:
            success.append(0)
            print(f"{episode_idx=} Failed")

        plt.close()

        """
        For each timestep:
        observations
        - images
            - each_cam_name     (480, 640, 3) 'uint8'
        - qpos                  (14,)         'float64'
        - qvel                  (14,)         'float64'

        action                  (14,)         'float64'
        """

        data_dict = {
            '/observations/qpos': [],
            '/observations/qvel': [],
            '/action': [],
        }
        for cam_name in camera_names:
            data_dict[f'/observations/images/{cam_name}'] = []

        # because the replaying, there will be eps_len + 1 actions and eps_len + 2 timesteps
        # truncate here to be consistent
        # 截断原因：为了数据一致性，保存是动作和观测要对齐；通常动作序列是episode_len，观测序列是episode_len + 1
        joint_traj = joint_traj[:-1]
        episode_replay = episode_replay[:-1]

        # len(joint_traj) i.e. actions: max_timesteps
        # len(episode_replay) i.e. time steps: max_timesteps + 1
        max_timesteps = len(joint_traj)
        while joint_traj:
            #.pop(0)返回并删除第1个元素
            action = joint_traj.pop(0)
            ts = episode_replay.pop(0)
            #存储qpos, qvel, action, 图像数据到data_dict数据字典中
            data_dict['/observations/qpos'].append(ts.observation['qpos'])
            data_dict['/observations/qvel'].append(ts.observation['qvel'])
            data_dict['/action'].append(action)
            for cam_name in camera_names:
                data_dict[f'/observations/images/{cam_name}'].append(ts.observation['images'][cam_name])

        # HDF5
        # t0记录当前时间，用于计算保存数据所需时间
        t0 = time.time()
        dataset_path = os.path.join(dataset_dir, f'episode_{episode_idx}')
        #打开文件，写入模式，设置缓存大小为2MB
        with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024 ** 2 * 2) as root:
            # 设置文件属性，标记为模拟数据
            root.attrs['sim'] = True
            # 创建“observations”组，用于存储观测数据
            obs = root.create_group('observations')
            # 在 'observations' 下创建 'images' 子组
            image = obs.create_group('images')
            # 为每个相机创建数据集，_是惯用符号，表示“哑变量”，用于接受不需要使用的返回值
            for cam_name in camera_names:
                _ = image.create_dataset(cam_name, (max_timesteps, 480, 640, 3), dtype='uint8',
                                         chunks=(1, 480, 640, 3), )
            # compression='gzip',compression_opts=2,)
            # compression=32001, compression_opts=(0, 0, 0, 0, 9, 1, 1), shuffle=False)
            qpos = obs.create_dataset('qpos', (max_timesteps, 14))
            qvel = obs.create_dataset('qvel', (max_timesteps, 14))
            action = root.create_dataset('action', (max_timesteps, 14))
            #遍历数据字典的键值对，[...]指定要赋值的切片，相当于root[name][:] = array，...表示整个数据集
            for name, array in data_dict.items():
                root[name][...] = array
        print(f'Saving: {time.time() - t0:.1f} secs\n')

    print(f'Saved to {dataset_dir}')
    print(f'Success: {np.sum(success)} / {len(success)}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_name', action='store', type=str, help='task_name', required=True)
    parser.add_argument('--dataset_dir', action='store', type=str, help='dataset saving dir', required=True)
    parser.add_argument('--num_episodes', action='store', type=int, help='num_episodes', required=False)
    parser.add_argument('--onscreen_render', action='store_true')
    
    main(vars(parser.parse_args()))

