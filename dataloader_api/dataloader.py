import logging
import glob
from bisect import bisect_right
import torch
import random
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.utils.data as data
from torch import Tensor
import h5py
import math
import os


def reshape_fields(img, inp_or_tar, params, train, normalize=True, orog=None, add_noise=False):

    if len(np.shape(img)) == 3:
        img = np.expand_dims(img, 0)


    n_history = np.shape(img)[0] - 1
    img_shape_x = np.shape(img)[-2]
    img_shape_y = np.shape(img)[-1]
    n_channels = np.shape(img)[1] # this will either be N_in_channels or N_out_channels

    if inp_or_tar == 'inp':
        channels = params.in_channels
    else:
        channels = params.out_channels

    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    mean_path = os.path.join(parent_dir, params.global_means_path)
    std_path = os.path.join(parent_dir, params.global_stds_path)

    if normalize and params.normalization == 'zscore':
        means = np.load(mean_path)[:, channels]
        stds = np.load(std_path)[:, channels]
        img -=means
        img /=stds

    img = np.squeeze(img)

    # return torch.as_tensor(img)
    return torch.as_tensor(img, dtype=torch.float32)



class GetDataset(Dataset):
    def __init__(self, params, location, train=True):
        self.params = params
        self.location = location
        self.train = train
        self.normalize = params.normalize
        self.dt = params.dt
        self.n_history = params.n_history
        self.in_channels = np.array(params.in_channels)
        self.out_channels = np.array(params.out_channels)
        self.atmos_channels = np.array(params.atmos_channels)
        self.n_in_channels = len(self.in_channels)
        self.n_out_channels = len(self.out_channels)
        self.add_noise = params.add_noise

        self._get_files_stats()


    def _get_files_stats(self):
        self.files_paths = glob.glob(self.location + "/*.h5")
        self.files_paths.sort()
        if not self.files_paths:
            raise FileNotFoundError(f"No .h5 files found in {self.location}")
        self.n_years = len(self.files_paths)

        # 获取 offset 参数，默认为 0
        self.sample_offset = getattr(self.params, 'sample_offset', 0)
        self.sample_stride = getattr(self.params, 'sample_stride', 1)

        with h5py.File(self.files_paths[0], 'r') as _f:
            # 1. 这一年原始总共可用的物理步数
            total_steps = _f['fields'].shape[0] - self.params.multi_steps_finetune

            # 2. 从 offset 开始，还剩下多少步可以用
            # 如果 offset = 2, total_steps = 1000, 则剩下 998 步
            remaining_steps = total_steps - self.sample_offset

            if remaining_steps <= 0:
                raise ValueError(f"Offset {self.sample_offset} is larger than file length!")

            # 3. 计算在剩余步数里，按 stride 能取多少个样本
            self.n_samples_per_year = (remaining_steps + self.sample_stride - 1) // self.sample_stride

            self.img_shape_x = _f['fields'].shape[2] - 1
            self.img_shape_y = _f['fields'].shape[3]

        self.n_samples_total = self.n_years * self.n_samples_per_year
        self.files = [None for _ in range(self.n_years)]

        logging.info(f"Start Offset: {self.sample_offset}, Stride: {self.sample_stride}")
        logging.info(f"Samples per year: {self.n_samples_per_year}")

    def _open_file(self, year_idx):
        _file = h5py.File(self.files_paths[year_idx], 'r')
        self.files[year_idx] = _file['fields']

    def __len__(self):
        return self.n_samples_total

    def __getitem__(self, global_idx):
        year_idx  = int(global_idx / self.n_samples_per_year)

        # 关键映射逻辑：offset + (相对索引 * 步长)
        # 举例：offset=2, stride=8
        # global_idx=0 -> local_idx = 2 + 0*8 = 2
        # global_idx=1 -> local_idx = 2 + 1*8 = 10
        local_idx = self.sample_offset + int(global_idx % self.n_samples_per_year) * self.sample_stride

        if self.files[year_idx] is None:
            self._open_file(year_idx)

        # 历史检查逻辑（保留）：
        # 注意：如果你的 offset 设置得比历史长度小，这里会强制把索引往后推
        if local_idx < self.dt * self.n_history:
            local_idx += self.dt * self.n_history

        # 判定是否能取到 dt 之后的 target
        # 这里的上限检查也要基于原始物理长度
        actual_limit = (self.n_samples_per_year - 1) * self.sample_stride + self.sample_offset
        step = 0 if local_idx >= actual_limit else self.dt

        orog = None

        if self.params.multi_steps_finetune == 1:
            if local_idx == 1463:
                local_idx = 1462
            if local_idx == 1464:
                local_idx = 1463

            inp = reshape_fields(
                    np.nan_to_num(self.files[year_idx][(local_idx-self.dt*self.n_history):(local_idx+1):self.dt, self.in_channels, :120, :240], nan=0),
                    'inp',
                    self.params,
                    self.train,
                    self.normalize,
                    orog,
                    self.add_noise
                )

            tar = reshape_fields(
                    np.nan_to_num(self.files[year_idx][local_idx+step, self.out_channels, :120, :240], nan=0),
                    'tar',
                    self.params,
                    self.train,
                    self.normalize,
                    orog
                )

        elif self.params.multi_steps_finetune > 1:
            if local_idx == 1463:
                local_idx = 1462
            if local_idx == 1464:
                local_idx = 1463

            inp = reshape_fields(
                    np.nan_to_num(self.files[year_idx][(local_idx-self.dt*self.n_history):(local_idx+1):self.dt, self.in_channels, :120, :240], nan=0),
                    'inp',
                    self.params,
                    self.train,
                    self.normalize,
                    orog,
                    self.add_noise
                )
            tar = reshape_fields(
                    np.nan_to_num(self.files[year_idx][local_idx+step:local_idx+step+self.params.multi_steps_finetune, self.out_channels, :120, :240], nan=0),
                    'tar',
                    self.params,
                    self.train,
                    self.normalize,
                    orog
                )

        return inp, tar


class RolloutDataset(GetDataset):
    """Pair one input frame with a complete future trajectory in the same file."""

    def _get_files_stats(self):
        self.files_paths = sorted(glob.glob(os.path.join(self.location, "*.h5")))
        if not self.files_paths:
            raise FileNotFoundError(f"No .h5 files found in {self.location}")

        self.sample_offset = self.params.sample_offset
        self.sample_stride = self.params.sample_stride
        self.horizon = self.params.multi_steps_finetune
        self.files = [None] * len(self.files_paths)
        self.sample_ends = []
        total = 0
        for path in self.files_paths:
            with h5py.File(path, "r") as handle:
                length = handle["fields"].shape[0]
            stop = length - self.horizon * self.dt
            total += len(range(self.sample_offset, stop, self.sample_stride))
            self.sample_ends.append(total)

        if total == 0:
            raise ValueError(f"No complete {self.horizon}-step windows in {self.location}")
        self.n_samples_total = total

    def __getitem__(self, index):
        if not 0 <= index < self.n_samples_total:
            raise IndexError(index)
        file_index = bisect_right(self.sample_ends, index)
        preceding_samples = self.sample_ends[file_index - 1] if file_index else 0
        start = self.sample_offset + (index - preceding_samples) * self.sample_stride
        if self.files[file_index] is None:
            self._open_file(file_index)
        fields = self.files[file_index]
        future = slice(start + self.dt, start + (self.horizon + 1) * self.dt, self.dt)
        condition = np.nan_to_num(fields[start, self.in_channels, :120, :240], nan=0)
        targets = np.nan_to_num(fields[future, self.out_channels, :120, :240], nan=0)
        return (
            reshape_fields(condition, "inp", self.params, self.train, self.normalize),
            reshape_fields(targets, "tar", self.params, self.train, self.normalize),
        )


class DataLoaderParams:
    """
    数据加载器参数配置类
    包含所有 get_data_loader 和 GetDataset 需要的参数
    """

    def __init__(self):
        # ==================== 基础配置 ====================
        self.batch_size = 1                    # 批次大小
        self.num_data_workers = 4               # 数据加载的工作进程数

        # ==================== 时间步配置 ====================
        self.dt = 1                             # 预测时间步长（1表示预测下一个6小时）
        self.n_history = 0                      # 输入的历史时间步数（0表示只用当前时刻）
        self.multi_steps_finetune = 1           # 多步微调的步数（1=单步，>1=多步训练）

        self.sample_stride = 3         # 步长
        self.sample_offset = 0         # 初始时间偏移量（从第几个step开始取）

        # 69个气象变量的通道索引
        self.in_channels = list(range(69))      # 输入通道: [0, 1, 2, ..., 68]
        self.out_channels = list(range(69))     # 输出通道: [0, 1, 2, ..., 68]
        self.atmos_channels = list(range(69))   # 大气通道: [0, 1, 2, ..., 68]

        # 详细的通道说明：
        # 0-12:   z0-z12   (地位势高度, 13个压力层)
        # 13-25:  q0-q12   (比湿, 13个压力层)
        # 26-38:  t0-t12   (温度, 13个压力层)
        # 39-51:  U0-U12   (纬向风, 13个压力层)
        # 52-64:  V0-V12   (经向风, 13个压力层)
        # 65:     u10      (10米纬向风)
        # 66:     v10      (10米经向风)
        # 67:     t2m      (2米温度)
        # 68:     msl      (海平面气压)

        # ==================== 标准化配置 ====================
        self.normalize = True                   # 是否进行标准化
        self.normalization = 'zscore'           # 标准化方法: 'zscore', 'minmax', 'zscore_lat'

        # 标准化统计量文件路径
        self.global_means_path = 'data/mean.npy'   # 均值文件
        self.global_stds_path = 'data/std.npy'     # 标准差文件

        # ==================== 数据增强配置 ====================
        self.add_noise = False                  # 是否添加噪声（训练时数据增强）
        self.noise_std = 0.0                    # 噪声标准差

        # ==================== 其他配置 ====================
        self.orography = False                  # 是否使用地形数据
        self.fusion_3d_2d = False               # 是否融合3D和2D数据


if __name__ == '__main__':
    params = DataLoaderParams()

    train_data_path = 'data/train'

    train_dataset = GetDataset(params, train_data_path)
    train_loader = data.DataLoader(train_dataset, batch_size=1)

    print(len(train_loader))

    for inputs, targets in iter(train_loader):
        print(inputs.shape, targets.shape)
        print(inputs.dtype, targets.dtype)
        break

    test_data_path = 'data/valid'

    test_dataset = GetDataset(params, test_data_path)
    test_loader = data.DataLoader(test_dataset, batch_size=1)

    print(len(test_loader))

    for inputs, targets in iter(test_loader):
        print(inputs.shape, targets.shape)
        print(inputs.dtype, targets.dtype)
        break
