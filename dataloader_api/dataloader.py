import logging
import glob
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
        self.n_years = len(self.files_paths)
        
        self.sample_offset = getattr(self.params, 'sample_offset', 0)
        self.sample_stride = getattr(self.params, 'sample_stride', 1)

        with h5py.File(self.files_paths[0], 'r') as _f: 
            total_steps = _f['fields'].shape[0] - self.params.multi_steps_finetune 
            
            remaining_steps = total_steps - self.sample_offset
            
            if remaining_steps <= 0:
                raise ValueError(f"Offset {self.sample_offset} is larger than file length!")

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
        
        local_idx = self.sample_offset + int(global_idx % self.n_samples_per_year) * self.sample_stride

        if self.files[year_idx] is None:
            self._open_file(year_idx)

        if local_idx < self.dt * self.n_history:
            local_idx += self.dt * self.n_history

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


class DataLoaderParams:
    def __init__(self):
        self.batch_size = 1                    
        self.num_data_workers = 4               

        self.dt = 1                             # forecast time lenth 
        self.n_history = 0                      # input history lenth 
        self.multi_steps_finetune = 1           # finetune lenth

        self.sample_stride = 3         # stride
        self.sample_offset = 0         # initial time 

        # 69个气象变量的通道索引
        self.in_channels = list(range(69))      
        self.out_channels = list(range(69))     
        self.atmos_channels = list(range(69))   

        # 0-12:   z0-z12   (地位势高度, 13个压力层)
        # 13-25:  q0-q12   (比湿, 13个压力层)
        # 26-38:  t0-t12   (温度, 13个压力层)
        # 39-51:  U0-U12   (纬向风, 13个压力层)
        # 52-64:  V0-V12   (经向风, 13个压力层)
        # 65:     u10      (10米纬向风)
        # 66:     v10      (10米经向风)
        # 67:     t2m      (2米温度)
        # 68:     msl      (海平面气压)

        self.normalize = True                  
        self.normalization = 'zscore'          

        # 标准化统计量文件路径
        self.global_means_path = './data/mean.npy'   
        self.global_stds_path = './data/std.npy'    

        self.add_noise = False                  # 是否添加噪声（训练时数据增强）
        self.noise_std = 0.0                    # 噪声标准差

        self.orography = False                  # 是否使用地形数据
        self.fusion_3d_2d = False               # 是否融合3D和2D数据


if __name__ == '__main__':
    params = DataLoaderParams()

    train_data_path = './data/train'

    train_dataset = GetDataset(params, train_data_path)
    train_loader = data.DataLoader(train_dataset, batch_size=1)

    print(len(train_loader))

    for inputs, targets in iter(train_loader):
        print(inputs.shape, targets.shape)
        print(inputs.dtype, targets.dtype)
        break

    test_data_path = './data/test'

    test_dataset = GetDataset(params, test_data_path)
    test_loader = data.DataLoader(test_dataset, batch_size=1)

    print(len(test_loader))

    for inputs, targets in iter(test_loader):
        print(inputs.shape, targets.shape)
        print(inputs.dtype, targets.dtype)
        break

