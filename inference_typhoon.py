import sys
import os
# Add parent directory to Python path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import h5py
from tqdm import tqdm
from models import *
from generating.loss import *
from generating.precond import *
from generating.sampler import *
from dataloader_api.dataloader import *
import argparse

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def date_to_index(month, day, hour, year=None, base_year=None):
    """
    Convert month, day, hour to index with 6-hour intervals.

    If year and base_year are both provided and different, calculates absolute index
    from base_year. Otherwise, calculates relative index within the year.

    Args:
        month: Month (1-12)
        day: Day of month (1-31)
        hour: Hour (0, 6, 12, 18)
        year: Year (optional, for the target date)
        base_year: Starting year of dataset (optional, for multi-year datasets)

    Returns:
        index: Corresponding index in the dataset

    Examples:
        # For single-year file (e.g., 2024.h5):
        date_to_index(8, 17, 0, year=2024)  # Returns index within 2024

        # For multi-year file starting from 2018:
        date_to_index(8, 17, 0, year=2024, base_year=2018)  # Returns absolute index
    """
    # Check if leap year
    def is_leap_year(y):
        return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)

    # Determine which year to use for calculation
    target_year = year if year is not None else base_year if base_year is not None else 2018

    # Days in each month for the target year
    days_in_month = [31, 29 if is_leap_year(target_year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    # Calculate total days
    total_days = 0

    # If both year and base_year are provided and different, add days for complete years
    if year is not None and base_year is not None and year != base_year:
        for y in range(base_year, year):
            total_days += 366 if is_leap_year(y) else 365

    # Add days for complete months in current year
    total_days += sum(days_in_month[:month-1])

    # Add days in current month
    total_days += (day - 1)

    # Calculate index: 4 samples per day (00:00, 06:00, 12:00, 18:00)
    index = total_days * 4 + hour // 6

    return index

def get_args():
    parser = argparse.ArgumentParser("ensemble_forecast_inference")
    parser.add_argument('--selected-model', default='tyche', type=str)
    parser.add_argument('--selected-precond', default='MeanFlow', type=str)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--num-steps', default=1, type=int)
    parser.add_argument('--num-ensemble', default=20, type=int)
    parser.add_argument('--n-iter', default=30, type=int)
    parser.add_argument('--model-path', default='./checkpoints/', type=str)
    return parser.parse_args()
args = get_args()
print(args)


net = Tyche(img_resolution=(120, 240), in_channels=69, out_channels=69, window_size=[10, 10], 
                shift_size=[5, 5], patch_size=[2, 2], depth=12, dim=1024, heads=12, flash=True, logvar=False)



if args.selected_precond == 'EDM':
    model = EDMPrecond(model=net, sigma_data=1, sigma_min=0.02, sigma_max=88)
    loss_fn = EDMLoss()

elif args.selected_precond == 'Trig':
    model = PassPrecond(model=net)
    loss_fn = TrigFlowLoss()

elif args.selected_precond == 'SCM':
    model = PassPrecond(model=net)
    loss_fn = SCMLoss()

elif args.selected_precond == 'MeanFlow':
    model = MeanFlowPrecond(model=net)
    loss_fn = MeanFlowLoss()

else:
    print(f"Error: Unknown precond name '{args.selected_precond}'。")
    print("Valid precond options include: 'EDM', 'FM', 'Trig', 'SCM'")
    exit() 

best_model_path = './checkpoints/best_model.pth'
print(best_model_path)

state_dict = torch.load(best_model_path, weights_only=True, map_location=device)
new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith('module.'):
        new_state_dict[k[7:]] = v 
    else:
        new_state_dict[k] = v

# model.load_state_dict(new_state_dict)
net.load_state_dict(new_state_dict, strict=True)
model.to(device)



class Get_Test_Dataset(Dataset):
    def __init__(self, params, file_path):
        self.params = params
        self.file_path = file_path
        self.in_channels = np.array(params.in_channels)
        
        self.means = np.load(params.global_means_path)[:, self.in_channels]
        self.stds = np.load(params.global_stds_path)[:, self.in_channels]
        self.means = self.means[np.newaxis, :, np.newaxis, np.newaxis]
        self.stds = self.stds[np.newaxis, :, np.newaxis, np.newaxis]

        self._file = h5py.File(self.file_path, 'r')
        self.data_handle = self._file['fields'] 
        
        self.start_offset = 0  
        self.stride = 1       
        
        total_raw_samples = self.data_handle.shape[0]
        self.n_samples = (total_raw_samples - self.start_offset + self.stride - 1) // self.stride


    def __len__(self):
        return self.n_samples

    def _process_data(self, data):
        data = np.nan_to_num(data, nan=0.0)
        if self.params.normalize:
            data = (data - self.means) / self.stds
        return torch.as_tensor(data, dtype=torch.float32)

    def __getitem__(self, idx):
        """
        idx:  (0, 1, 2...)
        actual_idx:  (2, 6, 10...)
        """
        actual_idx = self.start_offset + (idx * self.stride)
        
        data = self.data_handle[actual_idx : actual_idx+1, self.in_channels, :120, :240]
        processed_data = self._process_data(data)
        return processed_data.squeeze(0)

    def get_full_data(self):
        all_data = self.data_handle[self.start_offset : : self.stride, self.in_channels, :120, :240]
        processed_full_data = self._process_data(all_data)
        return processed_full_data.squeeze(0)

    def close(self):
        self._file.close()


test_file = './data/Thphoon/2023.h5'
params = DataLoaderParams()
test_dataset = Get_Test_Dataset(params, test_file)
full_tensor = test_dataset.get_full_data()
true_labels_tensor = full_tensor.squeeze(0).squeeze(0)
print(true_labels_tensor.shape)

solver_kwargs = {
    "sigma_min": 0.02,
    "sigma_max": 88.0
}

index = date_to_index(month=7, day=16, hour=0, year=2023)
inputs = true_labels_tensor[index:index+1]
inputs = inputs.to(device)
n_samples, num_variables, dx, dy = inputs.shape

sampler_fn = DiffusionSampler(model)

num_steps = args.num_steps
n_ens = args.num_ensemble
n_iter = args.n_iter
n_direct = 1
n_times = n_direct * n_iter

with torch.no_grad():
    condition = inputs.repeat_interleave(n_ens, dim=0)
    latent_shape = (n_samples * n_ens, num_variables, dx, dy)
    predicted_combined = torch.zeros((n_samples, n_ens, n_times, num_variables, dx, dy), device=device)
    for i in tqdm(range(n_iter)):
        B, C, H, W = latent_shape
        latents = noise = torch.randn((B, C, H, W), device=device)

        if args.selected_precond == 'EDM':
            predicted = sampler_fn.edm_sampler(latents=latents, condition=condition, denoise_dtype=torch.float32, num_steps=num_steps, sigma_min=0.02, sigma_max=88.0)
        elif args.selected_precond == 'FM':
            predicted = fm_euler_sampler(model, latents, condition, num_steps=num_steps)
        elif args.selected_precond == 'Trig':
            predicted = sampler_fn.dpm_solver_2s(latents=latents, condition=condition, denoise_dtype=torch.float32, num_steps=num_steps, sigma_min=0.02, sigma_max=88.0)
        elif args.selected_precond == 'SCM':
            predicted = sampler_fn.scm_solver(latents=latents, condition=condition, denoise_dtype=torch.float32, num_steps=num_steps, sigma_min=0.02, sigma_max=88.0)
        elif args.selected_precond == 'MeanFlow':
            predicted = sampler_fn.meanflow_sampler(latents=latents, condition=condition, denoise_dtype=torch.float32, num_steps=num_steps)
        print(predicted.shape)

        predicted_combined[:, :, i*n_direct:(i+1)*n_direct] = predicted.view(n_samples, n_ens, n_direct, num_variables, dx, dy)
        condition = predicted.view(-1, num_variables, dx, dy)

true = true_labels_tensor[index+1:index+n_direct*n_iter+1]
print(true.shape)
print(predicted_combined.shape)
predicted = predicted_combined.mean(dim=1).squeeze(0)
print(predicted.shape)

true_np = true.detach().cpu().numpy()
predicted_np = predicted_combined.detach().cpu().numpy().squeeze(0)

print(true_np.shape) 
print(predicted_np.shape) 

np.savez(f'./results/results_{args.selected_model}_{args.selected_precond}_{args.num_ensemble}ensemble_{n_iter}day_{num_steps}step_Talim_2023.npz', true=true_np, predicted=predicted_np)