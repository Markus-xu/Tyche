import os
import random
import torch
import numpy as np
import torch.nn as nn
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
import torch.utils.data as data
import torch.distributed as dist
from tqdm import tqdm
import logging
import argparse
import datetime
from dataloader_api.dataloader import DataLoaderParams, GetDataset
from models import Tyche
from generating.loss import MeanFlowLoss
from generating.precond import MeanFlowPrecond


def get_args():
    parser = argparse.ArgumentParser("weather_ensemble_forecast")
    parser.add_argument('--selected-model', default='Tyche', type=str, choices=['Tyche'])
    parser.add_argument('--selected-precond', default='MeanFlow', type=str, choices=['MeanFlow'])
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--batch-size', default=1, type=int)
    parser.add_argument('--num-epoch', default=500, type=int)
    parser.add_argument('--train-data-path', default='data/train', help='Directory of training .h5 files')
    parser.add_argument('--valid-data-path', default='data/valid', help='Directory of validation .h5 files')
    parser.add_argument('--mean-path', default='data/mean.npy', type=os.path.abspath, help='Channel means')
    parser.add_argument('--std-path', default='data/std.npy', type=os.path.abspath, help='Channel standard deviations')
    parser.add_argument('--output-dir', default=os.path.dirname(os.path.abspath(__file__)), help='Directory for logs and checkpoints')
    return parser.parse_args()
args = get_args()
print(args)


# Setup logging
BASE_DIR = os.path.abspath(args.output_dir)
os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "checkpoints"), exist_ok=True)
now = datetime.datetime.now()
unique_timestamp = now.strftime('%Y%m%d_%H')
model_name = args.selected_model
precond_name = args.selected_precond
num_epochs = args.num_epoch
backbone = f'{model_name}_{precond_name}_{num_epochs}epoch_{unique_timestamp}'
logging.basicConfig(filename=f'{BASE_DIR}/logs/{backbone}_training_log.log',
                    level=logging.INFO,
                    format='%(asctime)s %(message)s')


# Set a specific seed
seed = 42
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(seed)


# ========================================= dist train ============================================
dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
num_gpus = torch.cuda.device_count()

def reduce_mean(tensor, nprocs):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt


# =========================================== data load ===========================================
data_args = DataLoaderParams()
data_args.global_means_path = args.mean_path
data_args.global_stds_path = args.std_path
train_dataset = GetDataset(data_args, args.train_data_path)
test_dataset = GetDataset(data_args, args.valid_data_path)

train_sampler = data.distributed.DistributedSampler(train_dataset)
train_loader = data.DataLoader(train_dataset,
                                num_workers=0,
                                batch_size=1,
                                sampler=train_sampler)

test_sampler = data.distributed.DistributedSampler(test_dataset)
test_loader = data.DataLoader(test_dataset,
                            num_workers=0,
                            batch_size=1,
                            sampler=test_sampler)

for inputs, targets in iter(train_loader):
    print(inputs.shape, targets.shape)
    break


# ============================================ model load ===========================================
best_model_path = f'{BASE_DIR}/checkpoints/{backbone}_best_model.pth'
net = Tyche(img_resolution=(120, 240), in_channels=69, out_channels=69, window_size=[10, 10], shift_size=[5, 5], patch_size=[2, 2], depth=12, dim=1024, heads=12, flash=True, logvar=False)

model = MeanFlowPrecond(model=net)
loss_fn = MeanFlowLoss()

if local_rank == 0 and os.path.exists(best_model_path):
    logging.info('Loading best model from checkpoint.')
    checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=True)
    consume_prefix_in_state_dict_if_present(checkpoint, 'module.')
    model.load_state_dict(checkpoint)
    del checkpoint


def count_parameters(model):
    """Count total and trainable parameters of the model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

if local_rank == 0:
    total_params, trainable_params = count_parameters(model)
    logging.info("=" * 50)
    logging.info(f"Model selected: {args.selected_model}")
    logging.info(f"Learning Rate: {args.lr}")
    logging.info(f"Total parameters (M):     {total_params/1000000.0:.2f}M")
    logging.info(f"Trainable parameters (M): {trainable_params/1000000.0:.2f}M")
    logging.info("=" * 50)

# The DDP constructor synchronizes the initial model state from rank 0.
model = model.to(device)
model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)


# ============================== criterion and optimizer ===================================
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

# =================================train val and test ======================================
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    train_loss = 0.0
    for inputs, targets in tqdm(train_loader, desc="Training", disable=local_rank != 0):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = loss_fn(model, targets, inputs)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)
    return train_loss / len(train_loader.dataset)

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, targets in tqdm(val_loader, desc="Validation", disable=local_rank != 0):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            loss = loss_fn(model, targets, inputs)
            val_loss += loss.item() * inputs.size(0)
    return val_loss / len(val_loader.dataset)

def test(model, test_loader, criterion, device):
    model.eval()
    test_loss = 0.0
    i = 0
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc="Testing", disable=local_rank != 0):
            i += 1
            print(f"{i} : {inputs.shape}")
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            loss = loss_fn(model, targets, inputs)
            test_loss += loss.item() * inputs.size(0)

    print(test_loss)
    print(len(test_loader.dataset))
    print(i)
    return test_loss / len(test_loader.dataset)

best_val_loss = float('inf')

for epoch in range(num_epochs):
    if local_rank == 0:
        logging.info(f'Epoch {epoch + 1}/{num_epochs}')
    train_loss = train(model, train_loader, criterion, optimizer, device)
    val_loss = validate(model, test_loader, criterion, device)

    if local_rank == 0:
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"New best model saved! Val Loss: {val_loss * num_gpus:.7f}")

        logging.info(f'Train Loss: {train_loss * num_gpus:.7f}, Val Loss: {val_loss * num_gpus:.7f}')

if local_rank == 0:
    try:
        model.load_state_dict(torch.load(best_model_path, map_location='cpu', weights_only=True))
        # Other ranks do not enter this forward pass, so bypass DDP collectives.
        test_loss = test(model.module, test_loader, criterion, device)
        logging.info(f"Testing completed and best model saved. | test_loss:{test_loss * num_gpus:.7f}")
    except Exception as e:
        logging.error(f'Error loading model checkpoint during testing: {e}')

dist.barrier(device_ids=[local_rank])
dist.destroy_process_group()
