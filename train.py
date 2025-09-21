import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

import string
from tqdm import tqdm
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
import multiprocessing as mp

data_path = "/media/ps/4be23142-02e1-4581-90e2-3316bdb6f49c1/captcha/samples"
seed = 21520398+21521591
batch_size = 64
rnn_hidden_size = 256
num_epochs = 100
lr = 0.001
weight_decay = 1e-5 
clip_norm = 5
patience = 10 
k_folds = 4
save_path = "./working/"
cpu_count = mp.cpu_count()

os.makedirs(save_path, exist_ok=True)

image_fns = os.listdir(data_path)
print(len(image_fns))
print(np.unique([len(image_fn.split(".")[0]) for image_fn in image_fns]))

for idx, image_fn in enumerate(image_fns):
    if len(image_fn.split(".")[0]) != 5:
           print(idx, image_fn)

image_fns.remove('samples')
print(len(image_fns))

image_fns_train, image_fns_test = train_test_split(image_fns, random_state=seed)
print(len(image_fns_train), len(image_fns_test))

image_ns = [image_fn.split(".")[0] for image_fn in image_fns]
image_ns = "".join(image_ns)
letters = sorted(list(set(list(image_ns))))
print(len(letters))
print(letters)

vocabulary = ["-"] + letters
print(len(vocabulary))
print(vocabulary)
idx2char = {k:v for k,v in enumerate(vocabulary, start=0)}
print(idx2char)
char2idx = {v:k for k,v in idx2char.items()}
print(char2idx)

class CAPTCHADataset(Dataset):
    
    def __init__(self, data_dir, image_fns):
        self.data_dir = data_dir
        self.image_fns = image_fns
        
    def __len__(self):
        return len(self.image_fns)
    
    def __getitem__(self, index):
        image_fn = self.image_fns[index]
        image_fp = os.path.join(self.data_dir, image_fn)
        image = Image.open(image_fp).convert('RGB')
        image = self.transform(image)
        text = image_fn.split(".")[0]
        return image, text
    
    def transform(self, image):
        
        transform_ops = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        return transform_ops(image)


trainset = CAPTCHADataset(data_path, image_fns_train) 
testset = CAPTCHADataset(data_path, image_fns_test)
train_loader = DataLoader(trainset, batch_size=batch_size, num_workers=cpu_count, shuffle=True)
test_loader = DataLoader(testset, batch_size=batch_size, num_workers=cpu_count, shuffle=False)
print(len(train_loader), len(test_loader))

kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)

for fold, (train_idx, val_idx) in enumerate(kf.split(testset)):
    print("Fold:[{}/{}]    Train Length:{}    Validation Length:{}".format(fold + 1, k_folds, train_idx.shape[0], val_idx.shape[0]))


image_batch, text_batch = next(iter(train_loader))
print(image_batch.size(), text_batch)
num_chars = len(char2idx)
print(num_chars)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
print(resnet)

class CRNN(nn.Module):
    
    def __init__(self, num_chars, rnn_hidden_size=256, dropout=0.1):
        
        super(CRNN, self).__init__()
        self.num_chars = num_chars
        self.rnn_hidden_size = rnn_hidden_size
        self.dropout = dropout
        
        resnet_modules = list(resnet.children())[:-3]
        self.cnn_p1 = nn.Sequential(*resnet_modules)
        
        self.cnn_p2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3,6), stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.linear1 = nn.Linear(1024, rnn_hidden_size)
        
        self.rnn1 = nn.LSTM(input_size=rnn_hidden_size, 
                            hidden_size=rnn_hidden_size,
                            bidirectional=True, 
                            batch_first=True,
                            dropout=dropout if rnn_hidden_size > 1 else 0)
        self.rnn2 = nn.LSTM(input_size=rnn_hidden_size*2, 
                            hidden_size=rnn_hidden_size,
                            bidirectional=True, 
                            batch_first=True,
                            dropout=dropout if rnn_hidden_size > 1 else 0)
        self.linear2 = nn.Linear(self.rnn_hidden_size*2, num_chars+1)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, batch):
        
        batch = self.cnn_p1(batch)
        batch = self.cnn_p2(batch)
        batch = batch.permute(0, 3, 1, 2)

        batch_size = batch.size(0)
        T = batch.size(1)
        batch = batch.view(batch_size, T, -1)
        batch = self.linear1(batch)
        batch = self.dropout_layer(batch)
        batch, _ = self.rnn1(batch)
        batch = self.dropout_layer(batch)
        batch, _ = self.rnn2(batch)
        batch = self.linear2(batch)
        batch = batch.permute(1, 0, 2)
        return batch


def weights_init(m):
    classname = m.__class__.__name__
    if type(m) in [nn.Linear, nn.Conv2d, nn.Conv1d]:
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

crnn = CRNN(num_chars, rnn_hidden_size=rnn_hidden_size)
crnn.apply(weights_init)
crnn = crnn.to(device)

print(crnn)

text_batch_logits = crnn(image_batch.to(device))
print(text_batch)
print(text_batch_logits.shape)

criterion = nn.CTCLoss(blank=0, zero_infinity=True)

def encode_text_batch(text_batch):
    
    text_batch_targets_lens = [len(text) for text in text_batch]
    text_batch_targets_lens = torch.IntTensor(text_batch_targets_lens)
    
    text_batch_concat = "".join(text_batch)
    text_batch_targets = [char2idx[c] for c in text_batch_concat]
    text_batch_targets = torch.IntTensor(text_batch_targets)
    
    return text_batch_targets, text_batch_targets_lens

def compute_loss(text_batch, text_batch_logits):
    
    text_batch_logps = F.log_softmax(text_batch_logits, 2)
    text_batch_logps_lens = torch.full(size=(text_batch_logps.size(1),), 
                                       fill_value=text_batch_logps.size(0), 
                                       dtype=torch.int64).to(device)
    text_batch_targets, text_batch_targets_lens = encode_text_batch(text_batch)
    loss = criterion(text_batch_logps, text_batch_targets, text_batch_logps_lens, text_batch_targets_lens)

    return loss

compute_loss(text_batch, text_batch_logits)

crnn = [CRNN(num_chars, rnn_hidden_size=rnn_hidden_size) for fold in range(k_folds)]
for fold in range(k_folds):
    crnn[fold].apply(weights_init)
    crnn[fold] = crnn[fold].to(device)


optimizer = [optim.Adam(crnn[fold].parameters(), lr=lr, weight_decay=weight_decay) for fold in range(k_folds)]
lr_scheduler = [optim.lr_scheduler.ReduceLROnPlateau(optimizer[fold], 'min', factor=0.5, patience=patience) for fold in range(k_folds)]

epoch_losses = [[] for fold in range(k_folds)]
iteration_losses = [[] for fold in range(k_folds)]
num_updates_epochs = [[] for fold in range(k_folds)]
epoch_val_losses = [[] for fold in range(k_folds)]
fold_val_losses = []
best_model_states = []

for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(testset))):
    train_subset = Subset(testset, train_idx)
    val_subset = Subset(testset, val_idx)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in tqdm(range(1, num_epochs+1)):
        epoch_loss_list = [] 
        num_updates_epoch = 0
        crnn[fold].train()
        for image_batch, text_batch in tqdm(train_loader, leave=False):
            optimizer[fold].zero_grad()
            text_batch_logits = crnn[fold](image_batch.to(device))
            loss = compute_loss(text_batch, text_batch_logits)
            iteration_loss = loss.item()
    
            if np.isnan(iteration_loss) or np.isinf(iteration_loss):
                continue
              
            num_updates_epoch += 1
            iteration_losses[fold].append(iteration_loss)
            epoch_loss_list.append(iteration_loss)
            loss.backward()
            nn.utils.clip_grad_norm_(crnn[fold].parameters(), clip_norm)
            optimizer[fold].step()

        epoch_loss = np.mean(epoch_loss_list)
        epoch_losses[fold].append(epoch_loss)
        num_updates_epochs[fold].append(num_updates_epoch)

        epoch_val_loss_list = [] 
        crnn[fold].eval()
        with torch.no_grad():
            for image_batch, text_batch in tqdm(val_loader, leave=False):
                text_batch_logits = crnn[fold](image_batch.to(device))
                loss = compute_loss(text_batch, text_batch_logits)
                iteration_loss = loss.item()

                if np.isnan(iteration_loss) or np.isinf(iteration_loss):
                    continue
                    
                epoch_val_loss_list.append(iteration_loss)

        epoch_val_loss = np.mean(epoch_val_loss_list)
        epoch_val_losses[fold].append(epoch_val_loss)
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = crnn[fold].state_dict().copy()
        
        current_lr = optimizer[fold].param_groups[0]['lr']
        lr_scheduler[fold].step(epoch_val_loss)
        new_lr = optimizer[fold].param_groups[0]['lr']
        if new_lr < current_lr:
            print(f"Fold:[{fold+1}/{k_folds}] Learning rate reduced from {current_lr} to {new_lr}")
        print("Fold:[{}/{}]    Epoch:[{}/{}]    Loss:{}    Validation Loss:{}    NumUpdates:{}    Current learning rate:{}".format(fold+1, k_folds, epoch, num_epochs, epoch_loss, epoch_val_loss, num_updates_epoch, new_lr))
    
    best_model_states.append(best_model_state)
    fold_val_loss_list = [] 
    crnn[fold].eval()
    with torch.no_grad():
        for image_batch, text_batch in tqdm(val_loader):
            text_batch_logits = crnn[fold](image_batch.to(device))
            loss = compute_loss(text_batch, text_batch_logits)
            iteration_loss = loss.item()

            if np.isnan(iteration_loss) or np.isinf(iteration_loss):
                continue
                
            fold_val_loss_list.append(iteration_loss)

    fold_val_loss = np.mean(fold_val_loss_list)
    fold_val_losses.append(fold_val_loss)
    print("Fold:[{}/{}]    Validation Loss:{}".format(fold+1, k_folds, fold_val_loss))

num_updates_epochs = np.array(num_updates_epochs)
fold_val_losses = np.array(fold_val_losses)
best_fold = np.argmin(fold_val_losses)
best_fold_val_loss = fold_val_losses[best_fold]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

epoch_losses = np.array(epoch_losses)
mean_epoch_losses = epoch_losses.mean(axis=0)
std_epoch_losses = epoch_losses.std(axis=0)
ax1.plot(mean_epoch_losses, label='Train', color='#8b0000')
ax1.fill_between(np.arange(epoch_losses.shape[1]), mean_epoch_losses-std_epoch_losses, mean_epoch_losses+std_epoch_losses, color='#f4cccc', alpha=0.5)

epoch_val_losses = np.array(epoch_val_losses)
mean_epoch_val_losses = epoch_val_losses.mean(axis=0)
std_epoch_val_losses = epoch_val_losses.std(axis=0)
ax1.plot(mean_epoch_val_losses, label='Validation', color='#005f73')
ax1.fill_between(np.arange(epoch_val_losses.shape[1]), mean_epoch_val_losses-std_epoch_val_losses, mean_epoch_val_losses+std_epoch_val_losses, color='#94d2bd', alpha=0.5)

ax1.set_xlabel("Epochs")
ax1.set_ylabel("Loss")
ax1.legend()

iteration_losses = np.array(iteration_losses)
mean_iteration_losses = iteration_losses.mean(axis=0)
std_iteration_losses = iteration_losses.std(axis=0)
ax2.plot(mean_iteration_losses, color='#8b0000')
ax2.fill_between(np.arange(iteration_losses.shape[1]), mean_iteration_losses-std_iteration_losses, mean_iteration_losses+std_iteration_losses, color='#f4cccc', alpha=0.5)
ax2.set_xlabel("Iterations")
ax2.set_ylabel("Loss")

try:
    save_path_with_timestamp = os.path.join(save_path, "training_plots.png")
    plt.savefig(save_path_with_timestamp, dpi=300, bbox_inches='tight')
    print(f"Training plots saved to: {save_path_with_timestamp}")
except Exception as e:
    print(f"Failed to save training plots: {e}")

print("Best Fold:[{}/{}]    Validation Loss:{}".format(best_fold+1, k_folds, best_fold_val_loss))

crnn_best = crnn[best_fold]
crnn_best.load_state_dict(best_model_states[best_fold])

model_save_path = os.path.join(save_path, f"best_model_fold_{best_fold+1}.pth")
torch.save({
    'model_state_dict': best_model_states[best_fold],
    'fold': best_fold,
    'validation_loss': best_fold_val_loss,
    'char2idx': char2idx,
    'idx2char': idx2char
}, model_save_path)
print(f"Best model saved to: {model_save_path}")