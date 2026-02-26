import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable
from tqdm import tqdm
import bdb  # import the bdb module


class ConcatLayer(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return torch.cat((x, y), self.dim)

class CustomSequential(nn.Sequential):
    def forward(self, *input):
        for module in self._modules.values():
            if isinstance(input, tuple):
                input = module(*input)
            else:
                input = module(input)
        return input

class T(nn.Module):
    def __init__(self, x_dim, z_dim):
        super().__init__()
        self.layers = CustomSequential(
            ConcatLayer(), nn.Linear(x_dim + z_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, 1)
        )
    
    def forward(self, x, z):
        return self.layers(x, z)

def compute_MI(x_sample, y_sample, J, N_size, n_epoch=500, KL=True, JS=False):
    dim1 = x_sample.shape[1]  # 4096
    dim2 = y_sample.shape[1]  # 1000
    
    Tmodel = T(dim1, dim2).cuda()
    optimizer = torch.optim.Adam(Tmodel.parameters(), lr=0.0002)
    
    plot_loss = []
    
    for epoch in tqdm(range(n_epoch)):
        x_sample=x_sample.cpu().detach().numpy()
        y_sample=y_sample.cpu().detach().numpy()
        x_sample=Variable(torch.tensor(x_sample,dtype=torch.float32),volatile=True).cuda(device=None, non_blocking=True)
        y_sample=Variable(torch.tensor(y_sample,dtype=torch.float32),volatile=True).cuda(device=None, non_blocking=True)
        
        x_sample_pos = x_sample.reshape(N_size, dim1)
        y_sample_pos = y_sample.reshape(N_size, dim2)
        
        y_sample_pos = y_sample_pos.cpu().detach().numpy()
        y_shuffle = np.random.permutation(y_sample_pos)
        
        y_sample_pos = Variable(torch.from_numpy(y_sample_pos).float().cuda(), requires_grad=True)
        y_shuffle = Variable(torch.from_numpy(y_shuffle).float().cuda(), requires_grad=True)
        
        pred_xy = Tmodel(x_sample_pos, y_sample_pos)
        pred_x_y = Tmodel(x_sample_pos, y_shuffle)
        J_log = torch.log(J.reshape(N_size, 1))
        
        if KL:
            ret = (pred_xy.reshape(1, N_size) * J.reshape(1, N_size)).sum() - torch.logsumexp(J_log + pred_x_y.reshape(N_size, 1), 0)
            loss = -ret
        if JS:
            ret = ((-F.softplus(-pred_xy, beta=1, threshold=20) + np.log(2)).reshape(1, N_size) * J.reshape(1, N_size)).sum() \
                  - ((F.softplus(-pred_x_y, beta=1, threshold=20) - np.log(2) + pred_x_y).reshape(1, N_size) * J.reshape(1, N_size)).sum()
            loss = -ret
        
        plot_loss.append(loss.data.cpu().numpy())
        Tmodel.zero_grad()
        loss.backward()
        optimizer.step()
    
    return plot_loss


def compute_MI_miniBatch(x_sample, y_sample, J, N_size, n_epoch=500, batch_size=64, KL=True, JS=False):
    dim1 = x_sample.shape[1]  # 4096
    dim2 = y_sample.shape[1]  # 1000
    
    Tmodel = T(dim1, dim2).cuda()
    optimizer = torch.optim.Adam(Tmodel.parameters(), lr=0.0002)
    
    plot_loss = []
    num_batches = N_size // batch_size
    
    for epoch in tqdm(range(n_epoch)):
        indices = torch.randperm(N_size).cuda()
        x_sample = x_sample[indices]
        y_sample = y_sample[indices]
        J = J[indices]
        
        for i in range(num_batches):
            start = i * batch_size
            end = start + batch_size
            x_batch = x_sample[start:end]
            y_batch = y_sample[start:end]
            J_batch = J[start:end].detach()  # Detach to avoid unnecessary tracking
            
            y_shuffle = y_batch[torch.randperm(batch_size)]
            
            pred_xy = Tmodel(x_batch, y_batch)
            pred_x_y = Tmodel(x_batch, y_shuffle)
            J_log = torch.log(J_batch.reshape(batch_size, 1)).clone()  # Ensure no in-place ops
            
            if KL:
                ret = (pred_xy.reshape(1, batch_size) * J_batch.reshape(1, batch_size)).sum() - torch.logsumexp(J_log + pred_x_y.reshape(batch_size, 1), 0)
                loss = -ret
            if JS:
                ret = ((-F.softplus(-pred_xy, beta=1, threshold=20) + np.log(2)).reshape(1, batch_size) * J_batch.reshape(1, batch_size)).sum() \
                      - ((F.softplus(-pred_x_y, beta=1, threshold=20) - np.log(2) + pred_x_y).reshape(1, batch_size) * J_batch.reshape(1, batch_size)).sum()
                loss = -ret
            
            plot_loss.append(loss.data.cpu().numpy())
            optimizer.zero_grad()  # Ensure gradients are cleared
            loss.backward(retain_graph=True)  # Retain graph for multiple passes
            optimizer.step()
    
    return plot_loss

def mi_loss(Tmodel,x_sample, y_sample, J,N_size, KL=True, JS=False):
    dim1 = x_sample.shape[1]  # 4096
    dim2 = y_sample.shape[1]  # 1000
        
    plot_loss = []
    
        
    x_sample_pos = x_sample.reshape(N_size, dim1)
    y_sample_pos = y_sample.reshape(N_size, dim2)
    
    y_sample_pos = y_sample_pos.cpu().detach().numpy()
    y_shuffle = np.random.permutation(y_sample_pos)
    
    y_sample_pos = Variable(torch.from_numpy(y_sample_pos).float().cuda(), requires_grad=True)
    y_shuffle = Variable(torch.from_numpy(y_shuffle).float().cuda(), requires_grad=True)
    
    pred_xy = Tmodel(x_sample_pos, y_sample_pos)
    pred_x_y = Tmodel(x_sample_pos, y_shuffle)
    J_log = torch.log(J.reshape(N_size, 1))
    
    if KL:
        ret = (pred_xy.reshape(1, N_size) * J.reshape(1, N_size)).sum() - torch.logsumexp(J_log + pred_x_y.reshape(N_size, 1), 0)
        loss = -ret
    if JS:
        ret = ((-F.softplus(-pred_xy, beta=1, threshold=20) + np.log(2)).reshape(1, N_size) * J.reshape(1, N_size)).sum() \
              - ((F.softplus(-pred_x_y, beta=1, threshold=20) - np.log(2) + pred_x_y).reshape(1, N_size) * J.reshape(1, N_size)).sum()
        loss = -ret

    
    return loss



class MutualInformationEstimator:
    def __init__(self, Tmodel,dim1, dim2, lr=0.0002, n_epoch=500, N_size=256, KL=False, JS=True):
        self.dim1 = dim1
        self.dim2 = dim2
        self.lr = lr
        self.n_epoch = n_epoch
        self.N_size = N_size
        self.KL = KL
        self.JS = JS

        # Initialize model
        self.Tmodel = Tmodel
        self.optimizer = torch.optim.Adam(self.Tmodel.parameters(), lr=lr)
        self.plot_loss = []

    def train(self, x_sample, y_sample, J):
        for epoch in tqdm(range(self.n_epoch)):
            x_sample_pos = x_sample.reshape(self.N_size, self.dim1).cuda()
            y_sample_pos = y_sample.reshape(self.N_size, self.dim2).cuda()

            loss = mi_loss(self.Tmodel,x_sample_pos, y_sample_pos, J, self.N_size, KL=self.KL, JS=self.JS)
            self.plot_loss.append(loss.data.cpu().numpy())  

            #self.optimizer.zero_grad()
            self.Tmodel.zero_grad()
            bdb.set_trace()
            loss.backward(retain_graph=True)
            self.optimizer.step()
    
    def get_loss_curve(self):
        return self.plot_loss
