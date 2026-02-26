import numpy as np
import torch
import os
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch import autograd
from torch.autograd import Variable

#***********************************************
#Encoder and Discriminator has same architecture
#***********************************************
class Encoder(nn.Module):
    def __init__(self,dim_data, channel=512, out_class=1, is_dis=True):
        super(Encoder, self).__init__()
        self.is_dis = is_dis
        self.channel = channel
        n_class = out_class 
        
        self.fc1 = nn.Linear(dim_data, channel//8)
        self.conv1 = nn.Conv1d(1, channel//8, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv1d(channel//8, channel//4, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(channel//4)
        self.conv3 = nn.Conv1d(channel//4, channel//2, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(channel//2)
        self.conv4 = nn.Conv1d(channel//2, channel, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(channel)
        self.conv5 = nn.Conv1d(channel, n_class, kernel_size=4, stride=1, padding=0)
        
    def forward(self, x, _return_activations=False):
        x = F.leaky_relu(self.fc1(x), negative_slope=0.2)
        x = x.unsqueeze(1)  # Add a dimension to make it (batch_size, 1, dim_data)
        
        h1 = F.leaky_relu(self.conv1(x), negative_slope=0.2)
        h2 = F.leaky_relu(self.bn2(self.conv2(h1)), negative_slope=0.2)
        h3 = F.leaky_relu(self.bn3(self.conv3(h2)), negative_slope=0.2)
        h4 = F.leaky_relu(self.bn4(self.conv4(h3)), negative_slope=0.2)
        h5 = self.conv5(h4)
        output = h5.squeeze()#.squeeze()  # Squeeze the tensor to remove the dimensions of size 1
        
        return output
#-------------------
#>>>>> BiGAN Encoder 
class BiEncoder(nn.Module):
    def __init__(self, img_dim, latent_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(img_dim, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, latent_dim))

    def forward(self, x):
        return self.layers(x)
        
#---------------------------
class Discriminator(nn.Module):
    def __init__(self,dim_data, channel=512, out_class=1, is_dis=True):
        super(Discriminator, self).__init__()
        self.is_dis = is_dis
        self.channel = channel
        n_class = out_class 
        
        self.fc1 = nn.Linear(dim_data, channel//8)
        self.conv1 = nn.Conv1d(1, channel//8, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv1d(channel//8, channel//4, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(channel//4)
        self.conv3 = nn.Conv1d(channel//4, channel//2, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(channel//2)
        self.conv4 = nn.Conv1d(channel//2, channel, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(channel)
        self.conv5 = nn.Conv1d(channel, n_class, kernel_size=4, stride=1, padding=0)
        
    def forward(self, x, _return_activations=False):
        x = F.leaky_relu(self.fc1(x), negative_slope=0.2)
        x = x.unsqueeze(1)  # Add a dimension to make it (batch_size, 1, dim_data)
        
        h1 = F.leaky_relu(self.conv1(x), negative_slope=0.2)
        h2 = F.leaky_relu(self.bn2(self.conv2(h1)), negative_slope=0.2)
        h3 = F.leaky_relu(self.bn3(self.conv3(h2)), negative_slope=0.2)
        h4 = F.leaky_relu(self.bn4(self.conv4(h3)), negative_slope=0.2)
        h5 = self.conv5(h4)
        output = h5.squeeze()#.squeeze()  # Squeeze the tensor to remove the dimensions of size 1
        
        return output
#-------------------
#>>>>> DCGAN Discriminator 
class DCGanDiscriminator(nn.Module):
    #dim_data
    def __init__(self, dim_data, nc=1, ndf=64):
        super().__init__()
        self.fc0 = nn.Linear(dim_data, 64)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2)

        self.fc1 = nn.Linear( 4 * 512, 1)

    def forward(self, input):
        x=self.fc0(input)
        x = F.leaky_relu(self.conv1(x))
        x = F.leaky_relu(self.conv2(x))
        x = F.leaky_relu(self.conv3(x))
        x = F.leaky_relu(self.conv4(x))

        # Flatten
        x = x.view(x.size(0), -1)

        return F.sigmoid(self.fc1(x))
#-------------------------------------------------------------------

class Code_Discriminator(nn.Module):
    def __init__(self, code_size=100,num_units=750):
        super(Code_Discriminator, self).__init__()
        n_class = 1
        self.l1 = nn.Sequential(nn.Linear(code_size, num_units),
                                nn.BatchNorm1d(num_units),
                                nn.LeakyReLU(0.2,inplace=True))
        self.l2 = nn.Sequential(nn.Linear(num_units, num_units),
                                nn.BatchNorm1d(num_units),
                                nn.LeakyReLU(0.2,inplace=True))
        self.l3 = nn.Linear(num_units, 1)
        
    def forward(self, x):
        h1 = self.l1(x)
        h2 = self.l2(h1)
        h3 = self.l3(h2)
        output = h3
            
        return output
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
class Generator(nn.Module):
    def __init__(self, dim_data, noise:int=1, channel:int=64):
        super(Generator, self).__init__()
        _c = channel

        self.relu = nn.ReLU()
        self.noise = noise
        self.tp_conv1 = nn.ConvTranspose1d(noise, _c*8, kernel_size=4, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm1d(_c*8)
        
        self.tp_conv2 = nn.Conv1d(_c*8, _c*4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(_c*4)
        
        self.tp_conv3 = nn.Conv1d(_c*4, _c*2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(_c*2)
        
        self.tp_conv4 = nn.Conv1d(_c*2, _c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm1d(_c)
        
        self.tp_conv5 = nn.Conv1d(_c, 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.fc5 = nn.Linear(_c, dim_data)
        
    def forward(self, noise):

        noise = noise.view(-1,self.noise,1)
        h = self.tp_conv1(noise)
        h = self.relu(self.bn1(h))
        
        h = F.upsample(h,scale_factor = 2)
        h = self.tp_conv2(h)
        h = self.relu(self.bn2(h))
     
        h = F.upsample(h,scale_factor = 2)
        h = self.tp_conv3(h)
        h = self.relu(self.bn3(h))

        h = F.upsample(h,scale_factor = 2)
        h = self.tp_conv4(h)
        h = self.relu(self.bn4(h))

        h = F.upsample(h,scale_factor = 2)
        h = self.tp_conv5(h)
        h=self.fc5(h)

        h = F.sigmoid(h)

        return h
#-------------------
#>>>>> DCGAN Generator 

class DCGanGenerator(nn.Module):
    def __init__(self, dim_data, Latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(Latent_dim, 4 * 512)
        self.conv1 = nn.ConvTranspose1d(
            512, 256, kernel_size=4, stride=2, padding=1, output_padding=0)
        self.conv2 = nn.ConvTranspose1d(
            256, 128, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.ConvTranspose1d(
            128, 64, kernel_size=4, stride=2, padding=1)
        self.conv4 = nn.ConvTranspose1d(
            64, 1, kernel_size=4, stride=2, padding=1)
        self.fc4 = nn.Linear(64, dim_data)

    def forward(self, input):
        x = self.fc1(input)
        x = x.view(x.size(0), 512, 4)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.conv4(x) #torch.tanh(self.conv4(x)) Removing tanh activation function for 1d
        x= self.fc4(x)
        x=F.tanh(x)
        return x

#class Code_Generator(nn.Module):
#    def __init__(self, code_size=100,num_units=750):
#        super(Code_Generator, self).__init__()
#        self.l1 = nn.Sequential(nn.Linear(code_size, num_units),
#                                nn.BatchNorm1d(num_units),
#                                nn.LeakyReLU(0.2,inplace=True))
#        self.l2 = nn.Sequential(nn.Linear(num_units, num_units),
#                                nn.BatchNorm1d(num_units),
#                                nn.LeakyReLU(0.2,inplace=True))
#        self.l3 = nn.Linear(num_units, 1000)
#        
#    def forward(self, x):
#        h1 = self.l1(x)
#        h2 = self.l2(h1)
#        h3 = self.l3(h2)
#        
#        h4 = F.sigmoid(h3)
#        outputt =h4
#            
#        return outputt
    
    
    
#class Code_Generator(nn.Module):
#    def __init__(self, dim_code, SubCode:int=10,num_units=750):
#        super(Code_Generator, self).__init__()
#        self.SubCode=SubCode
#        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=1, padding=2, bias=False)
#        self.bn1 = nn.BatchNorm1d(16)
#        self.relu1 = nn.ReLU(inplace=True)
#        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
#        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=2, bias=False)
#        self.bn2 = nn.BatchNorm1d(32)
#        self.relu2 = nn.ReLU(inplace=True)
#        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
#        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=2, bias=False)
#        self.bn3 = nn.BatchNorm1d(64)
#        self.relu3 = nn.ReLU(inplace=True)
#        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
#        self.fc1 = nn.Linear(64 * 1 * 1, dim_code)
#    
#    def forward(self, x):
#        x = x.view(-1,1,self.SubCode)
#        x = self.conv1(x)
#        x = self.bn1(x)
#        x = self.relu1(x)
#        x = self.pool1(x)
#        x = self.conv2(x)
#        x = self.bn2(x)
#        x = self.relu2(x)
#        x = self.pool2(x)
#        x = self.conv3(x)
#        x = self.bn3(x)
#        x = self.relu3(x)
#        x = self.pool3(x)
#        x = x.view(-1, 64 * 1 * 1)
#        x = self.fc1(x)
#        x=F.sigmoid(x)
#        return x

class Code_Generator(nn.Module):
    def __init__(self, dim_code, SubCode:int=10, num_units=750):
        super(Code_Generator, self).__init__()
        self.SubCode = SubCode
        
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=1, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(16)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=2, bias=False)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Corrected fully connected layer size
        self.fc1 = nn.Linear(64 * 3, dim_code)

    def forward(self, x):
        # Preserve the batch size when reshaping
        batch_size = x.size(0)
        x = x.view(batch_size, 1, self.SubCode)  # (batch_size, 1, SubCode)

        # Convolutional layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)  # (batch_size, 16, 5)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)  # (batch_size, 32, 2)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)  # (batch_size, 64, 1)

        # Flatten the tensor for the fully connected layer
        x = x.view(batch_size, -1)  # Now this will be (batch_size, 64 * 3)

        # Fully connected layer
        x = self.fc1(x)
        x = torch.sigmoid(x)
        
        return x
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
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
    
class T_network(nn.Module):
    def __init__(self, x_dim, z_dim, H=50):
        super().__init__()
        self.layers = CustomSequential(ConcatLayer(), nn.Linear(x_dim + z_dim, H),
                                       nn.ReLU(),
                                       nn.Linear(H, H),
                                       nn.ReLU(),
                                       nn.Linear(H, H),
                                       nn.ReLU(),
                                       nn.Linear(H, 1))

    def forward(self, x, z):
        return self.layers(x, z)
#----End of defining network T

#>>>> Making T-network using Convolutional networks:
class T_network_Conv(nn.Module):
    def __init__(self, z_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5,
                               stride=2, padding=2, bias=False)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5,
                               stride=2, padding=2, bias=False)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5,
                               stride=2, padding=2, bias=False)

        self.fc1 = nn.Linear(8 * 8 * 64, 1)

        self.z_linear1 = nn.Linear(z_dim, 16)
        self.z_linear2 = nn.Linear(z_dim, 32)
        self.z_linear3 = nn.Linear(z_dim, 64)

    def xz_block(self, x, z, x_layer, z_layer):
        x_out = x_layer(x)
        z_map = z_layer(z).unsqueeze(-1).unsqueeze(-1).expand_as(x_out)
        return F.elu(x_out + z_map)

    def forward(self, x, z):
        x = self.xz_block(x, z, self.conv1, self.z_linear1)
        x = self.xz_block(x, z, self.conv2, self.z_linear2)
        x = self.xz_block(x, z, self.conv3, self.z_linear3)

        x = x.view(x.size(0), -1)
        return self.fc1(x)
    
class BiEncoder(nn.Module):
    def __init__(self, img_dim, Latent_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(img_dim, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, 512),
                                    nn.LeakyReLU(),
                                    nn.Linear(512, Latent_dim))

    def forward(self, x):
        return self.layers(x)
    
class LinearGenerator(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.LeakyReLU(),
            nn.BatchNorm1d(500),
            nn.Linear(500, 500),
            nn.LeakyReLU(),
            nn.BatchNorm1d(500),
            nn.Linear(500, output_dim))
            

    def forward(self, x):
        return F.tanh(self.layers(x))    

class LinearDiscriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 1),
            nn.Sigmoid())

        self.input_dim = input_dim

    def forward(self, x):
        if(len(x.shape) != 2):
            x = x.view(x.shape[0], -1)

        return self.layers(x)
    
class BiGANDiscriminator(nn.Module):
    def __init__(self, dim_data, Latent_dim):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(dim_data + Latent_dim, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 400),
            nn.LeakyReLU(),
            nn.Linear(400, 1),
            nn.Sigmoid())

    def forward(self, x, z):
        xz = torch.cat((x, z), dim=1)
        return self.layers(xz)

#------------------------------------
class DCBiGANDiscriminator(nn.Module):
    #dim_data
    def __init__(self, dim_data, Latent_dim, nc=1, ndf=64):
        super().__init__()
        self.fc0 = nn.Linear(dim_data+Latent_dim, 64)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2)

        self.fc1 = nn.Linear( 4 * 512, 1)

    def forward(self, x,z):
        xz = torch.cat((x, z), dim=1)
        y = self.fc0(xz)
        y = y.unsqueeze(1)  # Add a dimension for the channel
        y = F.leaky_relu(self.conv1(y))
        y = F.leaky_relu(self.conv2(y))
        y = F.leaky_relu(self.conv3(y))
        y = F.leaky_relu(self.conv4(y))

        # Flatten
        y = y.view(y.size(0), -1)

        return F.sigmoid(self.fc1(y))
#--------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

class GeneratorCond(nn.Module):
    def __init__(self, noise: int = 100, Numlabels: int = 10, channel: int = 64, img_dim: int = 1024):
        super(GeneratorCond, self).__init__()
        _c = channel
        self.img_dim = img_dim
        self.relu = nn.ReLU()
        self.noise = noise
        self.labels = Numlabels

        # Fully connected layer for labels
        self.fc0 = nn.Linear(Numlabels, 1000)

        # Transposed convolution layers for 1D
        self.tp_conv1 = nn.ConvTranspose1d(noise + 1000, _c * 8, kernel_size=4, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm1d(_c * 8)
        
        self.tp_conv2 = nn.Conv1d(_c * 8, _c * 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(_c * 4)
        
        self.tp_conv3 = nn.Conv1d(_c * 4, _c * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(_c * 2)
        
        self.tp_conv4 = nn.Conv1d(_c * 2, _c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm1d(_c)
        
        self.tp_conv5 = nn.Conv1d(_c, 1, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, noise, labels):
        batch_size = noise.size(0)

        # Process labels through fully connected layer
        y = self.fc0(labels)  # Shape: (batch_size, 1000)
        y = F.relu(y)

        # Concatenate noise and processed labels
        noisey = torch.cat([noise, y], 1)  # Shape: (batch_size, noise + 1000)
        noisey = noisey.view(batch_size, -1, 1)  # Reshape for Conv1d: (batch_size, noise + 1000, 1)

        # First transposed convolution
        h = self.tp_conv1(noisey)  # Shape: (batch_size, _c * 8, 4)
        h = self.relu(self.bn1(h))

        # Upsample and pass through tp_conv2
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 8, 8)
        h = self.tp_conv2(h)  # Shape: (batch_size, _c * 4, 8)
        h = self.relu(self.bn2(h))
        
        # Upsample and pass through tp_conv3
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 4, 16)
        h = self.tp_conv3(h)  # Shape: (batch_size, _c * 2, 16)
        h = self.relu(self.bn3(h))

        # Upsample and pass through tp_conv4
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 2, 32)
        h = self.tp_conv4(h)  # Shape: (batch_size, _c, 32)
        h = self.relu(self.bn4(h))

        # Final upsampling and convolution to match img_dim
        h = F.interpolate(h, size=self.img_dim)  # Shape: (batch_size, _c, img_dim)
        h = self.tp_conv5(h)  # Shape: (batch_size, 1, img_dim)

        # Apply Tanh activation
        #h =torch.sigmoid(h) #F.tanh(h)  # Normalize to range [-1, 1]

        return h
#-----------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelD(nn.Module):
    def __init__(self, Numlabels: int = 10, img_dim: int = 1024):
        super(ModelD, self).__init__()
        self.img_dim = img_dim
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        # Fully connected layers
        self.fc1 = nn.Linear(64 * img_dim + 1000, 1024)
        self.fc2 = nn.Linear(1024, 1)
        self.fc3 = nn.Linear(Numlabels, 1000)

    def forward(self, x, labels):
        batch_size = x.size(0)
        # Convolution and BatchNorm with ReLU activation
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        # Flatten the output from Conv1d for fully connected layer
        x = x.view(batch_size, -1)  # Shape: (batch_size, 64 * img_dim)
        # Process labels through fc3
        y_ = self.fc3(labels)
        y_ = F.relu(y_)
        # Concatenate features
        x = torch.cat([x, y_], 1)  # Shape: (batch_size, 64 * img_dim + 1000)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return torch.sigmoid(x)

#___________________________________________________________________________

class GeneratorCondContCat(nn.Module):
    def __init__(self, discrete_dims, continuous_dim: int = 6, noise: int = 100, Numlabels: int = 2, channel: int = 64):
        super(GeneratorCondContCat, self).__init__()
        _c = channel
        self.continuous_dim = continuous_dim
        self.discrete_dims = discrete_dims
        self.relu = nn.ReLU()
        self.noise = noise
        self.labels = Numlabels

        # Fully connected layer for labels
        self.fc0 = nn.Linear(Numlabels, 1000)

        # Transposed convolution layers for 1D
        self.tp_conv1 = nn.ConvTranspose1d(noise + 1000, _c * 8, kernel_size=4, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm1d(_c * 8)
        
        self.tp_conv2 = nn.Conv1d(_c * 8, _c * 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(_c * 4)
        
        self.tp_conv3 = nn.Conv1d(_c * 4, _c * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(_c * 2)
        
        self.tp_conv4 = nn.Conv1d(_c * 2, _c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm1d(_c)
        
        self.tp_conv5 = nn.Conv1d(_c, 1, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, noise, labels):
        batch_size = noise.size(0)

        # Process labels through fully connected layer
        y = self.fc0(labels)  # Shape: (batch_size, 1000)
        y = F.relu(y)

        # Concatenate noise and processed labels
        noisey = torch.cat([noise, y], 1)  # Shape: (batch_size, noise + 1000)
        noisey = noisey.view(batch_size, -1, 1)  # Reshape for Conv1d: (batch_size, noise + 1000, 1)

        # First transposed convolution
        h = self.tp_conv1(noisey)  # Shape: (batch_size, _c * 8, 4)
        h = self.relu(self.bn1(h))

        # Upsample and pass through tp_conv2
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 8, 8)
        h = self.tp_conv2(h)  # Shape: (batch_size, _c * 4, 8)
        h = self.relu(self.bn2(h))
        
        # Upsample and pass through tp_conv3
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 4, 16)
        h = self.tp_conv3(h)  # Shape: (batch_size, _c * 2, 16)
        h = self.relu(self.bn3(h))

        # Upsample and pass through tp_conv4
        h = F.interpolate(h, scale_factor=2)  # Shape: (batch_size, _c * 2, 32)
        h = self.tp_conv4(h)  # Shape: (batch_size, _c, 32)
        h = self.relu(self.bn4(h))

        # Final upsampling and convolution to match continuous_dim
        h_continuous = F.interpolate(h, size=self.continuous_dim)  # Shape: (batch_size, _c, continuous_dim)
        h_continuous = self.tp_conv5(h_continuous)  # Shape: (batch_size, 1, continuous_dim)
        h_continuous=F.tanh(h_continuous)
        h_continuous_matrix = h_continuous.view(h_continuous.size(0), -1)  # Shape: (batch_size, continuous_dim)


        # Generate multiple outputs with different dimensions and store as a matrix
        output_list = []
        for i, discrete_dim in enumerate(self.discrete_dims):
            h_i = F.interpolate(h, size=discrete_dim)  # Upsample to discrete_dim
            h_i = self.tp_conv5(h_i)  # Apply final convolution
            h_i=F.gumbel_softmax(h_i, tau=0.2, hard=False)  #Create one-hot-like representation
            output_list.append(h_i)  # Append the tensor to the list
            
        # Reshape each h_i in output_list to a matrix with shape (batch_size, discrete_dim)
        output_matrices = [
            h_i.view(h_i.size(0), -1) for h_i in output_list  # Each h_i becomes (batch_size, discrete_dim)
        ]
        
        # Concatenate h_continuous and all h_i along the second dimension (columns)
        x_final = torch.cat([h_continuous_matrix] + output_matrices, dim=1)  # Shape: (batch_size, continuous_dim + sum(discrete_dims))
        x_final = x_final.view(x_final.shape[0], 1, -1)

        # Apply Tanh activation
        #h_continuous =torch.sigmoid(h_continuous) #F.tanh(h_continuous)  # Normalize to range [-1, 1]

        return x_final #h_continuous
#________________________________________________________________________________________________
class Cond_GeneratorTab(nn.Module):
    def __init__(self, continuous_columns, discrete_columns, input_dim: int = 104, Numlabels: int = 2):
        super(Cond_GeneratorTab, self).__init__()
        self._input_dim = input_dim
        self._discrete_columns = discrete_columns
        self._num_continuous_columns = len(continuous_columns)
        self.labels = Numlabels
        self._output_label = input_dim

        # Fully connected layer for labels
        self.fc0 = nn.Linear(self.labels, (self.labels))

        self.lin1 = nn.Linear(self._input_dim+(self.labels), self._input_dim+(self.labels))
        self.lin_numerical = nn.Linear(self._input_dim+(self.labels), self._num_continuous_columns)

        self.lin_cat = nn.ModuleDict()
        for key, value in self._discrete_columns.items():
            self.lin_cat[key] = nn.Linear(self._input_dim+(self.labels), value)

    def forward(self, x, labels):
        # Process labels through fully connected layer
        y = self.fc0(labels)  # Shape: (batch_size, 1000)
        y = F.relu(y)
        # Concatenate noise and processed labels
        x = torch.cat([x, y], 1)  # Shape: (batch_size, noise + 1000)
        
        #x = torch.relu(self.lin1(x))
        x = F.leaky_relu(self.lin1(x))
        x_numerical = F.leaky_relu(self.lin_numerical(x))
        #x_numerical = F.relu(self.lin_numerical(x))
        x_cat = []
        for key in self.lin_cat:
            x_cat.append(F.gumbel_softmax(self.lin_cat[key](x), tau=0.2))
        x_final = torch.cat((x_numerical, *x_cat), 1)
        return x_final

#________________________________________________________________________________
class Critic(nn.Module):
    def __init__(self, Numlabels: int = 2, input_dim: int = 104):
        super(Critic, self).__init__()
        self._input_dim = input_dim
        self.labels = Numlabels
        # self.dense1 = nn.Linear(109, 256)
        self.dense1 = nn.Linear(self._input_dim, self._input_dim)
        self.dense2 = nn.Linear(self._input_dim, self._input_dim)
        # self.dense3 = nn.Linear(256, 1)
        # self.drop = nn.Dropout(p=0.2)
        # self.activation = nn.Sigmoid()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self._input_dim+ (self.labels), 1024)
        self.fc2 = nn.Linear(1024, 1)
        self.fc3 = nn.Linear(Numlabels, (self.labels))

    def forward(self, x,labels):
        x = F.leaky_relu(self.dense1(x))
        # x = self.drop(x)
        # x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense2(x))
        # x = self.drop(x)
        # Process labels through fc3
        y_ = self.fc3(labels)
        #y_ = F.relu(y_)
        y_ = F.leaky_relu(y_)
        # Concatenate features
        x = torch.cat([x, y_], 1)  # Shape: (batch_size, input_dim + 1000)
        x = self.fc1(x)
        x = F.leaky_relu(x)
        x = self.fc2(x)
        return x
