import torch
import torch.nn as nn
from . import utils
import torch.nn.functional as F
import math
from collections.abc import Iterable
from itertools import repeat

from diffusion.ddpm import Unet


@utils.register_model(name='speed_ddpm_colored_mnist')
class SpeedDDPM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.target_model = Unet()
        for param in self.target_model.parameters():
            param.requires_grad = False
        self.target_model.eval()
        self.phinet = Unet()
        if config.independent_log_gamma == 'use':
            if config.image_gamma=='use':
                log_scaled_gamma = nn.Parameter(torch.zeros((config.n_discrete_steps-1, config.image_channels, config.image_size, config.image_size)), requires_grad = True)
            else:
                log_scaled_gamma = nn.Parameter(torch.zeros((config.n_discrete_steps-1)), requires_grad = True)
        else:
            if config.image_gamma=='use':
                log_scaled_gamma = nn.Parameter(torch.zeros((config.image_channels, config.image_size, config.image_size)), requires_grad = True)
            else:                
                log_scaled_gamma = nn.Parameter(torch.zeros((1)), requires_grad = True)
        self.phinet.register_parameter('log_scaled_gamma', log_scaled_gamma)
        self.fnet = Unet()
    
    def reparameterize(self, x_t_plus_1, epsilon, sigma_t, sigma_t_plus_1, gamma_index=None):
        if self.config.independent_log_gamma == 'use' and gamma_index is not None:
            log_scaled_gamma = self.phinet.log_scaled_gamma.index_select(0, gamma_index)            
        else:
            if self.config.image_gamma=='use':
                log_scaled_gamma = self.phinet.log_scaled_gamma.unsqueeze(0)
            else:
                log_scaled_gamma = self.phinet.log_scaled_gamma

        # here, sigma_t_plus_1 = (1 - alpha_bar).sqrt()
        # here, sigma_t = (1 - alpha_bar_pre).sqrt()
        x0_t_p1 = (x_t_plus_1 - epsilon * sigma_t_plus_1) / (1-sigma_t_plus_1**2).sqrt()
        eta = self.config.eta 
        c1 = ( eta*((1 - (1-sigma_t_plus_1**2) / (1-sigma_t**2)) * sigma_t**2 / sigma_t_plus_1**2).sqrt())
        c2 = (sigma_t**2 - c1 ** 2).sqrt()
        x_t_mean = (1 - sigma_t**2).sqrt() * x0_t_p1 + c2 * epsilon 
        
        
        if self.config.image_gamma=='dis' and self.config.independent_log_gamma == 'use':
            sigma_t = sigma_t.view(x_t_mean.shape[0])
            c1 = c1.view(x_t_mean.shape[0])
        gamma = torch.exp(log_scaled_gamma) * c1 / sigma_t 
        std = torch.exp(log_scaled_gamma) * c1
        if self.config.image_gamma=='dis' and self.config.independent_log_gamma == 'use':
            std = std[:,None,None,None]
            gamma = gamma[:,None,None,None]
        
        if self.phinet.training:
            eps = torch.randn_like(x_t_plus_1, device=x_t_plus_1.device)
        else:
            non_zeros = gamma_index.nonzero()
            eps = torch.zeros_like(x_t_plus_1, device=x_t_plus_1.device)
            eps_rand = torch.randn_like(x_t_plus_1, device=x_t_plus_1.device)
            eps[non_zeros,...] = eps[non_zeros,...] + eps_rand[non_zeros,...]
 
        x_t_sample = x_t_mean + std * eps
        return x_t_sample, (eps, gamma)
    
    def forward_phinet(self, x_t_plus_1, time_cond, gamma_index=None, sigma_t=None, sigma_t_plus_1=None):
        epsilon = self.phinet(x_t_plus_1, time_cond)
        
        x_t_sample, eps_div_gamma = self.reparameterize(x_t_plus_1=x_t_plus_1, epsilon=epsilon, sigma_t=sigma_t, 
                                                        gamma_index=gamma_index,
                                                        sigma_t_plus_1=sigma_t_plus_1)
        
        return x_t_sample, eps_div_gamma

    def forward(self, x_t_plus_1, time_cond, gamma_index=None,sigma_t=None, object_='teacher', sigma_t_plus_1=None):
        #! here time_cond is intergers in [1, N-1], different from former variance.
        if object_ == 'teacher':
            return self.target_model(x_t_plus_1, time_cond) 
        elif object_ == 'fnet':
            return self.fnet(x_t_plus_1, time_cond)  
        else:
            return self.forward_phinet(x_t_plus_1=x_t_plus_1, time_cond=time_cond, sigma_t=sigma_t, 
                                       gamma_index=gamma_index, sigma_t_plus_1=sigma_t_plus_1)
    