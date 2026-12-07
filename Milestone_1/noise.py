import torch
import math

from utils import center

class GeometricNoiseSchedule:
    """
    The noise schedule. sigma(t) starts Strong and becomes much weaker later.
    Still needs to operate in zero CoM because our data and model is.
    The marginal is just sampled gaussian noise.
    The posterior X_t is sampled without an SDE, because its pinned at start X_0 and end X_1 forming a base bridge which has a closed form.
    """
 
    def __init__(self, sigma_min=1e-4, sigma_max=3.0):
        self.smin, self.smax = sigma_min, sigma_max
        self.r = sigma_max / sigma_min
        self.nu1 = sigma_max**2 * (1 - self.r ** -2.0) # accumulated variance
 
    def sigma(self, t):
        t = torch.as_tensor(t)
        return self.smin * self.r ** (1 - t) * math.sqrt(2 * math.log(self.r))
 
    def nu(self, t):
        t = torch.as_tensor(t)
        return self.smax**2 * (-torch.expm1(-2*t*math.log(self.r)))
 
    def sample_marginal(self, t, shape, generator=None, device=None):
        t = torch.as_tensor(t, dtype=torch.float32, device=device).reshape(-1, 1, 1)
        z = center(torch.randn(shape, generator=generator, device=device)) # sampling a gaussian
        return self.nu(t).sqrt() * z
 
    def posterior_params(self, t):
        nu_t = self.nu(t)
        alpha = nu_t / self.nu1
        return alpha, alpha * (self.nu1 - nu_t)
 
    def sample_posterior(self, t, x1):
        alpha, var = self.posterior_params(t.reshape(-1, 1, 1))
        return alpha * x1 + var.clamp_min(0).sqrt() * center(torch.randn_like(x1))
 
    def log_p1(self, x):
        n, d = x.shape[-2:]
        k = (n - 1) * d  # subspace dimension
        return -0.5 * x.pow(2).sum((-2, -1)) / self.nu1 - 0.5 * k * math.log(2 * math.pi * self.nu1) # log p_1^base(x)
 
    def grad_log_p1(self, x):
        return -x / self.nu1
 
