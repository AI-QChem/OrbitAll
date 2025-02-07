import math

import torch
import torch.nn as nn


class WaveLet(nn.Module):
    """All using random initializations"""

    def __init__(self, in_features, out_features, eps=0.4):
        super(WaveLet, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.frequencies = torch.rand(in_features, out_features) * 8 * math.pi
        self.phases = torch.rand(in_features, out_features) * math.pi * 2
        self.scales = torch.rand(in_features, out_features) * 2  # Lowbound to eps
        self.frequencies = nn.Parameter(
            self.frequencies.unsqueeze(0) / 4, requires_grad=True
        )
        self.phases = nn.Parameter(self.phases.unsqueeze(0) / 4, requires_grad=True)
        self.scales = nn.Parameter(self.scales.unsqueeze(0), requires_grad=True)
        self.eps = eps
        self.basis_func = self.base
        # self.reset_parameters()

    def base(self, x, d):
        """
        x: modulated features
        d: scaled features
        """
        phi = torch.sin(4 * (x * self.frequencies + self.phases)) * torch.exp(
            -(((torch.abs(self.scales) + self.eps) * x) ** 2)
        )
        return phi

    def forward(self, raw_inp):
        size = (*raw_inp.shape[:-1], self.in_features, self.out_features)
        x = raw_inp.unsqueeze(-1).expand(size)
        rbfs = self.basis_func(torch.exp(-x), x)
        return rbfs.view(*size[:-2], size[-1] * size[-2])


class GTO(nn.Module):
    """Even-tempered Gaussian-type wavelet basis functions"""

    def __init__(self, in_features, out_features, eps=0.08, alpha=1.2):
        super(GTO, self).__init__()
        self._eps = eps
        self.in_features = in_features
        self.out_features = out_features
        self.freq = self._eps * torch.pow(
            alpha, torch.arange(self.out_features)
        )  # - self._eps
        self.freq = nn.Parameter(
            self.freq.unsqueeze(0).expand(in_features, -1).clone(),
            requires_grad=True,
        )
        # self.basis_func = self.base

    def basis_func(self, f):
        """
        f: features in the log scale
        """
        freqs = self.freq.abs()  # + self._eps
        phi = torch.exp(-f.pow(2) * freqs) * torch.cos(f * freqs * math.pi)
        return phi

    def forward(self, feat):
        size = (*feat.shape[:-1], self.in_features, self.out_features)
        f = feat.unsqueeze(-1).expand(size)
        rbfs = self.basis_func(f)
        return rbfs.view(*size)


class Chebyshev(nn.Module):
    """Generating Chebshev polynomials from powers"""

    def __init__(self, order):
        super(Chebyshev, self).__init__()
        self.order = order
        self.orders = torch.arange(order + 1, dtype=torch.long)
        self.orders = nn.Parameter(self.orders, requires_grad=False)
        self._init_coefficients()

    def _init_coefficients(self):
        """
        Generating combination coefficients using recursion
        Starting from order 1
        """
        coeff = torch.zeros(self.order + 1, self.order + 1)
        coeff[0, 0] = 1
        coeff[1, 1] = 1
        # expansion coeffs in columns
        for idx in range(2, self.order + 1):
            coeff[1:, idx] = 2 * coeff[:-1, idx - 1]
            coeff[:, idx] -= coeff[:, idx - 2]
        self.cheb_coeff = nn.Parameter(coeff[:, 1:], requires_grad=False)

    def forward(self, x):
        size = (*x.shape, self.order + 1)
        x = x.unsqueeze(-1).expand(size).pow(self.orders)
        out = torch.matmul(x, self.cheb_coeff)
        return out
