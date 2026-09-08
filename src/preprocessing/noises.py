from torchvision import tv_tensors
import torch
import math
import torch.nn.functional as F

def add_awgn(x: tv_tensors.Image, sigma_range: tuple = (0.01, 0.08)) -> tv_tensors.Image:
    """Additive White Gaussian Noise (Termal / Elektronik gürültü)"""
    # Görüntü bazlı rastgele sigma seçimi
    sigma = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(*sigma_range) if x.dim() == 4 \
        else torch.empty((1, 1, 1), device=x.device).uniform_(*sigma_range)
    
    noise = torch.randn_like(x) * sigma
    out = torch.clamp(x + noise, 0.0, 1.0)
    return tv_tensors.wrap(out, like=x)

def add_poisson_gaussian_noise(
    x: tv_tensors.Image,
    shot_factor_range: tuple = (0.001, 0.02),
    read_noise_range: tuple = (0.005, 0.03)
) -> tv_tensors.Image:
    """Gerçekçi Sensör Gürültüsü: Poisson (Shot) + Gaussian (Read) gürültü karışımı"""
    # Shot gürültüsü katsayısı (alfa) ve Read noise varyansı (sigma_read)
    shape = (x.shape[0], 1, 1, 1) if x.dim() == 4 else (1, 1, 1)
    alpha = torch.empty(shape, device=x.device).uniform_(*shot_factor_range)
    sigma_read = torch.empty(shape, device=x.device).uniform_(*read_noise_range)

    # Yaklaşık Poisson-Gaussian modeli: N(0, alpha * x + sigma_read^2)
    # Poisson dağılımı büyük foton akısında normal dağılıma yakınsar
    variance = torch.clamp(alpha * x + sigma_read ** 2, min=1e-8)
    noise = torch.randn_like(x) * torch.sqrt(variance)
    
    out = torch.clamp(x + noise, 0.0, 1.0)
    return tv_tensors.wrap(out, like=x)

def add_blur(
    x: tv_tensors.Image,
    kernel_size: int = 5,
    blur_type: str = "motion",
    angle_range: tuple = (0, 180)
) -> tv_tensors.Image:
    """Atmosferik türbülans (Gaussian) veya Uydu Titreşimi/Jitter (Linear Motion) bulanıklığı"""
    device, channels = x.device, x.shape[-3]
    
    if blur_type == "gaussian":
        # 2D Gaussian Kernel
        sigma = torch.empty(1, device=device).uniform_(0.5, 1.5).item()
        coords = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        kernel_2d = torch.outer(g, g)
        kernel_2d = kernel_2d / kernel_2d.sum()
        
    elif blur_type == "motion":
        # Çizgisel titreşim/hareket kerneli
        angle = math.radians(torch.empty(1).uniform_(*angle_range).item())
        kernel_2d = torch.zeros((kernel_size, kernel_size), device=device)
        center = (kernel_size - 1) / 2.0
        dx = math.cos(angle)
        dy = math.sin(angle)
        
        for step in range(-kernel_size // 2 + 1, kernel_size // 2 + 1):
            kx = int(round(center + step * dx))
            ky = int(round(center + step * dy))
            if 0 <= kx < kernel_size and 0 <= ky < kernel_size:
                kernel_2d[ky, kx] = 1.0
        
        if kernel_2d.sum() == 0:
            kernel_2d[int(center), int(center)] = 1.0
        else:
            kernel_2d = kernel_2d / kernel_2d.sum()

    # Depthwise convolution için kerneli genişlet: (C, 1, K, K)
    weights = kernel_2d.expand(channels, 1, kernel_size, kernel_size)
    
    # Boyut uyumluluğu kontrolü (Tekil C, H, W geldiyse B=1 eklenir)
    need_squeeze = False
    if x.dim() == 3:
        x = x.unsqueeze(0)
        need_squeeze = True
        
    blurred = F.conv2d(x, weights, padding=kernel_size // 2, groups=channels)
    out = (blurred.squeeze(0) if need_squeeze else blurred).clamp(0.0, 1.0)
    return tv_tensors.wrap(out, like=x)

def add_stripe_and_impulse(
    x: tv_tensors.Image,
    stripe_prob: float = 0.01,
    sp_prob: float = 0.005
) -> tv_tensors.Image:
    """Push-broom sensör çizgi hataları (line-drop) ve Salt & Pepper anomalileri"""
    out = x.clone()
    *_, h, w = out.shape

    # 1. Line-drop / Stripe gürültüsü (Dikey veya yatay dedektör hatası)
    num_stripes = int(w * stripe_prob)
    if num_stripes > 0:
        stripe_cols = torch.randint(0, w, (num_stripes,), device=x.device)
        # Çizgiler ya tamamen siyah (0), beyaz (1) ya da sabit bir ofsettir
        for col in stripe_cols:
            stripe_val = 0.0 if torch.rand(1).item() < 0.5 else 1.0
            out[..., :, col] = stripe_val

    # 2. Salt & Pepper (İmpulse) gürültüsü
    if sp_prob > 0:
        rnd = torch.rand_like(out)
        out[rnd < (sp_prob / 2)] = 0.0
        out[rnd > 1.0 - (sp_prob / 2)] = 1.0

    return tv_tensors.wrap(out, like=x)
