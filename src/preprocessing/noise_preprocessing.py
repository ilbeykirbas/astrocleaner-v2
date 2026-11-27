from torchvision.transforms import v2
from src.preprocessing.noises import speckle, row_stripe, salt_pepper, poisson, cosmic_ray

def satellite_degradation_transform(
    noise_settings: dict,
    noise_prob: float = 0.80,
    preserve_noise_prob: bool = True,
    salt_pepper_p: float = 0.5,
    speckle_p: float = 0.4,
    row_stripe_p: float = 0.3,
    poisson_p: float = 0.4,
    cosmic_ray_p: float = 0.3
) -> v2.Compose:
    chain_prob = noise_prob
    if preserve_noise_prob:
        p_none = 1.0
        for p in (salt_pepper_p, speckle_p, row_stripe_p, poisson_p, cosmic_ray_p):
            p_none *= 1.0 - p

        if p_none >= 1.0:
            raise ValueError("All of the noise probabilities are set to 0 or lower, noises cannot be applied.")

        chain_prob = noise_prob / (1.0 - p_none)
        if chain_prob > 1.0:
            raise ValueError(
                f"noise_prob cannot be {noise_prob}, it can be at most {1.0 - p_none:.3f}."
            )

    steps = [
        v2.RandomApply([v2.Lambda(lambda x: salt_pepper(x, **noise_settings["salt_pepper"]))], p=salt_pepper_p),
        v2.RandomApply([v2.Lambda(lambda x: speckle(x, **noise_settings["speckle"]))], p=speckle_p),
        v2.RandomApply([v2.Lambda(lambda x: row_stripe(x, **noise_settings["row_stripe"]))], p=row_stripe_p),
        v2.RandomApply([v2.Lambda(lambda x: poisson(x, **noise_settings["poisson"]))], p=poisson_p),
        v2.RandomApply([v2.Lambda(lambda x: cosmic_ray(x))], p=cosmic_ray_p),
    ]

    return v2.Compose([v2.RandomApply(steps, p=chain_prob)])