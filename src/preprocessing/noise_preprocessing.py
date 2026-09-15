from torchvision.transforms import v2
from src.utils import randomized_pass
from src.preprocessing.noises import add_blur, add_poisson_gaussian_noise, add_awgn, add_stripe_and_impulse

def satellite_degradation_transform(
    noise_settings: dict,
    blur_p: float = 0.5,
    poisson_gaussian_p: float = 0.8,
    push_broom_p: float = 0.2,    
) -> v2.Compose:
    steps = []
    if randomized_pass(blur_p):
        steps.append(v2.Lambda(lambda x: add_blur(x, **noise_settings["blur"])))
                     
    if randomized_pass(poisson_gaussian_p):
        steps.append(v2.Lambda(lambda x: add_poisson_gaussian_noise(x, **noise_settings["poisson_gaussian"])))
    else:
        steps.append(v2.Lambda(lambda x: add_awgn(x, **noise_settings["awgn"])))
                     
    if randomized_pass(push_broom_p):
        steps.append(v2.Lambda(lambda x: add_stripe_and_impulse(x, **noise_settings["stripe_and_pulse"])))

    return v2.Compose(steps)