import yaml
from pathlib import Path
import random

__all__ = ["get_project_root", "load_config"]

def get_project_root() -> Path:
    return Path(__file__).parent.parent

# Define a constructor that converts the parsed list into a tuple
def tuple_constructor(loader, node):
    return tuple(loader.construct_sequence(node))

# Register the constructor with the SafeLoader
yaml.SafeLoader.add_constructor('!tuple', tuple_constructor)

def load_config(file_name: str = "config.yaml") -> dict:
    config_path = get_project_root() / file_name
    if not config_path.is_file():
        raise FileNotFoundError(f"The config file with path {config_path} was not found! " + 
        "Make sure you have created and located the config file in project root.")

    with open(config_path, "r") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}") 

    return config 

def randomized_pass(p : float) -> bool:
    if p < 0.0 or p > 1.0:
        raise ValueError(f"Expected probability between 0.0 and 1.0, got {p:.1f}.")
    return random.random() < p