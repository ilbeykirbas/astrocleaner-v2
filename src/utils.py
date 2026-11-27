import os
import re
import shutil
import json  
import yaml
from pathlib import Path
import random
import torch
import torch.nn as nn
import mlflow
import mlflow.artifacts
from dataclasses import asdict
from executorch.runtime import Runtime
from mlflow.tracking import MlflowClient
from huggingface_hub import hf_hub_download, list_repo_files
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from src.encoder_decoder_models import FlexibleUNet, CustomMobileUNet
from src.config import UNetModelConfig, MobileUNetModelConfig, TrainingConfig, TestConfig, CombinedLossConfig
from src.metrics import CombinedL1SSIMLoss


PROJECT_ROOT = Path(__file__).resolve().parent.parent

class ExecuTorchEvalWrapper(torch.nn.Module):
    def __init__(self, pte_path: str | Path):
        super().__init__()
        path_obj = Path(pte_path)
        self.pte_path = path_obj
        self.runtime = Runtime.get()
        self.program = self.runtime.load_program(path_obj)
        self.model_method = self.program.load_method("forward")
        
    def forward(self, *args, **kwargs):
        inputs = [
            arg.contiguous().cpu() if isinstance(arg, torch.Tensor) else arg 
            for arg in args
        ]
        outputs = self.model_method.execute(inputs) # type: ignore
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

def get_project_path(relative_path: str | Path) -> Path:
    return PROJECT_ROOT / relative_path

def _tuple_constructor(loader, node):
    return tuple(loader.construct_sequence(node))

yaml.SafeLoader.add_constructor('!tuple', _tuple_constructor)

def load_config(file_name: str = "config.yaml") -> dict:
    config_path = get_project_path(file_name)
    if not config_path.is_file():
        raise FileNotFoundError(f"The config file with path {config_path} was not found! " + 
        "Make sure you have created and located the config file in project root.")

    with open(config_path, "r") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}") 

    return config 

def random_value_from_uniform(a: float, b: float) -> float:
    return torch.empty(1).uniform_(a, b).item() 

def str_eq(str1: str, str2: str) -> bool:
    return str1.casefold() == str2.casefold()

def str_in_list(key_str: str, strings: list | tuple | set) -> bool:
    target = key_str.casefold()
    return any(target == s.casefold() for s in strings)

def str_contains(string: str, substr: str) -> bool:
    return substr.casefold() in string.casefold()

def get_number_of_suggested_workers():
    num_gpus = torch.cuda.device_count()
    num_cpu_cores = os.cpu_count() or 1

    suggested_workers = min(4 * max(1, num_gpus), num_cpu_cores)
    return suggested_workers

def get_optimizer(model_params, cfg: TrainingConfig) -> torch.optim.Optimizer:
    optim_type = cfg.optimizer.lower()
    if str_eq(optim_type, "adam"):
        return torch.optim.Adam(model_params, lr=cfg.learning_rate)
    elif str_eq(optim_type, "sgd"):
        return torch.optim.SGD(model_params, lr=cfg.learning_rate, momentum=0.9)
    elif str_eq(optim_type, "adamw"):
        return torch.optim.AdamW(model_params, lr=cfg.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer type: {optim_type}")

def get_criterion(cfg: TrainingConfig, combined_loss_cfg: CombinedLossConfig | None) -> nn.Module:
    criterion_type = cfg.criterion.lower()
    if str_eq(criterion_type, "l1"):
        return nn.L1Loss()
    elif str_eq(criterion_type, "mse"):
        return nn.MSELoss()
    elif str_eq(criterion_type, "l1_ssim"):
        if combined_loss_cfg is None:
            raise ValueError("Loss config is not given for combined loss!")
        return CombinedL1SSIMLoss(**asdict(combined_loss_cfg))
    else: 
        raise ValueError(f"Unsupported criterion type: {criterion_type}")

def get_metrics(cfg: TrainingConfig | TestConfig, ssim_sigma: float | None = None) -> dict[str, nn.Module]:
    metric_dict = {}
    if cfg.metrics:
        for metric in cfg.metrics:
            metric = metric.lower()
            if str_eq(metric, "psnr"):
                metric_dict[metric] = PeakSignalNoiseRatio(data_range=1.0)
            elif str_eq(metric, "ssim"):
                sigma = ssim_sigma if ssim_sigma else 0.5
                metric_dict[metric] = StructuralSimilarityIndexMeasure(data_range=1.0, sigma=sigma)
            elif str_eq(metric, "l1"):
                metric_dict[metric] = nn.L1Loss()
            elif str_eq(metric, "mse"):
                metric_dict[metric] = nn.MSELoss()
            else:
                raise ValueError(f"Unsupported metric type: {metric}")

    return metric_dict

def get_loss_from_filename(filename: str | Path) -> float:
    match = re.search(r"loss-([0-9.]+)\.pt", filename.name if isinstance(filename, Path) else filename)
    return float(match.group(1)) if match else float("inf")

def get_model_tag(model_name: str, hf_repo: str | None = None, model_run_id: str | None = None) -> str:
    if hf_repo:
        return f"hf__{hf_repo.replace('/', '__')}__{model_name}"
    elif model_run_id:
        return f"mlflow__{model_name}__{model_run_id}"    
    return model_name

def _load_pt2(path: Path) -> nn.Module:
    try:
        return torch.export.load(path).module()
    except Exception:
        return torch.load(path, weights_only=False)

def _load_pte(path: Path) -> nn.Module:
    return ExecuTorchEvalWrapper(path)

def build_model(
    model_type_name: str,
    depth: int,
    kernel_size: int,
    start_features: int,
    device: str,
) -> nn.Module:
    if str_eq(model_type_name, "unet"):
        model_cfg = UNetModelConfig(type_name="unet", depth=depth, start_features=start_features, kernel_size=kernel_size)
        return FlexibleUNet(model_cfg).to(device)
    elif str_eq(model_type_name, "mobile_unet"):
        model_cfg = MobileUNetModelConfig(type_name="mobile_unet", depth=depth, start_features=start_features, kernel_size=kernel_size)
        return CustomMobileUNet(model_cfg).to(device)
    raise ValueError(f"Unsupported model type: '{model_type_name}'")

def _apply_checkpoint(model: nn.Module, checkpoint) -> nn.Module:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        model = checkpoint  
    return model

def load_model(
    model_name: str,
    model_dir: str | Path | None = None,
    precision: str = "fp32",  # 'fp32' or 'int8'
    target: str = "deploy",    # 'deploy' (.pte) or 'eval' (.pt2)
    model_type: str | None = None,
    model_version: str = "latest",
    device: str | None = None,
) -> nn.Module:
    config = load_config()

    precision = precision.lower()
    if not str_in_list(precision, ("fp32", "int8")):
        raise ValueError(f"Invalid precision: '{precision}'. Must be 'fp32' or 'int8'.")

    if model_dir is None:
        model_path_obj = get_project_path(config.get("models", {}).get("paths", {}).get("dir_name", "models"))
    else:
        model_path_obj = Path(model_dir)

    base_dir = model_path_obj

    target_dir = base_dir / model_name / precision
    if not target_dir.is_dir():
        candidate_dir = base_dir / f"{model_name}_{precision}"
        if candidate_dir.is_dir():
            target_dir = candidate_dir
        else:
            matching_dirs = [
                d for d in base_dir.iterdir()
                if d.is_dir()
                and d.name.lower().startswith(f"{model_name.lower()}_")
                and precision in d.name.lower()
            ]
            if matching_dirs:
                target_dir = matching_dirs[0]
            else:
                raise FileNotFoundError(
                    f"No directory matching model_name='{model_name}' and precision='{precision}' was found under '{base_dir}'."
                )

    if str_eq(precision, "int8"):
        target = target.lower()

        if str_in_list(target, ("eval", "pt2")):
            pt2_files = list(target_dir.glob("*.pt2"))            
            if not pt2_files:
                raise FileNotFoundError(
                    f"No .pt2 file found in '{target_dir}'. "
                )
            
            selected_pt2 = pt2_files[0]
            print(f"Loading .pt2 model for evaluation: {selected_pt2.name}")
            return _load_pt2(selected_pt2)

        elif str_in_list(target, ("deploy", "pte")):
            pte_files = list(target_dir.glob("*.pte"))
            if not pte_files:
                raise FileNotFoundError(
                    f"No .pte file found in '{target_dir}'. "
                )
            
            selected_pte = pte_files[0]
            print(f"Loading .pte ExecuTorch model for deployment/benchmark: {selected_pte.name}")
            return _load_pte(selected_pte)  # [DEĞİŞTİ] ortak yardımcı fonksiyon
        
        else:
            raise ValueError(f"Invalid target: '{target}'. Expected 'eval' or 'deploy'.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pt_files = list(target_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt checkpoint found in '{target_dir}' for FP32 precision.")

    if str_eq(model_version, "best"):
        best_files = [f for f in pt_files if "best" in f.name]
        candidates = best_files if best_files else pt_files

        selected_file = min(candidates, key=get_loss_from_filename)

    elif str_eq(model_version, "latest"):
        latest_files = [f for f in pt_files if "latest" in f.name]
        if latest_files:
            selected_file = latest_files[0]
        else:
            selected_file = max(pt_files, key=lambda p: p.stat().st_mtime)
    else:
        raise ValueError(f"Invalid model_version: '{model_version}'. Expected 'best' or 'latest'.")

    print(f"Selected FP32 Checkpoint ({model_version}): {selected_file.name}")

    models_params_cfg = config.get("models", {}).get("params", {})
    clean_key = target_dir.parent.name if str_in_list(target_dir.name, ("fp32", "int8")) else target_dir.name
    clean_key = clean_key.replace("_fp32", "").replace("_int8", "")

    matched_config_key = None
    if model_name in models_params_cfg:
        matched_config_key = model_name
    elif clean_key in models_params_cfg:
        matched_config_key = clean_key

    if matched_config_key:
        m_params = models_params_cfg[matched_config_key]
        resolved_type = model_type or m_params.get("type_name")
        depth = m_params.get("depth")
        kernel_size = m_params.get("kernel_size", 3)
        start_features = m_params.get("start_features", 64)
    else:
        folder_str = target_dir.as_posix().lower()
        resolved_type = model_type or ("mobile_unet" if "mobile" in folder_str else "unet")
        depth_match = re.search(r"(?:depth_|d_)(\d+)", folder_str)
        if not depth_match:
            raise ValueError(f"Depth could not be determined for '{model_name}'.")
        depth = int(depth_match.group(1))
        kernel_size = 3
        start_features = 64

    model = build_model(resolved_type, depth, kernel_size, start_features, device)

    checkpoint = torch.load(selected_file, map_location=device, weights_only=True)
    model = _apply_checkpoint(model, checkpoint)

    model.eval()
    return model

def load_model_from_hf(
    repo_id: str,
    model_name: str,
    precision: str = "fp32",
    target: str = "deploy",
    model_version: str = "latest",
    revision: str | None = None,   # reproducibility için commit hash / tag verilebilir
    device: str | None = None,
) -> nn.Module:
    precision = precision.lower()
    if precision not in ("fp32", "int8"):
        raise ValueError(f"Invalid precision: '{precision}'. Must be 'fp32' or 'int8'.")

    repo_files = list_repo_files(repo_id, revision=revision)
    prefix = f"{precision}/"

    if str_eq(precision, "int8"):
        target = target.lower()
        if target in ("eval", "pt2"):
            ext = ".pt2"
        elif target in ("deploy", "pte", "bench"):
            ext = ".pte"
        else:
            raise ValueError(f"Invalid target: '{target}'. Expected 'eval' or 'deploy'.")

        candidates = sorted(f for f in repo_files if f.startswith(prefix) and f.endswith(ext))
        if not candidates:
            raise FileNotFoundError(f"No '{prefix}*{ext}' file found in HF repo '{repo_id}'.")

        local_path = Path(hf_hub_download(repo_id=repo_id, filename=candidates[0], revision=revision))
        print(f"Loaded from HF ({repo_id}): {candidates[0]}")
        return _load_pt2(local_path) if str_eq(ext, ".pt2") else _load_pte(local_path)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pt_files = sorted(f for f in repo_files if f.startswith(prefix) and f.endswith(".pt"))
    if not pt_files:
        raise FileNotFoundError(f"No '{prefix}*.pt' checkpoint found in HF repo '{repo_id}'.")

    if str_eq(model_version, "best"):
        best_files = [f for f in pt_files if "best" in Path(f).name]
        selected_file = min(best_files or pt_files, key=get_loss_from_filename)
    elif str_eq(model_version, "latest"):
        latest_files = [f for f in pt_files if "latest" in Path(f).name]
        selected_file = latest_files[0] if latest_files else pt_files[-1]
    else:
        raise ValueError(f"Invalid model_version: '{model_version}'. Expected 'best' or 'latest'.")

    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="model_config.json", revision=revision))
    with open(cfg_path, "r") as f:
        m_params = json.load(f)
    
    if m_params.get("model_name", "") != model_name:
        raise ValueError(f"Model name in model_config.json {m_params.get("model_name", "")} and given model name {model_name} does not match!")

    model = build_model(
        m_params["type_name"],
        m_params["depth"],
        m_params.get("kernel_size", 3),
        m_params.get("start_features", 64),
        device,
    )

    weights_path = Path(hf_hub_download(repo_id=repo_id, filename=selected_file, revision=revision))
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model = _apply_checkpoint(model, checkpoint)

    print(f"Loaded from HF ({repo_id}): {selected_file}")
    model.eval()
    return model

def resolve_model_source(
    config: dict,
    model_name: str,
    model_source: str,
    hf_repo: str | None = None,
    hf_revision: str | None = None,
    model_run_id: str | None = None
) -> tuple[str | None, str | None, str | None]:
    model_source = model_source.lower()
    if str_eq(model_source, "hf"):
        if hf_repo:
            return hf_repo, hf_revision, None
        elif hf_revision:
            raise ValueError("--hf_revision cannot be used alone; must be given together with --model_from_hf or --hf_repo.")

        entry = config.get("hf_models", {}).get(model_name)
        if not entry or not entry.get("repo_id"):
            raise ValueError(
                f"No record in hf_models (repo_id) was found for '{model_name}' in config.yaml."
                f"Must be entered in config file or given with --hf_repo directly."
            )

        revision = hf_revision or entry.get("revision")
        if not revision:
            print(f"WARNING: Revision is not fixed for '{model_name}'; the latest version (main) will be loaded from HF.")

        return entry["repo_id"], revision, None
    elif str_eq(model_source, "mlflow"):
        if model_run_id:
            return None, None, model_run_id
        
        entry = config.get("mlflow_models", {}).get(model_name)
        if not entry or not entry.get("run_id"):
            raise ValueError(
                f"No record in mlflow_models (run_id) was found for '{model_name}' in config.yaml. "
                f"Must be entered in config file or given with --model_run_id directly."
            )
        
        return None, None, entry["run_id"]
    
    return None, None, None

def load_model_with_info(
    model_info: str,
    model_source: str = "local",
    hf_repo: str | None = None,
    hf_revision: str | None = None,
    model_run_id: str | None = None,
    tracker_params: dict | None = None,
    device: str | None = None
) -> tuple[nn.Module, str]:
    config = load_config()
    info_lower = model_info.lower()
    parts = info_lower.strip().split("-")

    if "int8" in info_lower:
        precision = "int8"
        model_version = "latest"  # default
        
        if len(parts) == 2:
            model_name = parts[0]
            target = "deploy"
        elif len(parts) == 3 and str_eq(parts[1], "int8"):
            model_name = parts[0]
            target = parts[2]
        else:
            raise ValueError(
                f"Invalid INT8 model format '{model_info}'. "
                f"Expected: [model_name]-int8 or [model_name]-int8-[target]"
            )

    elif "fp32" in info_lower:
        if len(parts) != 3 or parts[2].lower() != "fp32":
            raise ValueError(
                f"Invalid FP32 model format '{model_info}'. "
                f"Expected: [model_name]-[model_version]-fp32 (e.g. unet_depth_3-best-fp32)"
            )
        model_name = parts[0]
        model_version = parts[1]
        precision = "fp32"
        target = "deploy"

    else:
        raise ValueError(
            f"Precision could not be inferred from '{model_info}'. "
            f"Must include 'fp32' or 'int8'."
        )

    model_dir_path = config.get("models", {}).get("paths", {}).get("dir_name", "models")
    models_dir = get_project_path(model_dir_path)

    if hf_repo:
        loaded_model = load_model_from_hf(
            repo_id=hf_repo,
            model_name=model_name,
            precision=precision,
            target=target,
            model_version=model_version,
            revision=hf_revision,
            device=device
        )
    elif model_run_id:
        if not tracker_params:
            raise ValueError("Tracker parameters must be provided if using MLflow to load model.")
        loaded_model = load_model_from_mlflow(
            tracking_uri=tracker_params["tracking_uri"],
            experiment_name=tracker_params["project_name"],
            model_run_id=model_run_id,
            model_name=model_name,
            precision=precision,
            target=target,
            model_version=model_version,
            device=device
        )
    else:
        loaded_model = load_model(
            model_dir=models_dir,
            model_name=model_name,
            model_version=model_version,
            precision=precision,
            target=target,
            device=device
        )
    return loaded_model, model_info


def load_model_from_mlflow(
    model_name: str,
    tracking_uri: str = "sqlite:///mlruns.db",
    experiment_name: str = "satellite-imagery-denoising",
    model_run_id: str | None = None,
    precision: str = "fp32",
    target: str = "deploy",
    model_version: str = "latest",  
    device: str | None = None
) -> nn.Module:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experiment '{experiment_name}' was not found!")

    if model_run_id:
        selected_run = client.get_run(model_run_id)
        selected_run_model_name = selected_run.data.params.get("model_name", "")
        
        if selected_run_model_name != model_name:
            raise ValueError(f"Model name of run with given run id ({model_run_id}) and given model name does not match! Expected '{model_name}', got {selected_run_model_name}.")
    else:
        filter_str = f"params.model_name = '{model_name}' AND attributes.status = 'FINISHED'"

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_str,
            max_results=1
        )

        if not runs:
            raise ValueError("No run meeting the specified criteria was found!")

        selected_run = runs[0]

    run_id = selected_run.info.run_id
    params = selected_run.data.params
    selected_run_name = selected_run.info.run_name
    print(f"Selected Run: {selected_run_name} (ID: {run_id[:8]}...)")

    artifacts_models = client.list_artifacts(run_id, path="models")

    if str_eq(precision, "int8"):
        target = target.lower()
        if target in ("eval", "pt2"):
            ext = ".pt2"
        elif target in ("deploy", "pte", "bench"):
            ext = ".pte"
        else:
            raise ValueError(f"Invalid target: '{target}'. Expected 'eval' or 'deploy'.")

        files = [f for f in artifacts_models if f.path.endswith(ext)]
        if not files:
            raise FileNotFoundError(f"No '*{ext}' file found in MLflow with ID '{run_id}'.")

        target_artifact_path = files[0].path

        local_weights_path = Path(mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=target_artifact_path
        ))

        print(f"Loaded from MLflow (ID: {run_id[:8]}...): {target_artifact_path}")
        return _load_pt2(local_weights_path) if str_eq(ext, ".pt2") else _load_pte(local_weights_path)

    model_type = params.get("model_type_name")
    if not model_type:
        if selected_run_name and "unet" in selected_run_name.lower():
            model_type = "unet"
        elif selected_run_name and "mobile-unet" in selected_run_name.lower():
            model_type = "mobile_unet"
        else:
            model_type = "unknown"

    model = build_model(
        model_type_name=model_type,
        depth=int(params.get("model_depth", 4)),
        start_features=int(params.get("model_start_features", 64)),
        kernel_size=int(params.get("model_kernel_size", 3)),
        device=device
    )

    if str_eq(model_version, "best"):
        artifacts_best = client.list_artifacts(run_id, path="best_checkpoints")
        pt_files = [a.path for a in artifacts_best if a.path.endswith(".pt")]

        if not pt_files:
            raise FileNotFoundError(
                f"No .pt file was found in 'best_checkpoints' directory under run {run_id}!"
            )

        target_artifact_path = min(pt_files, key=get_loss_from_filename)

    elif str_eq(model_version, "latest"):
        pt_files = [a.path for a in artifacts_models if a.path.endswith(".pt")]

        if not pt_files:
            raise FileNotFoundError(
                f"No .pt file was found in 'models' directory under run {run_id}!"
            )

        target_artifact_path = pt_files[0] 
    else:
        raise ValueError(
            f"Unsupported type of model version: '{model_version}'. Use 'best' or 'latest'."
        )

    print(f"Selected Checkpoint ({model_version}): {target_artifact_path}")

    local_weights_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=target_artifact_path
    )

    model_weights = torch.load(
        local_weights_path, map_location=device, weights_only=True
    )

    model = _apply_checkpoint(model, model_weights)

    model.eval()
    return model

def fetch_metrics(model_info: str, tracker_type: str, tracker_params: dict, dataset_name: str, model_run_id: str | None = None) -> dict:
    project_name = tracker_params.get("project_name", "")
    if not project_name:
        raise ValueError(f"Project name was not found in the config file for {tracker_type}")
        
    if "int8" in model_info:
        if "deploy" in model_info:
            base_model_name = model_info.replace("deploy", "eval")
        elif "eval" not in model_info:
            base_model_name = f"{model_info}-eval"
        else:
            base_model_name = model_info
    else:
        base_model_name = model_info

    model_tag = get_model_tag(model_name=base_model_name, model_run_id=model_run_id)
    run_name = get_test_tracking_name(model_tag, dataset_name)

    if str_in_list(tracker_type, ("local", "json")):
        from src.experiment_tracking import LocalJSONTracker
        
        dir_name = tracker_params.get("output_dir", "experiments")
        log_dir_path = get_project_path(dir_name / project_name)
        tracking_file_path = log_dir_path / LocalJSONTracker.get_json_fname(run_name)
        
        if not tracking_file_path.exists():
            raise FileNotFoundError(f"The local tracking file was not found for model {model_info}: {tracking_file_path}")

        with open(tracking_file_path, 'r') as file:
            tracking_data = json.load(file)

        if str_eq(tracking_data.get("test_dataset", ""), dataset_name):
            metrics = {k: v for k, v in tracking_data.get("metrics", {}).items() if k.startswith("test_")}
            return metrics
    elif str_eq(tracker_type, "mlflow"):
        tracking_uri = tracker_params.get("tracking_uri", "")

        if not tracking_uri:
            raise ValueError("Tracking URI does not exist under MLflow tracker parameters in config file!")

        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(project_name)

        if not experiment:
            raise ValueError(f"Experiment with name '{project_name}' does not exist!")

        filter_str = f"attributes.run_name = '{run_name}' and attributes.status = 'FINISHED'"

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_str,
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )

        if not runs:
            broad_filter = f"attributes.run_name LIKE '%{model_info}%_test' and attributes.status = 'FINISHED'"
            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=broad_filter,
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
            run_data = runs[0].data if runs else None
        else:
            run_data = runs[0].data
        
        if run_data:
            if run_data.params.get("model_run_id", "") == model_run_id and str_eq(run_data.params.get("test_dataset", ""), dataset_name):
                metrics = {k: v for k, v in run_data.metrics.items() if k.startswith("test_")}
                return metrics
    else:
        raise ValueError(f"Unsupported tracker type: '{tracker_type}'")
    
    print(f"No test run was found for {model_info} on {dataset_name} dataset. Skipping metrics.")
    return {}

def format_display_name(model_info: str) -> str:
    precision = "INT8" if str_contains(model_info, "int8") else "FP32"
    name_parts = model_info.split("-")
    base_name = name_parts[0]
    model_version = name_parts[1] if str_eq(precision, "FP32") else None
    words = base_name.split("_")
    
    formatted_words = [
        "U-Net" if str_eq(w, "unet")
        else ("AstroCleaner" if str_eq(w, "astrocleaner") else w.capitalize())
        for w in words
    ]

    if model_version:
        formatted_words.append(model_version.capitalize())

    return f"{' '.join(formatted_words)} ({precision})"

def format_model_name(model_name: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", model_name) 
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
    return s.lower().strip("_")

def get_plot_filename(name: str, path: str | Path, step: int | None = None) -> str:
    return f"{path}/{name}_step_{step}.png" if step else f"{path}/{name}.png"

def get_dataset_name(data_from_kaggle: bool) -> str:
    return "kaggle_benchmark" if data_from_kaggle else "cached_splits"

def is_dir_empty(dir_path: Path | str) -> bool:
    return not any(Path(dir_path).iterdir())

def clear_dir(dir_path: Path | str) -> None:
    directory = Path(dir_path)
    
    for item in directory.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item) 
        else:
            item.unlink()       

def remove_duplicates(args: list) -> list:
    return list(dict.fromkeys(args))

def get_test_tracking_name(model_tag: str, dataset_name: str) -> str:
    return f"{model_tag}_{dataset_name}_test"