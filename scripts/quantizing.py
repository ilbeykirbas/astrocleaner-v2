import argparse
from pathlib import Path
from posix import device_encoding
import torch
from torch.export import Dim, export
from torch.utils.data import DataLoader

import executorch.extension.pybindings.portable_lib
import executorch.kernels.quantized

from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e.utils import is_per_channel

from src.experiment_tracking import BaseTracker, get_tracker
from src.utils import (
    load_config, 
    load_model_with_info, 
    get_project_path, 
    get_model_tag, 
    resolve_model_source,
    format_model_name
)
from src.dataset import create_dataset


def quantize_model(
    model: torch.nn.Module,
    model_name: str,
    calibration_dataloader: DataLoader,
    model_dir: str | Path,
    tracker: BaseTracker | None = None,
    num_calib_samples: int = 500,
    input_shape: tuple = (32, 3, 64, 64),
    get_ep: bool = False,
) -> None:
    model_path_obj = Path(model_dir) / "int8"
    model_path_obj.mkdir(parents=True, exist_ok=True)

    batch_dim = Dim("batch", min=1, max=max(input_batch_size, calib_batch_size, input_shape[0], 32))
    dynamic_shapes = {"x": {0: batch_dim}}

    example_inputs = (torch.randn(*input_shape),)
    exported_model = export(model, example_inputs, dynamic_shapes=dynamic_shapes)

    quantizer = XNNPACKQuantizer()
    quant_config = get_symmetric_quantization_config(is_per_channel=True)
    quantizer.set_global(quant_config)

    prepared_model = prepare_pt2e(exported_model.module(), quantizer)
    samples_seen = 0
    with torch.no_grad():
        for inputs, _ in calibration_dataloader:
            prepared_model(inputs)
            samples_seen += inputs.shape[0]
            if samples_seen >= num_calib_samples:
                break

    quantized_model = convert_pt2e(prepared_model)
    move_exported_model_to_eval(quantized_model)

    if get_ep:
        quantized_ep_eval = export(quantized_model, example_inputs, dynamic_shapes=dynamic_shapes)
        model_eval_fname = f"{model_name}_xnnpack_int8_eval.pt2"
        quantized_ep_eval_path = model_path_obj / model_eval_fname
        torch.export.save(quantized_ep_eval, quantized_ep_eval_path)

        if tracker:
            tracker.log_artifact(str(quantized_ep_eval_path), artifact_name="models")

        print(f"PT2 eval model saved: {quantized_ep_eval_path}")

    deploy_example_inputs = (torch.randn(1, *input_shape[1:]),)
    exported_quantized_deploy = export(quantized_model, deploy_example_inputs, strict=True)

    edge_program = to_edge_transform_and_lower(exported_quantized_deploy, partitioner=[XnnpackPartitioner()])
    executorch_program = edge_program.to_executorch()

    model_deploy_fname = f"{model_name}_xnnpack_int8.pte"
    model_path = model_path_obj / model_deploy_fname
    with open(model_path, "wb") as f:
        f.write(executorch_program.buffer)

    print(f"Quantized model saved: {model_path}")

    if tracker:
        tracker.log_artifact(str(model_path), artifact_name="models")
        tracker.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_info",
        type=str,
        required=True,
        help="Name of the model that will be quantized. Format: [model_name]-[model_version]"
    )

    parser.add_argument(
        "--data_from_kaggle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to use benchmark denoising dataset from kaggle or from local cached splits."
    )

    parser.add_argument(
        "--get_ep",
        action="store_true",
        help="Whether to get the exported program with dynamic input batch size from the quantized model."
    )

    parser.add_argument(
        "--model_source",
        choices=["mlflow", "local"],
        default=None,
        help="Model source to load model from. Can be 'mlflow' or 'local'."
    )

    parser.add_argument(
        "--model_run_id",
        type=str, 
        default=None,
        help="MLflow train run id to load model from MLflow."
    )

    args = parser.parse_args()
    
    model_info = args.model_info.lower().strip()
    parts = model_info.split("-")

    if len(parts) != 2:
        raise ValueError(f"Invalid model info format: {model_info}. Expected: [model_name]-[model_version]")

    model_name = format_model_name(parts[0])
    
    config = load_config()
    quant_params = config.get("quant_params", {})
    if not quant_params:
        raise ValueError("Quantization parameters was not found in config file!")

    if args.model_source is not None:
        quant_params["model_source"] = args.model_source

    model_source = quant_params.get("model_source", "local")

    _, _, model_run_id = resolve_model_source(
        config=config, model_name=model_name, model_source=model_source, model_run_id=args.model_run_id
    )
 
    model_info += "-fp32"
    
    get_ep = args.get_ep

    device = "cpu"

    models_path_obj = get_project_path(config.get("models", {}).get("paths", {}).get("dir_name", "models"))
    model_dir_path = models_path_obj / model_name

    if args.data_from_kaggle is not None:
        quant_params["data_from_kaggle"] = args.data_from_kaggle

    data_from_kaggle = quant_params.get("data_from_kaggle", True)

    input_spec = quant_params.get("input_spec", {})
    if not input_spec:
        raise ValueError("Input specifications was not found in config file!")

    input_batch_size = input_spec.get("batch_size", 32)
    channel_size = input_spec.get("channel_size", 3)
    height = input_spec.get("height", 64)
    width = input_spec.get("width", 64)

    input_shape = (input_batch_size, channel_size, height, width)

    num_calib_samples = config.get("quant_params", {}).get("calibration", {}).get("num_samples", 500)
    calib_batch_size = config.get("quant_params", {}).get("calibration", {}).get("batch_size", 32)

    dataset = create_dataset(split="train", data_from_kaggle=data_from_kaggle, augment=False)

    calibration_dataloader = DataLoader(
        dataset=dataset,
        batch_size=calib_batch_size,
        shuffle=True
    )

    if model_run_id:
        tracker_params = config.get("tracker_params", {}).get("mlflow", {})
        if not tracker_params:
            raise ValueError("MLflow tracker params are not found for quantizing in config.yaml")
    else:
        tracker_params = None

    model, _ = load_model_with_info(
        model_info=model_info,
        model_run_id=model_run_id,
        tracker_params=tracker_params,
        device=device
    )
    
    if tracker_params:
        tracker = get_tracker(tracker_type="mlflow", run_id=model_run_id, **tracker_params) 
    else: 
        tracker = None

    quantize_model(
        model=model,
        model_name=model_name,
        calibration_dataloader=calibration_dataloader,
        model_dir=model_dir_path,
        num_calib_samples=num_calib_samples,
        input_shape=input_shape,
        get_ep=get_ep,
        tracker=tracker
    )