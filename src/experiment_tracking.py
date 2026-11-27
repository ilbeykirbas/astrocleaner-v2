import json
from abc import ABC, abstractmethod
from pathlib import Path
from src.utils import get_plot_filename, get_project_path

class BaseTracker(ABC):
    @abstractmethod
    def log_params(self, params: dict[str, object]) -> None:
        pass

    @abstractmethod
    def log_metrics(
        self, metrics: dict[str, float], step: int | None = None
    ) -> None:
        pass

    @abstractmethod
    def log_figure(
        self, name: str, path: str, figure: object, step: int | None = None
    ) -> None:
        pass

    @abstractmethod
    def log_artifact(
        self, file_path: str, artifact_name: str | None = None
    ) -> None:
        pass

    @abstractmethod
    def finish(self) -> None:
        pass


class MLflowTracker(BaseTracker):

    def __init__(
        self,
        experiment_name: str,
        run_name: str | None = None,
        run_id: str | None = None,
        tracking_uri: str = "sqlite:///mlruns.db"
    ):
        import mlflow

        self.mlflow = mlflow
        self.mlflow.set_tracking_uri(tracking_uri)
        self.mlflow.set_experiment(experiment_name)

        if run_id:
            print(f"Using existing run {run_id}...")
            self.active_run = self.mlflow.start_run(run_id=run_id)
        elif run_name:
            print(f"Creating run with name {run_name}...")
            self.active_run = self.mlflow.start_run(run_name=run_name)
        else:
            raise ValueError("Run ID or run name must be specified to initialize MLflow tracker.")

    def log_params(self, params: dict[str, object]) -> None:
        self.mlflow.log_params(params)

    def log_figure(
        self, name: str, path: str, figure: object, step: int | None = None
    ) -> None:
        filename = get_plot_filename(name, path, step)
        self.mlflow.log_figure(figure, filename)

    def log_metrics(
        self, metrics: dict[str, float], step: int | None = None
    ) -> None:
        for k, v in metrics.items():
            self.mlflow.log_metric(k, v, step=step)

    def log_artifact(
        self, file_path: str, artifact_name: str | None = None
    ) -> None:
        self.mlflow.log_artifact(file_path, artifact_path=artifact_name)

    def finish(self) -> None:
        self.mlflow.end_run()

class LocalJSONTracker(BaseTracker):
    def __init__(self, run_name: str, project_name: str, output_dir: str | Path = "experiments"):
        self.run_name = run_name
        self.output_dir = get_project_path(output_dir) / project_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.output_dir / self.get_json_fname(run_name)
        
        self.data = {
            "project_name": project_name,
            "run_name": run_name,
            "params": {},
            "metrics": {},
            "artifacts": []
        }

    def log_params(self, params: dict[str, object]) -> None:
        cleaned_params = {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}
        self.data["params"].update(cleaned_params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        for k, v in metrics.items():
            if k not in self.data["metrics"]:
                self.data["metrics"][k] = []
            
            if step is not None:
                self.data["metrics"][k].append({"step": step, "value": v})
            else:
                self.data["metrics"][k] = v

    def log_figure(self, name: str, path: str, figure: object, step: int | None = None) -> None:
        pass        

    def log_artifact(self, file_path: str, artifact_name: str | None = None) -> None:
        self.data["artifacts"].append({
            "artifact_name": artifact_name,
            "file_path": str(file_path)
        })

    @staticmethod
    def get_json_fname(run_name: str) -> Path:
        return Path(f"{run_name}_tracking.json")

    def finish(self) -> None:
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=4, ensure_ascii=False)
        print(f"[TRACKER] Experiment data has been saved as: {self.json_path}")

class ConsoleTracker(BaseTracker):

    def log_params(self, params: dict[str, object]) -> None:
        print(f"[PARAMS] {params}")

    def log_metrics(
        self, metrics: dict[str, float], step: int | None = None
    ) -> None:
        step_str = f"Step {step} | " if step is not None else ""
        metrics_str = ", ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        print(f"[METRICS] {step_str}{metrics_str}")

    def log_figure(
        self, name: str, path: str, figure: object, step: int | None = None
    ) -> None:
        pass

    def log_artifact(
        self, file_path: str, artifact_name: str | None = None
    ) -> None:
        print(f"[ARTIFACT] Saved locally at {file_path}")

    def finish(self) -> None:
        print("[FINISHED] Run completed.")


def get_tracker(tracker_type: str, project_name: str | None = None, run_name: str | None = None, run_id: str | None = None, **kwargs) -> BaseTracker:
    mapping = {
        "mlflow": lambda: MLflowTracker(experiment_name=project_name if project_name is not None else "default", run_name=run_name, run_id=run_id, **kwargs),
        "console": lambda: ConsoleTracker(),
        "json": lambda: LocalJSONTracker(project_name=project_name if project_name is not None else "default", run_name=run_name if run_name is not None else "run", **kwargs),
        "local": lambda: LocalJSONTracker(project_name=project_name if project_name is not None else "default", run_name=run_name if run_name is not None else "run", **kwargs),
    }
    if tracker_type not in mapping:
        raise ValueError(
            f"Invalid logger type: {tracker_type}. Options: {list(mapping.keys())}"
        )
    return mapping[tracker_type]()