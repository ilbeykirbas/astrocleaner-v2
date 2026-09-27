from abc import ABC, abstractmethod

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
        tracking_uri: str = "sqlite:///mlruns.db",
    ):
        import mlflow

        self.mlflow = mlflow
        self.mlflow.set_tracking_uri(tracking_uri)
        self.mlflow.set_experiment(experiment_name)
        runs = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{run_name}'")

        if not runs.empty:
            existing_run_id = runs.iloc[0]["run_id"]
            self.active_run = self.mlflow.start_run(run_id=existing_run_id)
        else:
            print(f"No existing run found with the name: {run_name}")
            print(f"Creating run with name {run_name}...")
            self.active_run = self.mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict[str, object]) -> None:
        self.mlflow.log_params(params)

    def log_figure(
        self, name: str, path: str, figure: object, step: int | None = None
    ) -> None:
       filename = f"{path}/{name}_step_{step}.png" if step else f"{path}/{name}.png"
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


def get_tracker(tracker_type: str, project_name: str, run_name: str | None = None, **kwargs) -> BaseTracker:
    mapping = {
        "mlflow": lambda: MLflowTracker(project_name, run_name, **kwargs),
        "console": lambda: ConsoleTracker(),
    }
    if tracker_type not in mapping:
        raise ValueError(
            f"Geçersiz logger tipi: {tracker_type}. Seçenekler: {list(mapping.keys())}"
        )
    return mapping[tracker_type]()