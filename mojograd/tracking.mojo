"""Experiment tracking: a local run directory plus optional Weights & Biases.

Every run writes `runs/<name>/config.json` and `runs/<name>/metrics.jsonl`
locally. With W&B enabled the same records go to a W&B run, with
`trainer/step` as the shared x-axis, min/max summaries for validation metrics
and checkpoints logged as versioned `model` artifacts.

The W&B API key comes from `WANDB_API_KEY` or, failing that, from the file
named by `MOJOGRAD_WANDB_KEY_FILE` (default `wandb.key` in the working
directory). The key is placed in the Python process environment only; it is
never logged, written to the run directory or stored in `~/.netrc`.
"""

from std.os import getenv, makedirs
from std.os.path import exists
from std.python import Python, PythonObject


def _strip(text: String) -> String:
    return String(text.strip())


def _api_key() raises -> Optional[String]:
    var key = getenv("WANDB_API_KEY")
    if key:
        return key
    var path = getenv("MOJOGRAD_WANDB_KEY_FILE", "wandb.key")
    if not exists(path):
        return None
    with open(path, "r") as file:
        var text = _strip(file.read())
        if text:
            return text
    return None


def _git_state() raises -> PythonObject:
    """Commit and dirty flag of the working directory, or None outside git."""
    var helpers = Python.evaluate(
        """
import subprocess
def git_state():
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    head = run("rev-parse", "HEAD")
    if head.returncode != 0:
        return None
    dirty = run("status", "--porcelain", "--untracked-files=no").stdout.strip() != ""
    branch = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    return {"commit": head.stdout.strip(), "dirty": dirty, "branch": branch}
""",
        file=True,
    )
    return helpers.git_state()


def timestamp() raises -> String:
    var time = Python.import_module("time")
    return String(py=time.strftime("%Y%m%d-%H%M%S"))


struct RunLogger(Movable):
    """Fan metrics out to the console, a JSONL file and optionally W&B."""

    var name: String
    var run_dir: String
    var wandb_enabled: Bool
    var _json: PythonObject
    var _metrics: PythonObject
    var _wandb: PythonObject
    var _run: PythonObject
    var _finished: Bool

    def __init__(
        out self,
        *,
        project: String,
        name: String,
        config: PythonObject,
        group: String = "",
        job_type: String = "train",
        tags: List[String] = [],
        notes: String = "",
        mode: String = "online",
        root: String = "runs",
    ) raises:
        """Create `root/name`; `mode` is `online`, `offline` or `disabled`."""
        if mode not in ("online", "offline", "disabled"):
            raise Error("wandb mode must be online, offline or disabled")
        self.name = name
        self.run_dir = root + "/" + name
        makedirs(self.run_dir + "/checkpoints", exist_ok=True)
        self._json = Python.import_module("json")
        var builtins = Python.import_module("builtins")
        config["git"] = _git_state()
        var config_file = builtins.open(self.run_dir + "/config.json", "w")
        self._json.dump(config, config_file, indent=2, sort_keys=True)
        config_file.close()
        self._metrics = builtins.open(self.run_dir + "/metrics.jsonl", "a")
        self._wandb = Python.none()
        self._run = Python.none()
        self._finished = False
        self.wandb_enabled = mode != "disabled"
        if not self.wandb_enabled:
            return

        var os = Python.import_module("os")
        if mode == "online":
            var key = _api_key()
            if not key:
                raise Error(
                    "W&B online mode needs WANDB_API_KEY or a wandb.key file;"
                    " use mode='offline' or 'disabled' to run without one"
                )
            os.environ["WANDB_API_KEY"] = key.value()
        os.environ["WANDB_SILENT"] = "true"
        self._wandb = Python.import_module("wandb")
        var py_tags = Python.list()
        for tag in tags:
            py_tags.append(tag)
        self._run = self._wandb.init(
            project=project,
            name=name,
            group=group if group else Python.none(),
            job_type=job_type,
            tags=py_tags,
            notes=notes if notes else Python.none(),
            config=config,
            dir=self.run_dir,
            mode=mode,
            reinit="finish_previous",
        )
        self._run.define_metric("trainer/step")
        self._run.define_metric("*", step_metric="trainer/step")
        self._run.define_metric("val/loss", summary="min")
        self._run.define_metric("val/accuracy", summary="max")
        self._run.define_metric("train/loss", summary="last")

    def url(self) raises -> String:
        if not self.wandb_enabled:
            return ""
        var url = self._run.url
        return String(py=url) if url is not None else ""

    def log(
        mut self, step: Int, metrics: List[Tuple[String, Float64]]
    ) raises:
        var record = Python.dict()
        record["trainer/step"] = step
        for item in metrics:
            record[item[0]] = item[1]
        self._metrics.write(self._json.dumps(record) + "\n")
        self._metrics.flush()
        if self.wandb_enabled:
            self._run.log(record)

    def summary(mut self, key: String, value: Float64) raises:
        if self.wandb_enabled:
            self._run.summary[key] = value

    def log_checkpoint(
        mut self,
        path: String,
        aliases: List[String],
        metadata: PythonObject,
    ) raises:
        """Upload a checkpoint file as a new version of this run's model."""
        if not self.wandb_enabled:
            return
        var artifact = self._wandb.Artifact(
            name=self.name + "-model", type="model", metadata=metadata
        )
        artifact.add_file(path, name="model.safetensors")
        var py_aliases = Python.list()
        for alias in aliases:
            py_aliases.append(alias)
        _ = self._run.log_artifact(artifact, aliases=py_aliases)

    def finish(mut self, exit_code: Int = 0) raises:
        if self._finished:
            return
        self._finished = True
        self._metrics.close()
        if self.wandb_enabled:
            self._run.finish(exit_code=exit_code)
