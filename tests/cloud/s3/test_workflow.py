"""Drive the public front doors and real AWS adapters with offline provider doubles."""

import json
import os
from base64 import b64decode, b64encode
from pathlib import Path

import pytest
from fake_training import Training

import machine_learning_lib as ml
from machine_learning_lib.results import ResultStore

MODEL = "example.baseline"
ACCOUNT = "123456789012"


class Services:
    def __init__(self, client):
        self.storage = client
        self.training = Training()
        self.account = ACCOUNT
        self.versioning = "Enabled"
        self.images = True
        self.region = "us-east-1"
        client.get_bucket_versioning = lambda **k: {"Status": self.versioning}
        client.head_bucket = lambda **k: {"BucketRegion": self.region}

    def client(self, name):
        return {"s3": self.storage, "sagemaker": self.training}.get(name, self)

    def get_caller_identity(self):
        return {"Account": self.account}

    def get_role(self, *, RoleName):
        return {"Role": {"Arn": f"arn:aws:iam::{ACCOUNT}:role/{RoleName}"}}

    def describe_images(self, *, registryId, repositoryName, imageIds):
        assert registryId == ACCOUNT and repositoryName == "example-cpu"
        return {"imageDetails": imageIds if self.images else []}

    def filter_log_events(self, **kwargs):
        return {"events": [{"message": "synthetic event"}]}


@pytest.fixture
def services(client, monkeypatch):
    from machine_learning_lib.backends.cloud import aws

    test = Services(client)

    def session(region):
        assert region == "us-east-1"
        return test

    monkeypatch.setattr(aws, "session", session)
    return test


def cli(capsys, root, *args):
    from machine_learning_lib.cli.commands import main

    code = main([*args, "--project", str(root), "--json"])
    output = capsys.readouterr()
    assert code == 0, output.err
    return json.loads(output.out)


def test_job_and_retry_across_python_and_cli(cloud, services, capsys):
    root, _, _ = cloud
    args = ("submit", MODEL, "--profile", "remote", "--request-id", "joint")
    check = cli(capsys, root, *args, "--dry-run")
    assert check["account_id"] == ACCOUNT
    assert not services.storage.versions and not services.training.creates
    services.training.drop = True
    first = cli(capsys, root, *args)
    project = ml.project(root)
    job = project.submit(MODEL, profile="remote", request_id="joint")
    assert job.run_id == first["run_id"]
    assert job.experiment_id == first["experiment_id"] == check["experiment_id"]
    assert len(services.training.creates) == 1
    resumed = ml.run_handle(job.run_id, project=root)
    assert resumed.provider_job_id == first["provider_job_id"]
    assert resumed.experiment_id == job.experiment_id
    assert cli(capsys, root, "job", "status", job.run_id)["status"] == "InProgress"
    assert cli(capsys, root, "job", "logs", job.run_id)[0]["message"] == "synthetic event"
    assert cli(capsys, root, "job", "cancel", job.run_id)["status"] == "Stopping"
    services.training.jobs[job.job_name]["TrainingJobStatus"] = "Stopped"
    assert cli(capsys, root, "job", "wait", job.run_id)["status"] == "Stopped"
    retry = cli(capsys, root, *args, "--retry-failed")
    assert retry["run_id"] != first["run_id"]
    assert retry["experiment_id"] == first["experiment_id"]
    assert retry["attempt"] == 2 and retry["retry_of"] == first["run_id"]
    assert cli(capsys, root, *args)["run_id"] == retry["run_id"]
    assert cli(capsys, root, *args, "--retry-failed")["run_id"] == retry["run_id"]
    assert len(services.training.creates) == 2
    assert not project.results_path.exists()


def test_preflight_rejects_wrong_account_region_storage_or_digest(cloud, services, monkeypatch):
    root, _, _ = cloud
    plan = ml.validate(MODEL, project=root, profile="remote", request_id="checks")
    from machine_learning_lib.backends.cloud.workflow import preflight

    for key, changed, error in [
        ("account", "456789012345", "account"),
        ("region", "eu-west-1", "region"),
        ("versioning", "Suspended", "versioning"),
        ("images", False, "image"),
    ]:
        with monkeypatch.context() as m:
            m.setattr(services, key, changed)
            with pytest.raises(ValueError, match=error):
                preflight(ml.project(root), plan)
    assert not services.storage.versions and not services.training.creates
    with pytest.raises(ValueError, match="one run ID"):
        ml.sync(project=root, profile="remote", run_id="a", template=MODEL)
    with pytest.raises(ValueError, match="only one source"):
        ml.sync(project=root, profile="remote", run_id="a", from_project=root)
    Path(plan["dataset"]["uri"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        preflight(ml.project(root), plan)


def test_container_entry_point_is_installed():
    from machine_learning_lib.backends.cloud import container

    with pytest.raises(SystemExit):
        container.main(["invalid"])


def test_dry_run_does_not_reconcile_or_reserve(cloud, services, capsys):
    root, _, _ = cloud
    opts = ("submit", MODEL, "--profile", "remote", "--request-id", "original")
    job = cli(capsys, root, *opts)
    services.training.jobs[job["job_name"]]["TrainingJobStatus"] = "Failed"
    writes = len([call for call in services.storage.calls if call[0] == "put"])
    preview = cli(capsys, root, *opts, "--retry-failed", "--dry-run")
    assert preview["attempt"] == 2
    assert len([call for call in services.storage.calls if call[0] == "put"]) == writes
    assert len(services.training.creates) == 1


def restore_objects(client, path):
    for bucket, key, versions in json.loads(path.read_bytes()):
        client.versions[bucket, key] = {
            v: b64decode(data, validate=True) for v, data in versions.items()
        }


def install_image(cloud, tmp_path):
    """Install the consumer as the training image does and point the receipt at it."""
    from hashlib import sha256

    from machine_learning_lib.artifacts import build_wheel
    from machine_learning_lib.runtime import (
        default_cache_dir,
        environment_lock,
        prepare_environment,
    )

    root, _, receipt = cloud
    wheel = build_wheel(root, "example_ml", cache_dir=default_cache_dir() / "wheels")
    lock = environment_lock(wheel)
    python = prepare_environment(lock, wheel)
    receipt["runtime_digest"] = sha256(lock).hexdigest()
    (root / "cpu.json").write_text(json.dumps(receipt))
    image = tmp_path / "image"
    image.mkdir()
    (tmp_path / "wheelhouse").mkdir()
    (tmp_path / "wheelhouse" / wheel.filename).write_bytes(wheel.data)
    (image / "environment.lock").write_bytes(lock)
    (image / "target.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device": "cpu",
                "base_image": "example@" + receipt["base_digest"],
                "wheels": {wheel.filename: wheel.sha256},
                "consumer": {
                    "package": "example_ml",
                    "filename": wheel.filename,
                    "catalog": receipt["catalog"],
                },
            }
        )
    )
    return python, image


def launch(services, python, image, body, script=None):
    """Run one staged job in the installed image and return its objects to the store."""
    import subprocess
    from shutil import copyfile

    copyfile(Path(__file__).with_name("fake_s3.py"), image / "fake_s3.py")
    (image / "versions.json").write_text(
        json.dumps(
            [
                [bucket, key, {v: b64encode(data).decode() for v, data in revisions.items()}]
                for (bucket, key), revisions in services.storage.versions.items()
            ]
        )
    )
    (image / "launch.py").write_text(script or LAUNCH)
    check = subprocess.run(
        [str(python), "-I", "-B", "-W", "error", "launch.py"],
        env={**os.environ, **body["Environment"]},
        cwd=image,
        check=False,
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        restore_objects(services.storage, image / "versions.json")
        body["TrainingJobStatus"] = "Completed"
    return check


def test_container_matches_local_and_recovers_tracking(cloud, services, capsys, tmp_path):
    from shutil import copyfile, copytree

    import pandas as pd
    import yaml

    root, _, _ = cloud
    python, image = install_image(cloud, tmp_path)
    baseline = ml.run(MODEL, project=root)
    # The SDK doubles are supplied by the test runner, outside the retained model runtime.
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_text())
    config["tracking"] = {"provider": "wandb", "entity": "offline", "required": True}
    marker.write_text(yaml.safe_dump(config))
    fresh = copytree(root, tmp_path / "fresh", ignore=lambda *args: [".ml"])
    tracker = Recorder()
    services.training.drop = True
    handle = ml.submit(MODEL, project=root, profile="remote", request_id="proof", tracker=tracker)
    body = services.training.jobs[handle.job_name]
    check = launch(services, python, image, body)
    assert check.returncode == 0, check.stderr
    assert [json.loads(line) for line in check.stdout.splitlines()] == [
        {"run_id": handle.run_id, "tracking": "pending"}
    ] * 2
    # CI hands only the synthetic versioned objects to a fresh runner, never the database.
    if output := os.environ.get("ML_TEST_CLOUD_EXPORT"):
        copyfile(image / "versions.json", output)
    assert handle.completion().template == MODEL
    assert ml.project(root).run_handle(handle.run_id).wait().status == "Completed"
    copied = ml.sync(run_id=handle.run_id, project=root, profile="remote", tracker=tracker)
    assert copied[0]["tracking"]["status"] == "confirmed"
    assert ml.publish(handle.run_id, project=root, tracker=tracker)["status"] == "confirmed"
    restored = ml.run(MODEL, project=root, profile="remote", request_id="proof", tracker=tracker)
    assert restored.run_id == handle.run_id
    assert restored.experiment_id == handle.experiment_id
    assert len(services.training.creates) == 1
    assert len(tracker.records) == 1
    pd.testing.assert_frame_equal(restored.table("predictions"), baseline.table("predictions"))
    assert restored.metrics == pytest.approx(baseline.metrics, abs=1e-12, rel=1e-12)
    # A fresh project can sync by template without a local tracker, then query offline.
    config.pop("tracking")
    (fresh / "mlproject.yaml").write_text(yaml.safe_dump(config))
    result = cli(
        capsys, fresh, "sync", "--profile", "remote", "--template", MODEL, "--task", "train"
    )
    assert result[0]["status"] == "imported", result
    assert (
        ml.project(fresh).sync(profile="remote", run_id=handle.run_id)[0]["status"] == "refreshed"
    )
    assert ml.get_experiment(handle.experiment_id, project=fresh)["run_count"] == 1
    with ml.load(restored.model_uri, project=fresh, isolated=True) as model:
        features = pd.read_parquet(fresh / "data/rows.parquet").set_index("id")[["visits", "price"]]
        assert model.predict(features).keys.equals(features.index)


def test_local_and_cloud_runs_share_a_leaderboard(cloud, services, tmp_path):
    import yaml

    root, _, _ = cloud
    python, image = install_image(cloud, tmp_path)
    template = root / f"templates/{MODEL}.yaml"
    template.write_text(template.read_text() + "leaderboard: {name: shared}\n")
    board = {"name": "shared", "version": 1, "reference": MODEL, "budget": {"backend": "any"}}
    (root / "leaderboards/shared.yaml").write_text(yaml.safe_dump(board))
    ranks = {}
    for task, rank in (("train", 1), ("cross_validation", 3)):
        job = ml.submit(MODEL, task=task, project=root, profile="remote", request_id=task)
        check = launch(services, python, image, services.training.jobs[job.job_name])
        assert check.returncode == 0, check.stderr
        (row,) = ml.sync(run_id=job.run_id, project=root, profile="remote")
        assert row["status"] == "imported", row
        ranks[job.run_id] = (True, rank)
    baseline = next(iter(ranks))
    # The same recipe gives the same score on both backends, so the runs tie.
    ranks[ml.run(MODEL, project=root).run_id] = (True, 1)
    table = ml.leaderboard("shared", project=root)
    assert {e["run_id"]: (e["eligible"], e["rank"]) for e in table["entries"]} == ranks
    assert table["baseline_run_id"] == baseline


def test_recover_on_clean_runner(example_project, services, capsys, monkeypatch, tmp_path):
    """Only the producing job fits. The receiving job starts with empty stores."""
    import pandas as pd
    import yaml

    mirror = os.environ.get("ML_TEST_CLOUD_IMPORT")
    if not mirror:
        pytest.skip("Set ML_TEST_CLOUD_IMPORT to the producing job's synthetic objects")
    monkeypatch.setenv("ML_CACHE_DIR", str(tmp_path / "empty-cache"))
    marker = example_project / "mlproject.yaml"
    config = yaml.safe_load(marker.read_bytes())
    overlay = Path(__file__).parents[2] / "fixtures/sagemaker.yaml"
    config["profiles"].update(yaml.safe_load(overlay.read_bytes())["profiles"])
    marker.write_text(yaml.safe_dump(config))
    project = ml.project(example_project)
    assert not project.results_path.exists()
    restore_objects(services.storage, Path(mirror))
    (row,) = cli(capsys, example_project, "sync", "--profile", "remote", "--template", MODEL)
    assert row["status"] == "imported", row
    run_id = row["run_id"]
    (again,) = project.sync(profile="remote", run_id=run_id)
    assert again["status"] == "refreshed", again
    assert not services.training.creates
    assert all(call[0] != "put" for call in services.storage.calls)

    # Remove the remote objects and verify inspection and inference from DuckDB alone.
    services.storage.versions.clear()
    calls = len(services.storage.calls)
    assert len(ml.list_runs(project=project)) == 1
    report = cli(capsys, example_project, "inspect", run_id)
    assert report["metrics"]["test/units_mae"] == pytest.approx(0.46751955031445863, abs=1e-12)
    result = project.get_run(run_id)
    predictions = result.table("predictions")
    assert list(predictions.index) == ["r11", "r12", "r13", "r14"]
    rows = pd.read_parquet(example_project / "data/rows.parquet").set_index("id")
    with project.load(result.model_uri, isolated=True) as model:
        actual = model.predict(rows.loc[predictions.index, ["visits", "price"]]).fields
        pd.testing.assert_frame_equal(actual, predictions, atol=1e-12, rtol=1e-12)
    assert len(services.storage.calls) == calls


class Recorder:
    def __init__(self):
        self.records = {}
        self.writes = 0

    def lookup(self, project, run_id):
        return self.records.get(run_id)

    def write(self, row):
        self.writes += 1
        self.records[row["run_id"]] = row


LAUNCH = """
import json, runpy
from base64 import b64encode, b64decode
from pathlib import Path
from machine_learning_lib.backends.cloud import container
from machine_learning_lib.backends.cloud.build.installed import training_inputs

client = runpy.run_path("fake_s3.py")["VersionedClient"]()
for bucket,key,versions in json.loads(Path("versions.json").read_bytes()):
    client.versions[bucket,key] = {v:b64decode(data) for v,data in versions.items()}
class Services:
    def client(self, name):
        assert name == "s3"
        return client
class Unavailable:
    def lookup(self, project, run_id):
        raise ConnectionError("offline")
container.aws.session = lambda region: Services()
container.training_inputs = lambda: training_inputs(Path.cwd())
container.WandbTracker = lambda **kwargs: Unavailable()
assert container.main(["train"]) == 0
def no_refit(*args, **kwargs):
    raise AssertionError("training ran twice")
container.execute = no_refit
assert container.main(["train"]) == 0
Path("versions.json").write_text(json.dumps([
    [bucket, key, {v:b64encode(data).decode() for v,data in versions.items()}]
    for (bucket,key),versions in client.versions.items()
]))
"""


def test_tracking_unavailable_before_dispatch(cloud, services):
    import yaml

    root, _, _ = cloud
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_bytes())
    config["tracking"] = {"provider": "wandb", "entity": "offline", "required": True}
    marker.write_text(yaml.safe_dump(config))

    class Offline:
        def lookup(self, project, run_id):
            raise ConnectionError("offline")

    with pytest.raises(ValueError, match="tracking is unavailable"):
        ml.submit(MODEL, project=root, profile="remote", tracker=Offline())
    with pytest.raises(ValueError, match="missing wandb"):
        ml.run(MODEL, project=root, profile="remote")
    assert not services.storage.versions and not services.training.creates


def test_image_needs_wandb_only_to_publish_from_the_job(cloud, services, monkeypatch):
    import sys

    import yaml

    monkeypatch.setitem(sys.modules, "wandb", None)
    root, _, _ = cloud
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_bytes())
    # Without a secret the job cannot publish. The caller does it after sync.
    config["tracking"] = {"provider": "wandb", "entity": "offline"}
    marker.write_text(yaml.safe_dump(config))
    assert ml.submit(MODEL, project=root, profile="remote").run_id
    config["tracking"]["secret_arn"] = f"arn:aws:secretsmanager:us-east-1:{ACCOUNT}:secret:wandb"
    marker.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="missing wandb"):
        ml.submit(MODEL, project=root, profile="remote", request_id="with-secret")


def test_temporary_publication_key(monkeypatch):
    import os

    from machine_learning_lib.backends.cloud.container import _credentials
    from machine_learning_lib.config._schema import Tracking

    secret = f"arn:aws:secretsmanager:us-east-1:{ACCOUNT}:secret:wandb"
    config = Tracking(provider="wandb", secret_arn=secret)

    class Client:
        def client(self, name):
            assert name == "secretsmanager"
            return self

        def get_secret_value(self, *, SecretId):
            assert SecretId == secret
            return {"SecretString": "temporary\n"}

    monkeypatch.setenv("WANDB_API_KEY", "previous")
    with pytest.raises(ConnectionError), _credentials(Client(), config):
        assert os.environ["WANDB_API_KEY"] == "temporary"
        raise ConnectionError("offline")
    assert os.environ["WANDB_API_KEY"] == "previous"


TRACKED = (
    LAUNCH.split("container.aws.session =")[0].replace(
        """        assert name == "s3"
        return client
""",
        """        return client if name == "s3" else self
    def get_secret_value(self, *, SecretId):
        return {"SecretString": "temporary"}
""",
    )
    + """
import os
class Journal:
    events, records = [], {}
    def lookup(self, project, run_id):
        return self.records.get(run_id)
    def start(self, record):
        self.add(record)
    def write(self, record):
        self.add(record)
        self.records[record["run_id"]] = record
    def add(self, record):
        assert os.environ["WANDB_API_KEY"] == "temporary"
        self.events.append(record)
        Path("events.json").write_text(json.dumps(self.events))
tracker = Journal()
container.aws.session = lambda region: Services()
container.training_inputs = lambda: training_inputs(Path.cwd())
container.WandbTracker = lambda **kwargs: tracker
FAILURE
assert container.main(["train"]) == 0
Path("versions.json").write_text(json.dumps([
    [bucket, key, {v:b64encode(data).decode() for v,data in versions.items()}]
    for (bucket,key),versions in client.versions.items()
]))
"""
)
BROKEN = """
from machine_learning_lib.backends.cloud import worker
def broken(*args, **kwargs):
    raise RuntimeError("simulated interruption")
worker.execute_task = broken
"""


@pytest.mark.parametrize("failure", ["", BROKEN])
def test_job_reports_its_own_start_and_end(cloud, services, tmp_path, monkeypatch, failure):
    import yaml

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    root, _, _ = cloud
    python, image = install_image(cloud, tmp_path)
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_text())
    secret = f"arn:aws:secretsmanager:us-east-1:{ACCOUNT}:secret:wandb"
    config["tracking"] = {"provider": "wandb", "entity": "offline", "secret_arn": secret}
    marker.write_text(yaml.safe_dump(config))
    tracker = Recorder()
    job = ml.submit(MODEL, project=root, profile="remote", request_id="live", tracker=tracker)
    body = services.training.jobs[job.job_name]
    check = launch(services, python, image, body, TRACKED.replace("FAILURE", failure))
    events = json.loads((image / "events.json").read_text())
    end = "failed" if failure else "completed"
    assert [(e["run_id"], e["status"]) for e in events] == [
        (job.run_id, "running"),
        (job.run_id, end),
    ], check.stderr
    if failure:
        assert check.returncode and "simulated interruption" in check.stderr
        return
    assert check.returncode == 0, check.stderr
    # The imported copy matches what the job sent, so the sync writes nothing.
    tracker.records[job.run_id] = events[-1]
    (row,) = ml.sync(run_id=job.run_id, project=root, profile="remote", tracker=tracker)
    assert row["tracking"]["status"] == "confirmed" and tracker.writes == 0


def test_submit_warns_when_the_job_cannot_report(cloud, services, caplog):
    import yaml

    root, _, _ = cloud
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_bytes())
    config["tracking"] = {"provider": "wandb", "entity": "offline"}
    marker.write_text(yaml.safe_dump(config))
    ml.submit(MODEL, project=root, profile="remote", tracker=Recorder())
    assert "secret_arn" in caplog.text and "ml sync" in caplog.text


BOARD_URI = "s3://example/board/rows.parquet"
# The answers of the leaderboard for the four test rows. No file of a config has this column.
SOLD = {"r11": 1, "r12": 1, "r13": 0, "r14": 1}


def use_board(root, uri, **changes):
    """Put the example on a leaderboard with blocks that reads uri."""
    import yaml

    for name in ("base", "example.search"):
        path = root / f"templates/{name}.yaml"
        data = yaml.safe_load(path.read_text())
        data.pop("evaluation", None)
        data.get("trainer", {}).pop("strategy", None)
        path.write_text(yaml.safe_dump(data))
    test = "day >= '2026-01-11' and day < '2026-01-15'"
    board = {
        "name": "units",
        "version": 1,
        "reference": MODEL,
        "dataset": {
            "source": {"uri": uri, "test": test},
            "key": ["id"],
            "label": {"definition": "sold", "dtype": "int"},
        },
        "metrics": {"primary": "rmse"},
        "budget": {"backend": "any", "seconds_per_run": 300},
        **changes,
    }
    (root / "leaderboard.yaml").write_text(yaml.safe_dump(board))


def board_frame(root):
    import pandas as pd

    rows = pd.read_parquet(root / "data/rows.parquet")
    return rows.assign(sold=rows["id"].map(SOLD).fillna(0).astype(int))


def test_job_scores_on_the_rows_of_its_leaderboard(cloud, services, tmp_path, monkeypatch):
    from machine_learning_lib.backends import local

    root, _, _ = cloud
    use_board(root, BOARD_URI)
    python, image = install_image(cloud, tmp_path)
    # The copy that planning reads is on this computer only. The job downloads its own.
    planned = tmp_path / "planned.parquet"
    board_frame(root).to_parquet(planned, index=False)
    board_frame(root).to_parquet(image / "board.parquet", index=False)
    monkeypatch.setattr(local, "cached_file", lambda uri, *, cache_dir: planned)
    job = ml.submit(MODEL, project=root, profile="remote", request_id="board")
    planned.unlink()
    body = services.training.jobs[job.job_name]
    download = f"""
def download(uri, *, client, cache_dir):
    assert uri == {BOARD_URI!r}
    return Path("board.parquet").resolve()
container.cached_file = download
"""
    train = 'assert container.main(["train"])'
    script = LAUNCH.replace(train, download + train, 1)
    check = launch(services, python, image, body, script)
    assert check.returncode == 0, check.stderr
    (row,) = ml.sync(project=root, profile="remote", run_id=job.run_id)
    assert row["status"] == "imported", row
    run = ml.get_run(job.run_id, project=root)
    predictions = run.table("predictions")
    errors = predictions["value"] - predictions.index.map(SOLD)
    assert sorted(predictions.index) == sorted(SOLD)
    assert run.metrics == {"test/rmse": pytest.approx((errors**2).mean() ** 0.5)}
    # The leaderboard ranks a run only when it scored the rows and answers that were validated.
    (entry,) = ml.leaderboard("units", project=root)["entries"]
    assert (entry["run_id"], entry["rank"]) == (job.run_id, 1)


def test_a_job_brings_back_the_scores_by_segment(cloud, services, tmp_path):
    from machine_learning_lib.evaluation import segment_definition

    root, _, _ = cloud
    segments = {"busy": "visits >= 4", "quiet": "visits < 4"}
    # The leaderboard reads the rows of the config, which the job has.
    board_frame(root).to_parquet(root / "data/rows.parquet", index=False)
    use_board(root, "data/rows.parquet", segments=segments)
    python, image = install_image(cloud, tmp_path)
    store = ml.project(root).results_path
    for task in ("train", "cross_validation"):
        job = ml.submit(MODEL, task=task, project=root, profile="remote", request_id=task)
        check = launch(services, python, image, services.training.jobs[job.job_name])
        assert check.returncode == 0, check.stderr
        (row,) = ml.sync(run_id=job.run_id, project=root, profile="remote")
        assert row["status"] == "imported", row
        run = ml.get_run(job.run_id, project=root)
        table = run.table("segments").set_index("label")
        assert set(table.index) == {"all", *segments}
        assert table.at["all", "value"] == pytest.approx(run.metrics["test/rmse"])
        saved = ResultStore(store, "example").segment_scores(
            [job.run_id], segment_definition(segments.items())
        )
        found = saved.fillna({"segment": "all"}).set_index("segment")
        assert found["value"].to_dict() == table["value"].to_dict()
        assert found["rows"].to_dict() == table["rows"].to_dict()
    entries = ml.leaderboard("units", project=root)["entries"]
    assert [row["segments"] for row in entries] == ["scored"] * 2


def test_rows_of_a_leaderboard_that_no_job_can_read_are_refused(cloud, services):
    root, _, _ = cloud
    board_frame(root).to_parquet(root / "data/board.parquet", index=False)
    use_board(root, "data/board.parquet")
    with pytest.raises(ValueError, match="from S3, or from the rows of the config"):
        ml.submit(MODEL, project=root, profile="remote")
    assert not services.storage.versions and not services.training.creates
