"""Image handoff from separate CLI invocations, without Docker or ECR."""

import json

from test_images import Ecr, Engine

import machine_learning_lib as ml
from machine_learning_lib.cli.commands import main


def test_build_then_publish_receipt(project, target, wheel, monkeypatch, capsys):
    from machine_learning_lib.backends.cloud import aws, build

    engine = Engine(target, wheel)
    monkeypatch.setattr(build.adapter, "Docker", lambda: engine)
    monkeypatch.setattr(aws, "session", lambda region: Registry())
    path = project.root / "approved.json"
    path.write_text(target.model_dump_json())
    args = ["--project", str(project.root), "--profile", "remote", "--target", str(path), "--json"]
    assert main(["image", "build", *args, "--wheelhouse", str(project.root)]) == 0
    built = json.loads(capsys.readouterr().out)
    assert built["image_id"] and not (project.root / "cpu.json").exists()
    assert main(["image", "push", *args]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == json.loads((project.root / "cpu.json").read_bytes())
    assert len(engine.pushed) == 1
    assert ml.build_image and ml.push_image


class Registry:
    def client(self, name):
        return Ecr() if name == "ecr" else self

    def get_caller_identity(self):
        return {"Account": "123456789012"}
