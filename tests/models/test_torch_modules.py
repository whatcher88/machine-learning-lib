"""Optional discovery and reusable neural blocks independent of the fit loop."""

import subprocess
import sys

import pytest

from machine_learning_lib.pipeline.estimators.torch import FTTransformer
from machine_learning_lib.registry import ParameterError, Registry


@pytest.fixture
def torch():
    module = pytest.importorskip("torch")
    with module.random.fork_rng(devices=[]):
        module.random.default_generator.manual_seed(17)
        yield module


def test_torch_discovery_and_parameter_validation_are_lazy():
    code = """
import sys

class NoTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch":
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, NoTorch())
from machine_learning_lib.pipeline.estimators.torch import FTTransformer, TabularMLP
from machine_learning_lib.registry import Registry, RegistryError

registry = Registry()
entries = {entry.name: entry for entry in registry.components("estimator")}
for name, adapter in [("tabular_mlp", TabularMLP), ("ft_transformer", FTTransformer)]:
    entry = entries[name]
    assert entry.symbol is adapter
    assert entry.options["dependency"] == "torch"
    entry.create(embedding_dim=8)
    try:
        registry.lookup("estimator", name)
    except RegistryError as error:
        assert "missing dependency 'torch'" in str(error)
    else:
        raise AssertionError("Selected a neural estimator without Torch")
FTTransformer.validate_parameters("binary", {"embedding_dim": 8, "num_heads": 2})
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-W", "error", "-c", code], check=True)


def test_invalid_transformer_parameters():
    entry = next(e for e in Registry().components("estimator") if e.name == "ft_transformer")
    for key, value in (
        ("depth", 0),
        ("num_heads", 0),
        ("ff_mult", -1),
        ("attention_dropout", 1.0),
        ("activation", "unknown"),
        ("hidden", [4, 0]),
    ):
        with pytest.raises(ParameterError, match=key):
            entry.validate({key: value})
    with pytest.raises(ValueError, match="divisible"):
        FTTransformer.validate_parameters("regression", {"num_heads": 3, "embedding_dim": 8})
    with pytest.raises(ValueError, match="hidden"):
        FTTransformer.validate_parameters("multiclass", {"residual": True})


def test_feature_tokens_have_independent_parameters(torch):
    from machine_learning_lib.pipeline.estimators.torch.modules import (
        CategoricalEmbedding,
        NumericalEmbedding,
    )

    categorical = CategoricalEmbedding([4, 5], embedding_dim=1)
    categorical(torch.tensor([[0, 1]])).sum().backward()
    assert categorical[0].weight.grad.flatten().tolist() == [1, 0, 0, 0]
    assert categorical[1].weight.grad.flatten().tolist() == [0, 1, 0, 0, 0]
    numeric = NumericalEmbedding(2, embedding_dim=1)
    tokens = numeric(torch.tensor([[2.0, -3.0]]))
    assert tokens.shape == (1, 2, 1)
    tokens.sum().backward()
    assert numeric.weight.grad.flatten().tolist() == [2, -3]
    assert numeric.bias.grad.flatten().tolist() == [1, 1]


def test_binary_networks_return_unbounded_logits(torch):
    from machine_learning_lib.pipeline.estimators.torch.networks import (
        FTTransformerNetwork,
        TabularMLPNetwork,
    )

    for network in (TabularMLPNetwork, FTTransformerNetwork):
        model = network(1, [], outputs=1).eval()
        output = [layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)][-1]
        with torch.no_grad():
            output.weight.zero_()
            output.bias.fill_(-2.0)
            torch.testing.assert_close(model(torch.ones(1, 1)), torch.tensor([[-2.0]]))


def test_transformer_tokens_interact_within_rows(torch):
    from machine_learning_lib.pipeline.estimators.torch.networks import FTTransformerNetwork

    model = FTTransformerNetwork(2, [4], outputs=3, embedding_dim=8, num_heads=2).eval()
    numeric = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    categories = torch.tensor([[1], [3]])
    scores = model(numeric, categories)
    assert scores.shape == (2, 3)
    torch.testing.assert_close(scores[:1], model(numeric[:1], categories[:1]))
    scores[0, 0].backward()
    assert model.encoder[0].attention.in_proj_weight.grad.abs().sum() > 0
    assert model.categorical[0].weight.grad[1].abs().sum() > 0
    assert model.categorical[0].weight.grad[3].abs().sum() == 0
