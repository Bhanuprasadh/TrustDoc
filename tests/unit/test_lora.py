import torch
from torch import nn

from trustdoc.models.transformers import (
    LoRALinear,
    apply_lora_to_model,
    count_parameter_efficiency,
    merge_all_lora_weights,
)


class TinyAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.classifier = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.query(x) + self.key(x) + self.value(x))
        return self.classifier(h)


def test_lora_injection_and_exact_merge_equivalence():
    torch.manual_seed(42)
    model = TinyAttentionBlock()
    x = torch.randn(4, 16)

    # Step 0: lora_b is zero so LoRA preserves original output identically.
    base_out = model(x).detach()
    replaced = apply_lora_to_model(
        model,
        target_modules=("query", "value"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    assert replaced == 2
    assert isinstance(model.query, LoRALinear)
    assert isinstance(model.value, LoRALinear)
    assert not isinstance(model.key, LoRALinear)
    torch.testing.assert_close(model(x).detach(), base_out)

    # Simulate parameter update on LoRA weights.
    with torch.no_grad():
        model.query.lora_b.fill_(0.25)
        model.value.lora_b.fill_(-0.15)

    eff = count_parameter_efficiency(model)
    assert eff["trainable_parameters"] < eff["total_parameters"]
    assert model.key.weight.requires_grad is False
    assert model.classifier.weight.requires_grad is True

    unmerged_out = model(x).detach()
    merged = merge_all_lora_weights(model)
    assert merged == 2
    merged_out = model(x).detach()
    torch.testing.assert_close(unmerged_out, merged_out, atol=1e-6, rtol=1e-5)
