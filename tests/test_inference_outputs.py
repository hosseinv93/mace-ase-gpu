"""The compiled MD boundary must retain the force calculation, not its backward graph."""
import torch
from gpumd_mace_fast import _InferenceOutputs

class DifferentiableModel(torch.nn.Module):
    def forward(self, data, **kwargs):
        x = data['positions']
        e = x.sin().sum(dim=1)
        g = torch.autograd.grad(e.sum(), x, create_graph=True)[0]
        return {'node_energy': e, 'edge_forces': g, 'node_feats': x.square()}

def check(fn):
    x = torch.linspace(-.8, .9, 12, dtype=torch.float64).reshape(4, 3).requires_grad_()
    out = fn({'positions': x}, training=True)
    assert set(out) == {'node_energy', 'edge_forces'}
    torch.testing.assert_close(out['node_energy'], x.sin().sum(dim=1))
    torch.testing.assert_close(out['edge_forces'], x.cos())
    assert all(not t.requires_grad and t.grad_fn is None for t in out.values())

def test_eager_boundary_preserves_derivatives_but_releases_history():
    check(_InferenceOutputs(DifferentiableModel()))

def test_aot_boundary_is_inference_only():
    torch._dynamo.allow_in_graph(torch.autograd.grad)
    if hasattr(torch._dynamo.config, 'trace_autograd_ops'):
        torch._dynamo.config.trace_autograd_ops = True
    check(torch.compile(_InferenceOutputs(DifferentiableModel()), backend='aot_eager', fullgraph=True))
