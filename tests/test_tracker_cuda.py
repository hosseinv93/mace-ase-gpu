"""Exercise CUDA tracker capture/replay independently of the model and neighbor builder."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpumd_mace_fast import MACEBackend


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('pbc', [(True, False, False), (True, True, True), (False, False, False)])
def test_tracker_graph_matches_eager_across_wrapping_and_rebuild(pbc):
    cell = np.diag([10.0, 12.0, 14.0])
    start = np.array([[0.01, 0.02, 0.03], [9.98, 5.0, 7.0]])

    def tracker(graph):
        b = MACEBackend.__new__(MACEBackend)
        b.use_graph = graph
        b.track_graph = None
        b.any_pbc = any(pbc)
        b.cell_row = torch.tensor(cell, device='cuda', dtype=torch.float64)
        b.inv_cell_row = torch.linalg.inv(b.cell_row)
        b.pbc_mask = torch.tensor(pbc, device='cuda', dtype=torch.float64)
        b.pos_view = torch.tensor(start.T.copy(), device='cuda', dtype=torch.float64)
        b.r_prev = b.pos_view.T.clone()
        b.r_ref = b.r_prev.clone()
        b.r_eff = b.r_prev.clone()
        b.image = torch.zeros_like(b.r_prev)
        b.max_d2 = torch.zeros((), device='cuda', dtype=torch.float64)
        return b

    eager, graphed = tracker(False), tracker(True)
    physical = start.copy()
    for step in range(8):
        physical += np.array([-0.04, -0.05, -0.06])
        wrapped = physical.copy()
        for k, periodic in enumerate(pbc):
            if periodic:
                wrapped[:, k] %= cell[k, k]
        for b in (eager, graphed):
            b.pos_view.copy_(torch.tensor(wrapped.T.copy(), device='cuda', dtype=torch.float64))
            b._run_track()
        assert graphed.track_graph is not None and graphed.track_graph is not False
        for name in ('r_eff', 'r_prev', 'image', 'max_d2'):
            torch.testing.assert_close(getattr(graphed, name), getattr(eager, name), rtol=0, atol=1e-14)
        if step == 3:
            # The list rebuild resets these buffers in place without invalidating the
            # tracker graph; subsequent replays must read the reset reference/state.
            for b in (eager, graphed):
                b.r_prev.copy_(b.pos_view.T)
                b.r_ref.copy_(b.pos_view.T)
                b.r_eff.copy_(b.pos_view.T)
                b.image.zero_()
