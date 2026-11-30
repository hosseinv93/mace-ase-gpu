"""GPU-resident MACE force provider for GPUMD with whole-step CUDA-graph replay.

SPDX-License-Identifier: LGPL-3.0-or-later

GPUMD (mace.cu) calls ``MACEBackend.set_box`` when the box changes and ``MACEBackend.compute``
once per force evaluation with the raw device pointers of its type, position, potential,
force and virial arrays. Everything stays on the GPU. The model is used exactly as trained.

Why it is fast
--------------
* The whole MACE step (edge vectors, forward pass, one backward pass with respect to the edge
  vectors, force/virial reduction, writing GPUMD's arrays) is captured once into a CUDA graph
  and replayed every step with a single launch. MACE steps are dominated by the launch cost
  of hundreds of small kernels, not by arithmetic, so replay removes most of the step time.
* The radial network is evaluated once per pair of opposite edges (``share_radial``): the edges
  i -> j and j -> i have the same length, hence the same radial weights, and the fused
  cuEquivariance convolution reads them through an index. This halves the largest block of
  arithmetic left in a step and changes the results only at rounding level; the backend checks
  that at start-up and falls back to per-edge weights for a model where it does not hold.
* Edge vectors are formed from the float64 positions and only then cast to the model precision,
  so ``dtype=float32`` loses no accuracy to the size of the box (a float32 coordinate of 100 A
  is only resolved to 8e-6 A, a float32 bond vector to 1e-7 A).
* A Verlet list (cutoff + ``skin``) is rebuilt only when an atom has moved more than
  ``skin/2`` since the last build; between rebuilds the edge set is static and padded to a
  fixed budget, which is what makes the graph replayable. MACE's cutoff envelope is exactly
  zero beyond r_max, so the extra edges and the padding contribute exactly nothing; the
  backend verifies this at start-up and falls back to an exact list if a model violates it.
  The step is memory-bound in the per-edge kernels, so every padded or skin edge costs time:
  the budget is (r_max+skin)^d / r_max^d times (1+edge_margin) of the exact list (d = 2 for a
  slab, 3 for bulk). The defaults skin=0.2 A and edge_margin=0.05 (about 1.06 times the exact
  list on a slab) were checked in native GPUMD runs; ``skin=0`` rebuilds an exact list
  every step with a 1+edge_margin budget.
* GPUMD re-wraps positions every step; a per-atom image counter undoes that so edge vectors
  stay continuous between rebuilds without any host round trip.
* No device synchronisation per step (one tiny read of the Verlet displacement bound), no
  CuPy, no torch-sim; device pointers are wrapped through ``__cuda_array_interface__``.

run.in (inline potential)
-------------------------
    potential mace 2 Na Cl trained.model dtype=float64 skin=0.2 graph=on compile=default

List one chemical symbol per GPUMD type (type 0 first), the model file (relative to the
simulation working directory), then optional key=value settings. No settings file is needed.
Legacy ``potential mace.txt [trained.model]`` forms still work; paths in a settings file
are resolved relative to that file.
Every option can also be overridden by an environment variable ``GPUMD_MACE_<OPTION>``.

Options (defaults in brackets)
    dtype        float64 | float32            model precision [float64]; positions, edge vectors, the
                 neighbour list and the force/virial sums stay float64
    graph        on | off                     CUDA-graph replay of the whole step [on]
    compile      default | off | max-autotune-no-cudagraphs   torch.compile (Inductor) [default]
                 (Inductor fusion inside the captured graph is the fastest float64 mode measured;
                 the first calls compile, cached in TORCHINDUCTOR_CACHE_DIR; off = plain kernels)
    skin         Verlet skin in Angstrom; 0 rebuilds the exact list every step [0.2]
    nl           alchemiops | torch | matscipy              neighbour-list builder [alchemiops]
    accel        cueq | oeq | none            equivariant kernel library [cueq]
    share_radial auto | on | off              one radial-network evaluation per pair of opposite edges
                 (accel=cueq only); auto uses it for lists of 50,000 edges or more, where the saved
                 arithmetic outweighs the reordering of the list at every rebuild [auto]
    check_every  N: read the finiteness/type flag every N calls, 0 disables [100]
    sync         1: device synchronisation around every call (debugging) [0]
    report_every N: print timing every N calls, 0 disables [0]
    edge_margin  headroom of the padded edge budget as a fraction [0.05]
    verlet_check 1: verify at start-up that extra/padded edges change nothing [1]
    tf32         1: allow TF32 matmuls in float32 mode [0]
    head         model head name (multi-head models) [the single or 'Default' head]
    warmup       eager warm-up steps before graph capture [3]
    save_steps   comma-separated call indices that write mace_call_<i>.npz audit files []
    chunk_mb     working-set size of the torch neighbour list in MB [256]
"""
from pathlib import Path
import hashlib
import json
import math
import os
import time
import types

import numpy as np
import torch

from gpumd_mace_nl import mirror_edges, select_builder

_DTYPES = {'float64': torch.float64, 'float32': torch.float32}
_OPTIONS = {  # name: (default, parser)
    'dtype': ('float64', str), 'graph': ('on', str), 'compile': ('default', str), 'skin': ('0.2', float),
    'nl': ('alchemiops', str), 'accel': ('cueq', str), 'check_every': ('100', int), 'sync': ('0', int),
    'report_every': ('0', int), 'edge_margin': ('0.05', float), 'verlet_check': ('1', int),
    'tf32': ('0', int), 'head': ('', str), 'warmup': ('3', int), 'save_steps': ('', str),
    'chunk_mb': ('256', int), 'share_radial': ('auto', str),
}
_ON = {'on', '1', 'true', 'yes'}
_OFF = {'off', '0', 'false', 'no'}
# share_radial=auto: below this many edges a step is bound by kernel launches, not by arithmetic, and
# reordering the list at a rebuild (about 0.4 ms) costs more than the shared radial network saves
_SHARE_MIN_EDGES = 50_000
# MACE atomic virial 3x3 row-major -> GPUMD order xx, yy, zz, xy, xz, yz, yx, zx, zy
_VIRIAL_ORDER = [0, 4, 8, 1, 2, 5, 3, 6, 7]


def _flag(name, value):
    value = str(value).strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ValueError(f'{name} must be on or off, got {value!r}')


def settings_tokens(settings_path):
    """Return inline tokens and their model-path base, without creating files."""
    if isinstance(settings_path, (list, tuple)):
        tokens = list(settings_path)
        settings_dir = Path.cwd()
    else:
        settings_path = Path(settings_path)
        lines = [line.split('#', 1)[0].split() for line in settings_path.read_text().splitlines()]
        potentials = [line for line in lines if line and line[0] == 'potential']
        if potentials:
            tokens = potentials[-1][1:]
            if not tokens or tokens[0] != 'mace':
                raise ValueError('run.in must use inline: potential mace <ntypes> <symbols> <model> [options]')
        else:
            tokens = [token for line in lines for token in line]
        settings_dir = settings_path.resolve().parent
    return tokens, settings_dir


def parse_settings(settings_path, model_arg=''):
    """Parse inline tokens, run.in, or a legacy settings file plus environment overrides."""
    tokens, settings_dir = settings_tokens(settings_path)
    if len(tokens) < 3 or tokens[0] != 'mace':
        raise ValueError('MACE settings must start with: mace <number of types> <symbol per type> ...')
    try:
        ntypes = int(tokens[1])
    except ValueError as exc:
        raise ValueError('the second MACE token must be the number of GPUMD types') from exc
    if ntypes < 1 or len(tokens) < 2 + ntypes:
        raise ValueError(f'MACE settings declare {ntypes} types but list fewer symbols')
    symbols = tokens[2:2 + ntypes]
    if len(set(symbols)) != len(symbols):
        raise ValueError('MACE species must be unique')
    options = {name: default for name, (default, _) in _OPTIONS.items()}
    model_tokens = []
    for token in tokens[2 + ntypes:]:
        if '=' in token:
            key, _, value = token.partition('=')
            key = key.lower()
            if key not in _OPTIONS:
                raise ValueError(f'unknown option {key!r} in MACE settings; known: {", ".join(_OPTIONS)}')
            options[key] = value
        else:
            model_tokens.append(token)
    if len(model_tokens) > 1:
        raise ValueError('MACE settings name more than one model file')
    model_arg = (model_arg or '').strip()
    if model_tokens and model_arg and model_tokens[0] != model_arg:
        raise ValueError(f'model given both in settings ({model_tokens[0]}) and as an argument ({model_arg})')
    model = model_arg or (model_tokens[0] if model_tokens else '')
    if not model:
        raise ValueError('no model file: use potential mace 2 Na Cl trained.model, or supply a legacy model argument')
    model_path = Path(model)
    if not model_path.is_absolute():
        candidate = settings_dir / model_path
        model_path = candidate if candidate.exists() else model_path
    if not model_path.exists():
        raise FileNotFoundError(f'MACE model file not found: {model}')
    for name in _OPTIONS:
        env = os.environ.get(f'GPUMD_MACE_{name.upper()}')
        if env is not None and env.strip() != '':
            options[name] = env.strip()
    parsed = {}
    for name, (_, parser) in _OPTIONS.items():
        try:
            parsed[name] = parser(options[name])
        except ValueError as exc:
            raise ValueError(f'option {name}={options[name]!r} is invalid') from exc
    parsed['dtype'] = parsed['dtype'].lower()
    if parsed['dtype'] not in _DTYPES:
        raise ValueError('dtype must be float64 or float32')
    parsed['graph'] = _flag('graph', parsed['graph'])
    parsed['share_radial'] = parsed['share_radial'].lower()
    if parsed['share_radial'] != 'auto':
        parsed['share_radial'] = 'on' if _flag('share_radial', parsed['share_radial']) else 'off'
    parsed['compile'] = parsed['compile'].lower()
    if parsed['compile'] in _OFF:
        parsed['compile'] = 'off'
    if parsed['compile'] not in ('off', 'default', 'max-autotune-no-cudagraphs'):
        raise ValueError('compile must be off, default or max-autotune-no-cudagraphs '
                         '(CUDA graphs are captured by this backend itself)')
    parsed['accel'] = parsed['accel'].lower()
    if parsed['accel'] not in ('cueq', 'oeq', 'none'):
        raise ValueError('accel must be cueq, oeq or none')
    if parsed['skin'] < 0:
        raise ValueError('skin must be >= 0')
    if parsed['edge_margin'] < 0:
        raise ValueError('edge_margin must be >= 0')
    for name in ('check_every', 'report_every', 'warmup', 'chunk_mb'):
        if parsed[name] < 0:
            raise ValueError(f'{name} must be >= 0')
    parsed['sync'] = bool(parsed['sync'])
    parsed['verlet_check'] = bool(parsed['verlet_check'])
    parsed['tf32'] = bool(parsed['tf32'])
    parsed['save_steps'] = {int(s) for s in parsed['save_steps'].split(',') if s.strip()}
    return symbols, model_path, parsed


class _DevicePointer:
    """Minimal __cuda_array_interface__ carrier for a raw device pointer (zero-copy wrapping)."""

    def __init__(self, ptr, shape, typestr):
        self.__cuda_array_interface__ = {
            'shape': tuple(int(s) for s in shape), 'typestr': typestr, 'data': (int(ptr), False),
            'version': 3, 'strides': None, 'descr': [('', typestr)]}


def wrap_device_pointer(ptr, shape, dtype, device):
    """Torch view of GPUMD device memory. Tries __cuda_array_interface__, then CuPy."""
    typestr = {torch.float64: '<f8', torch.int32: '<i4'}[dtype]
    carrier = _DevicePointer(ptr, shape, typestr)
    try:
        tensor = torch.as_tensor(carrier, device=device)
    except Exception as first:  # pragma: no cover - depends on the torch build
        try:
            import cupy as cp
            nbytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            mem = cp.cuda.UnownedMemory(int(ptr), nbytes, carrier)
            array = cp.ndarray(tuple(shape), dtype=np.dtype(typestr), memptr=cp.cuda.MemoryPointer(mem, 0))
            tensor = torch.from_dlpack(array)
        except Exception as second:
            raise RuntimeError(f'cannot wrap GPUMD device memory: {first!r}; CuPy fallback: {second!r}') from second
    if tensor.data_ptr() != int(ptr) or tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape):
        raise RuntimeError('wrapped tensor does not alias GPUMD memory')
    return tensor


class _InferenceOutputs(torch.nn.Module):
    """Keep MD's compiled boundary inference-only, including the force derivative.

    MACE uses training=True to trace autograd.grad through Dynamo. Returning its
    differentiable output dictionary makes AOTAutograd save intermediates for a
    backward of the forces that MD never requests. Detach *inside* this boundary
    so those higher-order saves can be eliminated, not after the compiled call.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data, **kwargs):
        out = self.model(data, **kwargs)
        return {'node_energy': out['node_energy'].detach(),
                'edge_forces': out['edge_forces'].detach()}


class _PairState:
    """Edge -> pair map of the edge set being evaluated; None selects per-edge radial weights."""

    def __init__(self):
        self.rep = None    # (pairs,) one edge of every pair: the radial network is evaluated on these
        self.pair = None   # (edges,) pair of every edge: the convolution reads its weights from that row


class _PairRadial(torch.nn.Module):
    """A radial network evaluated once per pair of opposite edges instead of once per edge."""

    def __init__(self, net, state):
        super().__init__()
        self.net = net
        self.state = state

    def forward(self, edge_feats):
        rep = self.state.rep
        return self.net(edge_feats if rep is None else edge_feats.index_select(0, rep))


# Interaction blocks whose radial network sees the radial embedding of the edge length only (a
# function of |r_ij| and of the unordered species pair), so that i -> j and j -> i share their
# weights. Blocks that add sender/receiver embeddings or node features to its input
# (RealAgnosticResidualNonLinearInteractionBlock, RealAgnosticAttResidualInteractionBlock) do not.
_LENGTH_ONLY_BLOCKS = {'RealAgnosticInteractionBlock', 'RealAgnosticResidualInteractionBlock',
                       'RealAgnosticDensityInteractionBlock', 'RealAgnosticDensityResidualInteractionBlock'}


def _share_radial_weights(model, state):
    """Let the fused cuEquivariance convolutions of ``model`` read their radial weights per pair.

    MACE calls ``conv_tp_weights(edge_feats)`` and hands the result to ``conv_tp``; both are replaced
    in place so that the first returns one row per pair and the second indexes the rows by
    ``state.pair``. With ``state.rep is None`` the model behaves exactly as before. Returns False,
    leaving the model untouched, unless every interaction block is of a kind known to qualify.
    """
    blocks = list(model.interactions)
    if not getattr(model.radial_embedding, 'apply_cutoff', True):
        return False                 # the blocks multiply the per-edge weights by a per-edge envelope
    for block in blocks:
        conv = getattr(block, 'conv_tp', None)
        if not (type(block).__name__ in _LENGTH_ONLY_BLOCKS
                and hasattr(block, 'conv_fusion') and hasattr(conv, 'original_forward')
                and isinstance(getattr(block, 'conv_tp_weights', None), torch.nn.Module)):
            return False

    def forward(self, node_feats, edge_attrs, tp_weights, edge_index):
        index = {1: edge_index[0]} if state.pair is None else {0: state.pair, 1: edge_index[0]}
        return self.original_forward([tp_weights, node_feats, edge_attrs], index, {0: node_feats},
                                     {0: edge_index[1]})[0]

    for block in blocks:
        block.conv_tp_weights = _PairRadial(block.conv_tp_weights, state)
        block.conv_tp.forward = types.MethodType(forward, block.conv_tp)
    return True


class MACEBackend:
    def __init__(self, settings, model='', n=0, device=None, guard_run_in=True):
        self.symbols, self.model_path, opt = parse_settings(settings, model)
        self.opt = opt
        self.n = int(n)
        if self.n <= 0:
            raise ValueError('number of atoms must be positive')
        torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '1') or 1)))
        torch.set_default_dtype(torch.float64)
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda'
        if self.cuda:
            torch.cuda.set_device(self.device.index or 0)
            torch.backends.cuda.matmul.allow_tf32 = opt['tf32']
            torch.backends.cudnn.allow_tf32 = opt['tf32']
        self.dtype = _DTYPES[opt['dtype']]
        self.sync = opt['sync']
        self.use_graph = opt['graph'] and self.cuda
        self.skin = float(opt['skin'])
        self.check_every = opt['check_every']
        self.report_every = opt['report_every']
        self.edge_margin = opt['edge_margin']
        self.audit_steps = opt['save_steps']
        self.nl_name, self.nl_builder = select_builder(opt['nl'])
        self.calls = 0
        self.rebuilds = 0
        self.recaptures = 0
        self.total_seconds = 0.0
        self.graph = None
        self.track_graph = None
        self.padding_ok = True       # extra and padded edges verified to contribute nothing
        self.box_dirty = True
        self.pointers = None
        self.n_edges = 0
        self.edge_budget = 0
        self.n_pairs = 0
        self.pair_budget = 0
        self._load_model(opt)
        # per-structure state that does not depend on GPUMD's pointers
        dev, f64 = self.device, torch.float64
        self.cell_row = torch.eye(3, device=dev, dtype=f64)
        self.inv_cell_row = torch.eye(3, device=dev, dtype=f64)
        self.cell_model = torch.eye(3, device=dev, dtype=self.dtype).reshape(1, 3, 3)
        self.pbc = (True, True, True)
        self.pbc_mask = torch.ones(3, device=dev, dtype=f64)
        self.any_pbc = True
        self.batch = torch.zeros(self.n, device=dev, dtype=torch.long)
        self.ptr = torch.tensor([0, self.n], device=dev, dtype=torch.long)
        self.head = torch.full((1,), self.head_index, device=dev, dtype=torch.long)
        self.virial_order = torch.tensor(_VIRIAL_ORDER, device=dev, dtype=torch.long)
        self.r_prev = torch.zeros((self.n, 3), device=dev, dtype=f64)
        self.r_ref = torch.zeros((self.n, 3), device=dev, dtype=f64)
        self.r_eff = torch.zeros((self.n, 3), device=dev, dtype=f64)
        self.image = torch.zeros((self.n, 3), device=dev, dtype=f64)
        self.max_d2 = torch.zeros((), device=dev, dtype=f64)
        self.ok_flag = torch.ones((), device=dev, dtype=torch.bool)
        self.force_buf = torch.zeros((self.n, 3), device=dev, dtype=f64)
        self.pad_vector = torch.tensor([2.0 * self.cutoff + self.skin + 1.0, 0.0, 0.0], device=dev, dtype=f64)
        self._phase = {'replay_ms': 0.0, 'count': 0}
        print('GPUMD-MACE backend', json.dumps(dict(
            model=str(self.model_path.resolve()), sha256=hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            atoms=self.n, species=self.symbols, dtype=opt['dtype'], accel=self.accel, compile=opt['compile'],
            graph=self.use_graph, skin=self.skin, neighbor_list=self.nl_name, cutoff=self.cutoff,
            share_radial=self.share_radial,
            device=torch.cuda.get_device_name(self.device) if self.cuda else 'cpu')), flush=True)
        if self.dtype is not torch.float64:
            print('GPUMD-MACE: float32 model evaluation on float64 edge vectors; expect force differences of '
                  '1e-6 to 1e-5 eV/A from float64', flush=True)
        if guard_run_in:   # GPUMD runs only; the ASE interface (mace-ase-gpu) passes False
            self._guard_run_in()

    # ------------------------------------------------------------------ model
    def _load_model(self, opt):
        model = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
        self.cutoff = float(model.r_max)  # float64 value from the file, before any cast
        z_model = [int(z) for z in model.atomic_numbers.tolist()]
        from ase.data import atomic_numbers
        from mace.tools import AtomicNumberTable, atomic_numbers_to_indices, to_one_hot
        self.type_Z = []
        for symbol in self.symbols:
            if symbol not in atomic_numbers:
                raise ValueError(f'unknown chemical symbol {symbol!r} in MACE settings')
            z = atomic_numbers[symbol]
            if z not in z_model:
                raise ValueError(f'element {symbol} is not in the model (model elements: {z_model})')
            self.type_Z.append(z)
        self.z_table = AtomicNumberTable(z_model)
        self._to_one_hot, self._z_to_index = to_one_hot, atomic_numbers_to_indices
        heads = list(getattr(model, 'heads', None) or ['Default'])
        head = opt['head'] or ('Default' if 'Default' in heads else heads[0] if len(heads) == 1 else '')
        if head not in heads:
            raise ValueError(f'head {head!r} not in model heads {heads}; set head=<name> in MACE settings')
        self.head_index = heads.index(head)
        model = model.double() if self.dtype is torch.float64 else model.float()
        model = model.to(self.device).eval()
        self.accel = opt['accel'] if self.cuda else 'none'
        if self.accel == 'cueq':
            from mace.cli.convert_e3nn_cueq import run as to_cueq
            model = to_cueq(model, device=str(self.device), return_model=True).to(self.device)
        elif self.accel == 'oeq':
            from mace.cli.convert_e3nn_oeq import run as to_oeq
            model = to_oeq(model, device=str(self.device), return_model=True).to(self.device)
        # Conversion may construct new Parameters; freeze the final model.
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._pairs = _PairState()
        self.share_radial = bool(opt['share_radial'] != 'off' and self.accel == 'cueq'
                                 and _share_radial_weights(model, self._pairs))
        self.compiled = opt['compile'] != 'off' and self.cuda
        self.eager_model = model   # uncompiled module for one-off checks (no extra Inductor shapes)
        if self.compiled:
            from mace.tools.compile import configure_autograd_for_compile, simplify
            configure_autograd_for_compile(allow_autograd=self.accel != 'oeq')
            model = simplify(model)
            model = torch.compile(_InferenceOutputs(model).eval(), mode=opt['compile'], fullgraph=False, dynamic=False)
            print('GPUMD-MACE: torch.compile enabled; the first calls compile and can take minutes', flush=True)
        # MACECalculator's policy: with Inductor the derivative is traced into the graph (training=True);
        # OEQ ops are opaque to AOTAutograd, so their derivative runs eagerly.
        self.training_flag = bool(self.compiled and self.accel != 'oeq')
        self.model = model

    def _guard_run_in(self):
        runfile = Path('run.in')
        if not runfile.exists():
            return
        banned = {'compute_hac', 'compute_hnemd', 'compute_shc', 'compute_gkma', 'compute_hnema', 'compute_hnemy',
                  'compute_hnemdec'}
        for line in runfile.read_text().splitlines():
            fields = line.split('#', 1)[0].split()
            if not fields:
                continue
            if fields[0] == 'compute' and set(fields[1:]) & {'jp', 'jk'}:
                raise ValueError('microscopic heat currents (compute jp/jk) are not validated for MACE virials; '
                                 'use reservoir (heat_nhc) NEMD')
            if fields[0] in banned:
                raise ValueError(f'{fields[0]} is not validated for this MACE interface; use thermostat-work NEMD')

    # ------------------------------------------------------------------- box
    def set_box(self, h, px, py, pz):
        """h: the nine GPUMD box entries (lattice vectors as columns, row-major); pbc flags."""
        h = np.asarray(h, dtype=np.float64).reshape(3, 3)
        cell_row = np.ascontiguousarray(h.T)
        if not abs(np.linalg.det(cell_row)) > 1e-12:
            raise ValueError('singular GPUMD box')
        self.cell_row.copy_(torch.from_numpy(cell_row))
        self.inv_cell_row.copy_(torch.from_numpy(np.ascontiguousarray(np.linalg.inv(cell_row))))
        self.cell_model.copy_(self.cell_row.to(self.dtype).reshape(1, 3, 3))
        self.pbc = (bool(px), bool(py), bool(pz))
        if any(self.pbc) != self.any_pbc:
            self.track_graph = None  # the Python any_pbc branch is baked into the graph
        self.pbc_mask.copy_(torch.tensor([float(p) for p in self.pbc]))
        self.any_pbc = any(self.pbc)
        self.box_dirty = True  # positions relative to the new cell: rebuild the list

    # ----------------------------------------------------------- entry points
    def compute(self, type_ptr, q_ptr, e_ptr, f_ptr, v_ptr):
        """Called by mace.cu with GPUMD's raw device pointers."""
        pointers = (int(type_ptr), int(q_ptr), int(e_ptr), int(f_ptr), int(v_ptr))
        if pointers != self.pointers:
            n = self.n
            self._bind(wrap_device_pointer(pointers[0], (n,), torch.int32, self.device),
                       wrap_device_pointer(pointers[1], (3, n), torch.float64, self.device),
                       wrap_device_pointer(pointers[2], (n,), torch.float64, self.device),
                       wrap_device_pointer(pointers[3], (3, n), torch.float64, self.device),
                       wrap_device_pointer(pointers[4], (9, n), torch.float64, self.device))
            self.pointers = pointers
        self._compute()

    def compute_tensors(self, types, positions, energy, force, virial):
        """Same as compute() for torch tensors in GPUMD layout: int32 (N,), f64 (3,N), (N,), (3,N), (9,N)."""
        key = tuple(t.data_ptr() for t in (types, positions, energy, force, virial))
        if key != self.pointers:
            self._bind(types, positions, energy, force, virial)
            self.pointers = key
        self._compute()

    def _bind(self, types, positions, energy, force, virial):
        n = self.n
        if tuple(types.shape) != (n,) or tuple(positions.shape) != (3, n) or tuple(energy.shape) != (n,) \
                or tuple(force.shape) != (3, n) or tuple(virial.shape) != (9, n):
            raise ValueError('GPUMD array shapes do not match the atom count')
        self.type_view, self.pos_view, self.e_view, self.f_view, self.v_view = types, positions, energy, force, virial
        types_long = types.long()
        if int(types_long.min()) < 0 or int(types_long.max()) >= len(self.symbols):
            raise ValueError('a GPUMD type index is outside the species listed in MACE settings')
        self.type_ref = types.clone()
        z_atoms = torch.tensor(self.type_Z, device=self.device, dtype=torch.long)[types_long]
        indices = torch.tensor(self._z_to_index(z_atoms.cpu().numpy(), z_table=self.z_table),
                               dtype=torch.long, device=self.device).unsqueeze(-1)
        self.node_attrs = self._to_one_hot(indices, num_classes=len(self.z_table)).to(self.dtype)
        self.box_dirty = True
        self.graph = None        # pointers are baked into the captured graphs
        self.track_graph = None

    # ----------------------------------------------------------------- step
    def _compute(self):
        start = time.perf_counter()
        rebuild = self.box_dirty or self.skin == 0.0 or not self.padding_ok
        if not rebuild:
            self._run_track()
            rebuild = bool(self.max_d2 > 0.25 * self.skin * self.skin)   # one small device->host read
        if rebuild:
            self._rebuild()
        if self.use_graph:
            if self.graph is None:
                self._capture()      # performs this step itself (first replay, or eager fallback)
            else:
                self.graph.replay()
        else:
            self._step()
        self.calls += 1
        if self.check_every and self.calls % self.check_every == 0:
            self._check()
        if self.audit_steps and (self.calls - 1) in self.audit_steps:
            self._audit(self.calls - 1)
        self.total_seconds += time.perf_counter() - start
        if self.calls == 1:
            print(f'GPUMD-MACE: first evaluation done ({self.n_edges} edges, budget {self.edge_budget}, '
                  f'graph {"on" if self.use_graph else "off"}, skin {self.skin:g} A)', flush=True)
        if self.report_every and self.calls % self.report_every == 0:
            print(f'GPUMD-MACE call {self.calls}: {1e3 * self.total_seconds / self.calls:.3f} ms/call wall mean, '
                  f'{self.rebuilds} list rebuilds, {self.recaptures} graph captures, '
                  f'{self.n_edges}/{self.edge_budget} edges', flush=True)

    @torch.no_grad()
    def _track(self):
        """Undo GPUMD's per-step wrapping and measure the displacement since the last list build."""
        r = self.pos_view.T
        if self.any_pbc:
            jump = torch.round((r - self.r_prev) @ self.inv_cell_row) * self.pbc_mask
            self.image.sub_(jump)
            self.r_prev.copy_(r)
            self.r_eff.copy_(r + self.image @ self.cell_row)
        else:
            self.r_eff.copy_(r)
        d = self.r_eff - self.r_ref
        self.max_d2.copy_((d * d).sum(1).max())

    def _run_track(self):
        """_track, captured into its own small CUDA graph when graphs are enabled."""
        if not self.use_graph:
            self._track()
            return
        if self.track_graph is None:
            # Warm up on a side stream, as required by PyTorch's CUDA-graph API.
            # This also computes the current step's tracker values. Repeating _track
            # at unchanged positions is safe: subsequent image-counter jumps are zero.
            current = torch.cuda.current_stream()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self._track()
            current.wait_stream(warmup)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    self._track()
            except Exception as exc:
                torch.cuda.synchronize()
                print(f'GPUMD-MACE: WARNING capture of the displacement tracker failed ({type(exc).__name__}); '
                      'running it eagerly', flush=True)
                self.track_graph = False
                return
            self.track_graph = graph           # capture did not execute; replaying now would be a no-op
            return
        if self.track_graph is False:
            self._track()
        else:
            self.track_graph.replay()

    @torch.no_grad()
    def _rebuild(self):
        r = self.pos_view.T
        self.r_prev.copy_(r)
        self.image.zero_()
        self.r_eff.copy_(r)
        self.r_ref.copy_(r)
        skin = self.skin if self.padding_ok else 0.0
        edge_index, unit_shifts = self.nl_builder(r.contiguous(), self.cell_row, self.pbc, self.cutoff + skin)
        n_edges = int(edge_index.shape[1])
        if self.calls == 0 and self.opt['verlet_check'] and (skin > 0 or self.use_graph):
            self._verify_padding(r, edge_index, unit_shifts)
            if not self.padding_ok:
                edge_index, unit_shifts = self.nl_builder(r.contiguous(), self.cell_row, self.pbc, self.cutoff)
                n_edges = int(edge_index.shape[1])
        if self.share_radial and self.edge_budget == 0 and self.opt['share_radial'] == 'auto' \
                and n_edges < _SHARE_MIN_EDGES:
            self.share_radial = False      # decided once, on the first list
            print(f'GPUMD-MACE: radial weights per edge (share_radial=auto: {n_edges} edges, shared from '
                  f'{_SHARE_MIN_EDGES})', flush=True)
        if self.share_radial:
            # edge k and edge k + n_edges/2 are opposite: one row of radial weights serves both
            edge_index, unit_shifts = mirror_edges(edge_index, unit_shifts)
            n_edges = int(edge_index.shape[1])
        if self.padding_ok:
            wanted = self._budget_for(n_edges)
            # grow when the list no longer fits; shrink (and recapture) when more than a quarter of
            # the per-edge work would be spent on padding
            if n_edges > self.edge_budget or self.edge_budget == 0 or wanted < 0.75 * self.edge_budget:
                self._allocate_edges(n_edges)
        elif n_edges != self.edge_budget:
            self._allocate_edges(n_edges, exact=True)
        self._fill_edges(edge_index, unit_shifts)
        self.n_edges = n_edges
        if self.calls == 0 and self.share_radial and self.opt['verlet_check']:
            self._verify_pairs()
        self.box_dirty = False
        self.rebuilds += 1

    def _budget_for(self, n_edges):
        return max(256, 256 * math.ceil(n_edges * (1.0 + self.edge_margin) / 256))

    def _allocate_edges(self, n_edges, exact=False):
        budget = n_edges if exact else self._budget_for(n_edges)
        dev = self.device
        self.edge_index = torch.zeros((2, budget), device=dev, dtype=torch.long)
        self.unit_shifts = torch.zeros((budget, 3), device=dev, dtype=torch.float64)
        self.pad_offset = torch.zeros((budget, 3), device=dev, dtype=torch.float64)
        self.edge_budget = budget
        # one row of radial weights per pair of opposite edges, plus one row shared by all padding edges
        self.pair_budget = budget // 2 + 1
        self.pair_of_edge = torch.zeros(budget, device=dev, dtype=torch.long)
        self.pair_rep = torch.zeros(self.pair_budget, device=dev, dtype=torch.long)
        self.graph = None  # shapes changed: capture again

    @torch.no_grad()
    def _fill_edges(self, edge_index, unit_shifts):
        n_edges, budget = int(edge_index.shape[1]), self.edge_budget
        if self.share_radial:
            # mirrored list: the radial network runs on the first half, both halves read its rows
            n_pairs = self.n_pairs = n_edges // 2
            first = torch.arange(n_pairs, device=self.device)
            self.pair_of_edge[:n_pairs] = first
            self.pair_of_edge[n_pairs:n_edges] = first
            self.pair_of_edge[n_edges:] = n_pairs               # every padding edge reads the row after the pairs
            self.pair_rep[:n_pairs] = first
            self.pair_rep[n_pairs:] = n_edges if budget > n_edges else 0   # ... evaluated on a padding edge
        self.edge_index[:, :n_edges] = edge_index
        self.unit_shifts[:n_edges] = unit_shifts
        self.pad_offset[:n_edges] = 0.0
        if budget > n_edges:
            # padding: self edges spread over the atoms, displaced beyond the cutoff -> zero contribution
            dummy = torch.arange(budget - n_edges, device=self.device) % self.n
            self.edge_index[0, n_edges:] = dummy
            self.edge_index[1, n_edges:] = dummy
            self.unit_shifts[n_edges:] = 0.0
            self.pad_offset[n_edges:] = self.pad_vector

    def _evaluate(self, positions, edge_index, shifts, model=None, pairs=None):
        """Energy per atom, force per atom and atomic virials (all float64) for the given edge set.

        ``pairs`` = (representative edge of every pair, pair of every edge) selects pair-shared
        radial weights; None evaluates the radial network on every edge.
        """
        compiled = model is None
        model = self.model if compiled else model
        sender, receiver = edge_index[0], edge_index[1]
        # Edge vectors in float64, before any cast: v = r_receiver - r_sender + shift. The model gets
        # zero positions and these vectors as its 'shifts', so it uses exactly v. Differences of
        # float32 positions would instead carry the rounding of the absolute coordinates.
        with torch.no_grad():
            vec = positions[receiver] - positions[sender] + shifts
        # MACE sets requires_grad on the positions itself only when it is not being traced by Dynamo,
        # so the flag has to be set here for compile=default to differentiate the energy.
        pos = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype).requires_grad_(True)
        data = {'positions': pos, 'edge_index': edge_index, 'shifts': vec.to(self.dtype),
                'cell': self.cell_model, 'node_attrs': self.node_attrs, 'batch': self.batch,
                'ptr': self.ptr, 'head': self.head}
        self._pairs.rep, self._pairs.pair = pairs if pairs is not None else (None, None)
        try:
            out = model(data, training=self.training_flag and compiled, compute_force=False, compute_virials=False,
                        compute_stress=False, compute_displacement=False, compute_edge_forces=True,
                        compute_atomic_stresses=False)
        finally:
            self._pairs.rep = self._pairs.pair = None
        g = out['edge_forces']
        if g is None:
            raise RuntimeError('the model did not return edge forces')
        with torch.no_grad():
            g = g.detach().to(torch.float64)                 # dE/dv for v = r_receiver - r_sender + shift
            energy = out['node_energy'].detach().to(torch.float64)
            n = self.n
            force = torch.zeros((n, 3), device=self.device, dtype=torch.float64)
            force.index_add_(0, sender, g)
            force.index_add_(0, receiver, g, alpha=-1.0)
            edge_virial = g.unsqueeze(2) * vec.unsqueeze(1)   # (E,3,3): g_i v_j, as in MACE
            atom_virial = torch.zeros((n, 3, 3), device=self.device, dtype=torch.float64)
            atom_virial.index_add_(0, sender, edge_virial)
            atom_virial.index_add_(0, receiver, edge_virial)
            atom_virial = -0.25 * (atom_virial + atom_virial.transpose(1, 2))   # MACE atomic_virials
        return energy, force, atom_virial

    def _step(self):
        """One force evaluation on the static buffers; this is what the CUDA graph captures."""
        with torch.no_grad():
            shifts = self.unit_shifts @ self.cell_row + self.pad_offset
        pairs = (self.pair_rep, self.pair_of_edge) if self.share_radial else None
        energy, force, atom_virial = self._evaluate(self.r_eff, self.edge_index, shifts, pairs=pairs)
        with torch.no_grad():
            self.e_view.copy_(energy)
            self.f_view.copy_(force.T)
            self.v_view.copy_(atom_virial.reshape(self.n, 9)[:, self.virial_order].T)
            ok = torch.isfinite(energy).all() & torch.isfinite(force).all() & torch.isfinite(atom_virial).all()
            ok = ok & (self.type_view == self.type_ref).all()
            self.ok_flag.copy_(ok)

    def _capture(self):
        """Warm up on a side stream, then capture _step into a CUDA graph and run it once."""
        if self.graph is not None:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(max(1, self.opt['warmup'])):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                self._step()
        except Exception as exc:  # capture-unsafe kernels in this stack: run eagerly instead
            torch.cuda.synchronize()
            print(f'GPUMD-MACE: WARNING CUDA-graph capture failed ({type(exc).__name__}: {exc}); '
                  f'falling back to eager execution (graph=off). Try accel=none or compile=default.', flush=True)
            self.use_graph = False
            self._step()
            return
        self.graph = graph
        self.recaptures += 1
        self.graph.replay()  # capture does not execute: produce this step's results

    @torch.no_grad()
    def _verify_padding(self, r, edge_index, unit_shifts):
        """Check that edges beyond r_max and padded self edges do not change energies, forces or virials."""
        exact_index, exact_shifts = self.nl_builder(r.contiguous(), self.cell_row, self.pbc, self.cutoff)
        with torch.enable_grad():
            e_ref, f_ref, v_ref = self._evaluate(r, exact_index, exact_shifts @ self.cell_row, model=self.eager_model)
            n_edges = edge_index.shape[1]
            budget = self._budget_for(n_edges)
            index = torch.zeros((2, budget), device=self.device, dtype=torch.long)
            shifts = torch.zeros((budget, 3), device=self.device, dtype=torch.float64)
            index[:, :n_edges] = edge_index
            shifts[:n_edges] = unit_shifts @ self.cell_row
            dummy = torch.arange(budget - n_edges, device=self.device) % self.n
            index[0, n_edges:] = dummy
            index[1, n_edges:] = dummy
            shifts[n_edges:] = self.pad_vector
            e_pad, f_pad, v_pad = self._evaluate(r, index, shifts, model=self.eager_model)
        tol = self._tolerance(f_ref)
        err = max(float((e_ref - e_pad).abs().max()), float((f_ref - f_pad).abs().max()), float((v_ref - v_pad).abs().max()))
        self.padding_error = err
        if not math.isfinite(err) or err > tol:
            self.padding_ok = False
            self.use_graph = False
            self.graph = None
            print(f'GPUMD-MACE: WARNING extra/padded edges change the results by {err:.3e} (> {tol:.1e}); '
                  f'this model has no exact cutoff envelope. Using an exact list every step, graph=off.', flush=True)
        else:
            print(f'GPUMD-MACE: padded Verlet list verified (max deviation {err:.1e}, {n_edges} edges at '
                  f'{self.cutoff + self.skin:g} A vs {exact_index.shape[1]} at {self.cutoff:g} A)', flush=True)

    def _tolerance(self, f_ref):
        """Largest deviation accepted by the start-up checks (rounding of the model precision)."""
        return 1e-9 if self.dtype is torch.float64 else 2e-4 * max(1.0, float(f_ref.abs().max()))

    @torch.no_grad()
    def _verify_pairs(self):
        """Check on the first list that pair-shared radial weights reproduce per-edge weights.

        The atoms are displaced at random by up to 0.05 A for this comparison, so that a perfect
        lattice, in which all atoms of a species are equivalent, cannot hide a difference.
        """
        shifts = self.unit_shifts @ self.cell_row + self.pad_offset
        seed = torch.Generator(device=self.device).manual_seed(20261112)
        r = self.r_eff + 0.05 * (2.0 * torch.rand((self.n, 3), generator=seed, device=self.device,
                                                  dtype=torch.float64) - 1.0)
        try:
            with torch.enable_grad():
                ref = self._evaluate(r, self.edge_index, shifts, model=self.eager_model)
                new = self._evaluate(r, self.edge_index, shifts, model=self.eager_model,
                                     pairs=(self.pair_rep, self.pair_of_edge))
            err = max(float((a - b).abs().max()) for a, b in zip(ref, new))
            tol, reason = self._tolerance(ref[1]), ''
        except Exception as exc:    # a block that uses the radial weights in a way this patch does not cover
            err, tol, reason = math.inf, 0.0, f' ({type(exc).__name__}: {exc})'
        self.pair_error = err
        if not math.isfinite(err) or err > tol:
            self.share_radial = False
            self.graph = None
            print(f'GPUMD-MACE: WARNING pair-shared radial weights change the results by {err:.3e}{reason}; '
                  f'the radial network of this model is evaluated on every edge (share_radial=off).', flush=True)
        else:
            print(f'GPUMD-MACE: pair-shared radial weights verified (max deviation {err:.1e}, '
                  f'{self.n_pairs} pairs for {self.n_edges} edges)', flush=True)

    def _check(self):
        if not bool(self.ok_flag):
            if not torch.equal(self.type_view, self.type_ref):
                raise ValueError('chemical identities changed during the run; this is not supported')
            raise FloatingPointError('MACE returned a nonfinite energy, force or virial')

    def _audit(self, index):
        with torch.no_grad():
            np.savez(f'mace_call_{index:06d}.npz', q=self.pos_view.T.cpu().numpy(), cell=self.cell_row.cpu().numpy(),
                     pbc=np.array(self.pbc), types=self.type_view.cpu().numpy(), energy=self.e_view.cpu().numpy(),
                     force=self.f_view.T.cpu().numpy(),
                     virial=self.v_view.T.cpu().numpy()[:, np.argsort(_VIRIAL_ORDER)].reshape(-1, 3, 3),
                     edge_count=self.n_edges)
