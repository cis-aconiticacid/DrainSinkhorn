"""Preset mode must execute without visiting any runtime search, even backward."""

import pytest
import torch
from types import SimpleNamespace

from drainsinkhorn import DrainSinkhorn, DrainSinkhornConfig, SquaredEuclideanGeometry, solve
from drainsinkhorn._kernel_config import preset_for_properties


def gpu_profile(major, minor, sms, shared_kib):
    # Synthetic hardware metadata: CPU policy checks, not GPU measurements.
    return preset_for_properties(SimpleNamespace(
        major=major, minor=minor, multi_processor_count=sms,
        shared_memory_per_multiprocessor=shared_kib * 1024,
        shared_memory_per_block_optin=(shared_kib - 1) * 1024,
        regs_per_multiprocessor=65536))


def test_architecture_resources_shapes_and_active_width():
    a100 = gpu_profile(8, 0, 108, 164)
    ada = gpu_profile(8, 9, 24, 100)
    hopper = gpu_profile(9, 0, 132, 228)
    assert a100.name == "ampere-sm80"
    assert ada.name == "ada-sm89"
    assert hopper.name == "hopper-sm90"
    assert gpu_profile(12, 0, 80, 100).name == "generic"
    assert a100.lse_kwargs(17, 20)["BLOCK_M"] == 16
    assert a100.lse_kwargs(512, 512, 3, 64)["BLOCK_M"] == 64
    assert ada.lse_kwargs(512, 512, 3, 64)["BLOCK_M"] == 32
    assert a100.lse_kwargs(512, 512, 3, 1)["BLOCK_M"] == 16
    assert hopper.lse_kwargs(512, 512, 64, 64)["num_stages"] == 3
    assert ada.lse_kwargs(512, 512, 64, 64)["num_stages"] == 2
    assert hopper.lse_kwargs(512, 512, 64, 64, cached_dot=True)["num_stages"] == 2
    assert a100.lse_kwargs(512, 512, 3, 64)["BLOCK_K"] == 16
    assert a100.lse_kwargs(512, 512, 64, 64)["BLOCK_K"] == 32


def test_resource_budget_limits():
    from dataclasses import replace
    full = gpu_profile(8, 0, 108, 164)
    limited = replace(full, registers_per_sm=32768, shared_per_sm=65536,
                      shared_per_block=49152)
    normal = full.lse_kwargs(512, 512, 64, 64)
    small = limited.lse_kwargs(512, 512, 64, 64)
    assert small["BLOCK_N"] < normal["BLOCK_N"]
    assert small["num_stages"] < normal["num_stages"]


def test_torch25_missing_shared_memory_properties(monkeypatch):
    """CPU policy check using the attribute set observed on torch 2.5.1."""
    from drainsinkhorn import _kernel_config as config
    from triton import runtime

    props = SimpleNamespace(major=8, minor=0, multi_processor_count=108,
                            regs_per_multiprocessor=65536)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(runtime, "driver", SimpleNamespace(active=SimpleNamespace(
        utils=SimpleNamespace(get_device_properties=lambda index: {"max_shared_mem": 163 * 1024}))))
    config._preset_for_index.cache_clear()
    try:
        preset = config.preset_for_device("cuda:0")
        assert preset.shared_per_sm == preset.shared_per_block == 163 * 1024
        assert preset.separable_warps == 4
        assert preset.lse_kwargs(512, 512, 64, 128)["num_stages"] == 3
    finally:
        config._preset_for_index.cache_clear()


def test_dense_api_and_option_validation():
    c = torch.rand(8, 9)
    expected = solve(c, iterations=3).f
    actual = DrainSinkhorn(DrainSinkhornConfig(iterations=3, autotune=False))(c).f
    torch.testing.assert_close(actual, expected)
    with pytest.raises(TypeError, match="autotune"):
        solve(c, iterations=3, autotune="false")


@pytest.fixture
def no_search(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    triton = pytest.importorskip("triton")
    from drainsinkhorn import _geometry_consumer_triton as consumer
    from drainsinkhorn import _geometry_execution as execution

    def forbidden(*args, **kwargs):
        raise AssertionError("preset mode entered runtime parameter search")

    monkeypatch.setattr(triton.runtime.Autotuner, "run", forbidden)
    monkeypatch.setattr(consumer, "_select_channel_tile", forbidden)
    monkeypatch.setattr(execution.GeometryExecutionPlan, "_candidates", forbidden)
    torch.manual_seed(19)


def reference(x, y, steps=3, reg=0.3):
    c = (x.double()[:, :, None] - y.double()[:, None]).square().sum(-1)
    n, m = x.shape[1], y.shape[1]
    la, lb = -c.new_tensor(n).log(), -c.new_tensor(m).log()
    f, g = c.new_zeros(x.shape[:2]), c.new_zeros(y.shape[:2])
    for _ in range(steps):
        f = reg * (la - torch.logsumexp((g[:, None] - c) / reg, -1))
        g = reg * (lb - torch.logsumexp((f[:, :, None] - c) / reg, -2))
    plan = ((f[:, :, None] + g[:, None] - c) / reg).exp()
    return f, g, (plan * c).sum((-1, -2)), plan


@pytest.mark.cuda
@pytest.mark.parametrize("n,m,d", [(17, 23, 3), (65, 71, 3), (129, 137, 16), (129, 137, 64)])
def test_forward_and_lazy_apply_without_search(no_search, n, m, d):
    x = torch.randn(2, n, d, device="cuda") * .1
    y = torch.randn(2, m, d, device="cuda") * .1
    r = solve(SquaredEuclideanGeometry(x, y), reg=.3, iterations=3,
              autotune=False, geometry_execution="autotune")
    f, g, _, plan = reference(x, y)
    torch.testing.assert_close(r.f.double(), f, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(r.g.double(), g, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(r.apply(y).double(), plan @ y.double(), atol=3e-6, rtol=3e-5)
    assert r.execution_details["autotune"] is False
    assert r._cost.swapped().autotune is False


@pytest.mark.cuda
def test_active_width_changes_launch_without_changing_results(no_search):
    from drainsinkhorn import prepare_geometry
    from drainsinkhorn._geometry_triton import geometry_lse_update_prepared
    from drainsinkhorn._kernel_config import preset_for_device
    x = torch.randn(64, 129, 3, device="cuda") * .1
    y = torch.randn(64, 137, 3, device="cuda") * .1
    p = prepare_geometry(x, y, autotune=False)
    policy = preset_for_device(x.device)
    assert policy.lse_kwargs(129, 137, 3, 64)["BLOCK_M"] > policy.lse_kwargs(129, 137, 3, 1)["BLOCK_M"]
    g = x.new_zeros((64, 137))
    loga = x.new_full((64, 129), -torch.tensor(129.).log().item())
    eps = x.new_full((64,), .3)
    full, active = torch.empty_like(loga), torch.zeros_like(loga)
    geometry_lse_update_prepared(p, g, loga, eps, full)
    geometry_lse_update_prepared(p, g, loga, eps, active, torch.tensor([7], device="cuda"))
    torch.testing.assert_close(active[7], full[7], atol=3e-6, rtol=3e-5)


@pytest.mark.cuda
def test_checkpoint_backward_preserves_preset(no_search):
    from drainsinkhorn import prepare_geometry
    x = (torch.randn(2, 65, 3, device="cuda") * .1).requires_grad_()
    y = (torch.randn(2, 71, 3, device="cuda") * .1).requires_grad_()
    p = prepare_geometry(x, y, autotune=False)
    # Omitted option must inherit the prepared state, including checkpoint replay.
    r = solve(p, reg=.3, iterations=3)
    observed = torch.autograd.grad(r.compute_transport_cost().sum(), (x, y))
    expected = torch.autograd.grad(reference(x, y)[2].sum(), (x, y))
    for got, want in zip(observed, expected):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("layout", [None, "padded", "ragged"])
def test_variable_size_paths(no_search, layout):
    jobs = [SquaredEuclideanGeometry(torch.randn(n, 3, device="cuda") * .1,
                                    torch.randn(m, 3, device="cuda") * .1)
            for n, m in [(17, 23), (19, 27)]]
    r = solve(jobs, reg=.3, iterations=3, autotune=False, specialization=layout)
    for i, job in enumerate(jobs):
        f, g, _, _ = reference(job.x[None], job.y[None])
        torch.testing.assert_close(r.f[i].double(), f[0], atol=3e-6, rtol=3e-5)
        assert r._cost[i].autotune is False


@pytest.mark.cuda
def test_separable_and_warm_start(no_search):
    axis = torch.linspace(0, .2, 4, device="cuda")
    x = torch.cartesian_prod(axis, axis)[None].expand(2, -1, -1)
    geometry = SquaredEuclideanGeometry(x, x, grid_shapes=((4, 4), (4, 4)))
    r = solve(geometry, reg=.3, iterations=3, geometry_execution="separable", autotune=False)
    torch.testing.assert_close(r.f.double(), reference(x, x)[0], atol=3e-6, rtol=3e-5)
    points = torch.cat((x, torch.zeros_like(x[..., :1])), -1)
    zero = points.new_zeros(points.shape[:2])
    warm = solve(SquaredEuclideanGeometry(points, points), reg=.3, max_iter=20,
                 check_every=2, initial_potentials=(zero, zero), autotune=False)
    assert warm.converged.all()


@pytest.mark.cuda
def test_jvp_without_search(no_search):
    from drainsinkhorn import transport_cost_jvp
    x = torch.randn(2, 17, 3, device="cuda") * .1
    y = torch.randn(2, 23, 3, device="cuda") * .1
    tx, ty = torch.randn_like(x), torch.randn_like(y)
    value, tangent = transport_cost_jvp(SquaredEuclideanGeometry(x, y),
        tx[..., None], ty[..., None], reg=.3, iterations=3, autotune=False)
    expected, deriv = torch.autograd.functional.jvp(
        lambda xx, yy: reference(xx, yy)[2], (x, y), (tx, ty))
    torch.testing.assert_close(value.double(), expected, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(tangent[:, 0].double(), deriv, atol=3e-5, rtol=3e-4)


@pytest.mark.cuda
def test_prepared_graphs_without_search(no_search):
    from drainsinkhorn import prepare_geometry_solve, prepare_geometry_training
    x = torch.randn(2, 17, 3, device="cuda") * .1
    y = torch.randn(2, 23, 3, device="cuda") * .1
    geom = SquaredEuclideanGeometry(x, y)
    plan = prepare_geometry_solve(geom, reg=.3, iterations=3, autotune=False)
    torch.testing.assert_close(plan().f.double(), reference(x, y)[0], atol=3e-6, rtol=3e-5)
    train = prepare_geometry_training(geom, reg=.3, iterations=3,
                                     history_policy="checkpoint", autotune=False)
    xx, yy = x.requires_grad_(), y.requires_grad_()
    r = train(xx, yy)
    actual = torch.autograd.grad(r.compute_transport_cost().sum(), (xx, yy))
    expected = torch.autograd.grad(reference(xx, yy)[2].sum(), (xx, yy))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-4)


@pytest.mark.cuda
def test_adaptive_backward_and_implicit_without_search(no_search):
    x = (torch.randn(2, 65, 3, device="cuda") * .1).requires_grad_()
    y = (torch.randn(2, 71, 3, device="cuda") * .1).requires_grad_()
    for mode in ("unroll", "implicit"):
        r = solve(SquaredEuclideanGeometry(x, y), reg=.3, max_iter=20,
                  check_every=2, tol=1e-5, grad=mode, autotune=False)
        assert r.converged.all()
        gradients = torch.autograd.grad(r.compute_transport_cost().sum(), (x, y))
        assert all(torch.isfinite(t).all() for t in gradients)


@pytest.mark.cuda
def test_shared_rhs_without_search(no_search):
    from drainsinkhorn import prepare_geometry
    from drainsinkhorn._geometry_triton import geometry_lse_update_prepared
    x = torch.randn(1, 33, 3, device="cuda").expand(3, -1, -1) * .1
    y = torch.randn(1, 41, 3, device="cuda").expand(3, -1, -1) * .1
    # Explicitly retain broadcast strides after scaling.
    x, y = x[:1].expand_as(x), y[:1].expand_as(y)
    p = prepare_geometry(x, y, shared_source=True, autotune=False)
    other = torch.zeros(3, 41, device="cuda")
    loga = torch.full((3, 33), -torch.tensor(33.).log().item(), device="cuda")
    eps = torch.full((3,), .3, device="cuda")
    out, reference_out = torch.empty_like(loga), torch.empty_like(loga)
    geometry_lse_update_prepared(p, other, loga, eps, out, _shared_rhs=2)
    geometry_lse_update_prepared(p, other, loga, eps, reference_out)
    torch.testing.assert_close(out, reference_out, atol=3e-6, rtol=3e-5)
