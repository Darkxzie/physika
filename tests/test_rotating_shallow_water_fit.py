"""Checks for learning in the compiled Physika source, not a Python fitter."""
import pytest
import torch

from tests import test_rotating_shallow_water as water
from tests.test_rotating_shallow_water import SOURCE, compile_source

solver = water.solver


def scalar(value):
    return float(torch.as_tensor(value).detach())


def check_recovery(namespace):
    initial = scalar(namespace['initial_loss'])
    final = scalar(namespace['final_loss'])
    recovered = scalar(namespace['learned_f'])
    assert final < initial * 1e-12
    assert abs(recovered - 5.0) < 1e-6
    print(f'native fit: initial={initial:.16g}, final={final:.16g}, '
          f'f={recovered:.16g}')


def test_native_learning_reduces_loss(solver):
    assert 'learned_f' in solver, 'The Physika program must fit f itself'
    check_recovery(solver)
    assert not solver['observed'].requires_grad
    assert solver['fit_initial'].dtype == torch.float64


def test_native_gradient_matches_nonzero_finite_difference(solver):
    loss = solver['fit_loss']
    gradient = solver['compute_grad'](loss, torch.tensor(2.0))
    epsilon = 1e-4
    finite_difference = (loss(2.0 + epsilon) - loss(2.0 - epsilon)) / (2 *
                                                                       epsilon)
    assert abs(scalar(finite_difference)) > 1e-4
    assert abs(scalar(gradient)) > 1e-4
    torch.testing.assert_close(gradient,
                               finite_difference,
                               rtol=2e-5,
                               atol=1e-10)
    print(f'gradient={scalar(gradient):.16g}, '
          f'finite_difference={scalar(finite_difference):.16g}')


@pytest.mark.parametrize('start', [-2.0, 8.0])
def test_native_loop_alternative_starts(start):
    # Change the native input only; compile and execute its actual update loop.
    source = SOURCE.read_text(encoding='utf-8').replace(
        'learned_f: ℝ = 2.0', f'learned_f: ℝ = {start}')
    code = compile_source(source)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        namespace = {}
        exec(compile(code, str(SOURCE), 'exec'), namespace)
        print(f'start={start}')
        check_recovery(namespace)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('f', [-2.0, 5.0, 8.0])
def test_inverse_experiment_stage_safety(solver, f):
    q = solver['fit_initial'].clone()
    minimum, maximum = float('inf'), 0.0
    dt, dx = 0.003, 1 / 12
    for _ in range(40):
        q1 = q + dt * solver['rhs'](q, 1.0, f, dx, dx)
        q2 = 0.75 * q + 0.25 * (q1 + dt * solver['rhs'](q1, 1.0, f, dx, dx))
        updated = solver['rk3_step'](q, 1.0, f, dx, dx, dt)
        for stage in (q, q1, q2, updated):
            assert torch.isfinite(stage).all()
            h, hu, hv = stage
            minimum = min(minimum, scalar(h.min()))
            courant = dt / dx * ((abs(hu / h) + h.sqrt()).max() +
                                 (abs(hv / h) + h.sqrt()).max())
            maximum = max(maximum, scalar(courant))
        q = updated
    assert minimum > 0
    assert maximum < 0.1
    assert abs(f) * dt < 0.025
    print(f'f={f}: minimum_depth={minimum:.12g}, '
          f'maximum_courant={maximum:.12g}')
