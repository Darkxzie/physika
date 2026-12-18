"""Physical regression checks for the compiled rotating-water tutorial."""
from pathlib import Path

import pytest
import torch

from physika.codegen import from_ast_to_torch
from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.units import dim_analysis
from physika.utils.ast_utils import build_unified_ast

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tutorials' / 'rotating_shallow_water.phyk'


def compile_source(source):
    """Compile source through the same elaboration path as the CLI."""
    symbol_table.clear()
    lexer.lexer.lineno = 1
    ast = build_unified_ast(parser.parse(source, lexer=lexer), symbol_table)
    elab = Elab(mk_builtin_env())
    resolved = elab.elaborate(ast)
    signatures: dict = {}
    dim_analysis(ast, elab.state.env, signatures)
    code = from_ast_to_torch(ast,
                             print_code=False,
                             resolved_bodies=resolved.get('resolved_bodies'),
                             resolved_methods=resolved.get('resolved_methods'),
                             resolved_program=resolved.get('resolved_program'),
                             resolved_program_fvar_names=resolved.get(
                                 'resolved_program_fvar_names'),
                             cic_env=elab.state.env,
                             func_sigs=signatures)
    return code


@pytest.fixture(scope='module')
def solver():
    """Execute the complete compiled native forward and learning program."""
    code = compile_source(SOURCE.read_text(encoding='utf-8'))
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        namespace: dict = {}
        exec(compile(code, str(SOURCE), 'exec'), namespace)
        yield namespace
    finally:
        torch.set_default_dtype(previous_dtype)


def test_lake_at_rest(solver):
    q = torch.zeros((3, 5, 7), dtype=torch.float64)
    q[0] = 1.2
    result = solver['rhs'](q, 1.4, 3.0, 0.2, 0.3)
    torch.testing.assert_close(result, torch.zeros_like(q), atol=0, rtol=0)


def test_rhs_against_indexed_face_formula(solver):
    """A rectangular grid and unequal spacings expose swapped axes."""
    generator = torch.Generator().manual_seed(17)
    q = torch.rand((3, 4, 7), generator=generator, dtype=torch.float64)
    q[0] += 1.0
    q[1:] -= 0.5
    g, f, dx, dy = 1.3, -2.1, 0.2, 0.13
    expected = torch.zeros_like(q)

    def flux(state, axis):
        h, hu, hv = state
        u, v = hu / h, hv / h
        pressure = 0.5 * g * h * h
        if axis == 0:
            return torch.stack((hu, hu * u + pressure, hu * v))
        return torch.stack((hv, hv * u, hv * v + pressure))

    def face(left, right, axis):
        speed = max(
            abs(left[axis + 1] / left[0]) + (g * left[0]).sqrt(),
            abs(right[axis + 1] / right[0]) + (g * right[0]).sqrt())
        average_flux = 0.5 * (flux(left, axis) + flux(right, axis))
        diffusion = 0.5 * speed * (right - left)
        return average_flux - diffusion

    for i in range(4):
        for j in range(7):
            here = q[:, i, j]
            right = face(here, q[:, (i + 1) % 4, j], 0)
            left = face(q[:, (i - 1) % 4, j], here, 0)
            top = face(here, q[:, i, (j + 1) % 7], 1)
            bottom = face(q[:, i, (j - 1) % 7], here, 1)
            expected[:, i, j] = -(right - left) / dx - (top - bottom) / dy
            expected[1, i, j] += f * here[2]
            expected[2, i, j] -= f * here[1]
    actual = solver['rhs'](q, g, f, dx, dy)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize('f', [-2.0, 0.0, 2.0])
def test_uniform_inertial_oscillation(solver, f):
    q = torch.zeros((3, 3, 4), dtype=torch.float64)
    q[0], q[1], q[2] = 1.2, 0.12, -0.06
    dt, steps = 0.005, 100
    for _ in range(steps):
        q = solver['rk3_step'](q, 1.0, f, 0.2, 0.3, dt)
    angle = torch.tensor(f * dt * steps, dtype=q.dtype)
    expected_hu = 0.12 * angle.cos() - 0.06 * angle.sin()
    expected_hv = -0.12 * angle.sin() - 0.06 * angle.cos()
    torch.testing.assert_close(q[0], torch.full_like(q[0], 1.2))
    torch.testing.assert_close(q[1],
                               expected_hu.expand_as(q[1]),
                               atol=1e-8,
                               rtol=0)
    torch.testing.assert_close(q[2],
                               expected_hv.expand_as(q[2]),
                               atol=1e-8,
                               rtol=0)


def test_domain_momentum_balance(solver):
    q = torch.rand((3, 5, 7), dtype=torch.float64)
    q[0] += 1.0
    residual = solver['rhs'](q, 1.0, 3.0, 0.2, 0.3)
    expected = torch.stack((q[0].sum() * 0, 3 * q[2].sum(), -3 * q[1].sum()))
    torch.testing.assert_close(residual.sum(dim=(1, 2)),
                               expected,
                               atol=1e-12,
                               rtol=1e-12)


def test_example_mass_and_stage_diagnostics(solver):
    q = solver['initial'].clone()
    for _ in range(200):
        q1 = q + 0.003 * solver['rhs'](q, 1.0, 5.0, 1 / 24, 1 / 24)
        q2 = 0.75 * q + 0.25 * (q1 + 0.003 * solver['rhs']
                                (q1, 1.0, 5.0, 1 / 24, 1 / 24))
        updated = solver['rk3_step'](q, 1.0, 5.0, 1 / 24, 1 / 24, 0.003)
        for stage in (q, q1, q2, updated):
            assert torch.isfinite(stage).all()
            h, hu, hv = stage
            assert h.min() > 0
            c = h.sqrt()
            courant = 0.003 * 24 * ((abs(hu / h) + c).max() +
                                    (abs(hv / h) + c).max())
            # Regression threshold for this example, not a stability theorem.
            assert courant < 0.2
        q = updated
    assert abs((q[0] - solver['initial'][0]).mean()) < 1e-12
    torch.testing.assert_close(q, solver['final'], atol=0, rtol=0)


@pytest.mark.parametrize('f', [0.0, 5.0])
def test_energy_and_vorticity_diagnostics(solver, f):
    """Regression values for this coarse example, not physical invariants."""
    q0 = solver['initial']
    q = q0.clone()
    for _ in range(200):
        q = solver['rk3_step'](q, 1.0, f, 1 / 24, 1 / 24, 0.003)

    def energy(state):
        h, hu, hv = state
        return ((hu**2 + hv**2) / (2 * h) + 0.5 * (h - 1)**2).mean()

    ratio = float(energy(q) / energy(q0))
    assert 0.113 < ratio < 0.115
    h, hu, hv = q
    u, v = hu / h, hv / h
    dvdx = (torch.roll(v, -1, 0) - torch.roll(v, 1, 0)) * 12
    dudy = (torch.roll(u, -1, 1) - torch.roll(u, 1, 1)) * 12
    vorticity = dvdx - dudy
    maximum = float(vorticity.abs().max())
    if f == 0:
        # This persists in float64: do not describe it as mere roundoff.
        assert 2e-6 < maximum < 3e-6
    else:
        assert 0.012 < maximum < 0.013
        assert float(vorticity[11:13, 11:13].mean()) < -0.012


def test_full_tutorial_listing_matches_source():
    rst = (ROOT / 'docs/tutorials/rotating_shallow_water.rst').read_text(
        encoding='utf-8')
    full = rst.split('Full code\n---------\n', 1)[1]
    block = full.split('.. code-block:: text\n\n', 1)[1]
    lines = []
    for line in block.splitlines():
        if line and not line.startswith('   '):
            break
        lines.append(line[3:] if line else '')
    assert '\n'.join(lines).strip() == SOURCE.read_text(
        encoding='utf-8').strip()
