"""The soma surface computed without NEURON matches the one NEURON computes."""
import logging
import sys
import threading
from pathlib import Path

import morphio
import numpy as np
import numpy.testing as npt
import pytest
from morphio.mut import Morphology

from morph_tool import converter, neuron_surface, soma
from morph_tool.converter import convert
from morph_tool.neuron_surface import get_NEURON_surface
from morph_tool.soma import get_NEURON_equivalent_surface

DATA = Path(__file__).parent / 'data'
SOMA = DATA / 'soma_surface'

# Soma surfaces computed by NEURON 9.0.2 (get_NEURON_surface, summed over all soma segments). An H5
# morphology was written as ASC (without perimeters) for NEURON to read it.
NEURON_SURFACES = [
    # One per rule NEURON's import3d applies to build the soma.
    (SOMA / 'single_point.swc', 314.159265),  # sphere
    (SOMA / 'neuromorpho_three_point.swc', 314.159265),  # NeuroMorpho 3-point soma: sphere
    (SOMA / 'three_point_not_sphere.swc', 345.575192),  # length != diameter: two cylinders
    # a neurite on an outer point: two cylinders, though the length is the diameter within 1%
    (SOMA / 'three_point_neurite_on_outer.swc', 316.672537),
    (SOMA / 'cylinder_stack.swc', 313.272878),  # stack of cylinders
    (SOMA / 'soma_branching_at_root.swc', 446.314262),  # each point joined to its parent
    (SOMA / 'soma_bifurcation.swc', 457.434643),  # MorphIO cannot read it
    (SOMA / 'round_contour.asc', 588.993028),  # contour: stack along the major axis
    (SOMA / 'tilted_contour.asc', 594.841313),  # major axis not along x or y
    (SOMA / 'tilted_contour.h5', 594.841319),
    (SOMA / 'long_contour.asc', 4681.742616),  # longer than 40 um: several NEURON segments
    (SOMA / 'z_step_contour.asc', 397.999926),  # consecutive points differing only in z
    # Reconstructions.
    (DATA / 'neuron.asc', 476.050405),
    (DATA / 'tkb061126a4_ch0_cc2_h_zk_60x_1.asc', 476.050405),
    (DATA / 'tkb061126a4_ch0_cc2_h_zk_60x_1.h5', 476.050411),
    (DATA / 'tkb061126a4_ch0_cc2_h_zk_60x_1.swc', 476.050401),
    (DATA / 'astrocyte.h5', 187.315677),
    (DATA / 'amira_cell.asc', 38.960314),
    (DATA / 'apical_test.swc', 113.097336),
    (DATA / 'apical_test.h5', 0.0671243614),
    (DATA / 'simple.asc', 0.0671243606),
    (DATA / 'simple.h5', 0.0671243614),
    (DATA / 'simple.swc', 12.566371),
    (DATA / 'two_axons.asc', 4.436238),  # closed contour (last point repeats the first)
]
IDS = [path.name for path, _ in NEURON_SURFACES]


def _NEURON_readable(path, tmp_path):
    """The path of the morphology in a format NEURON reads (H5 is written as ASC)."""
    if path.suffix != '.h5':
        return path
    morphology = Morphology(path)
    for section in morphology.iter():
        section.perimeters = []
    asc = tmp_path / f'{path.stem}.asc'
    morphology.write(asc)
    return asc


def _NEURON_soma_points(path):
    """The soma points and diameters NEURON builds from the morphology."""
    # pylint: disable=import-outside-toplevel
    from bluepyopt.ephys import models, morphologies, simulators
    sim = simulators.NrnSimulator()
    icell = models.CellModel('model', str(path), [], [])
    morphologies.NrnFileMorphology(str(path), do_replace_axon=False).instantiate(sim, icell)
    h, soma = sim.neuron.h, icell.soma[0]
    points = np.array([[h.x3d(i, sec=soma), h.y3d(i, sec=soma), h.z3d(i, sec=soma),
                        h.diam3d(i, sec=soma)] for i in range(int(h.n3d(sec=soma)))])
    return points[:, :3], points[:, 3]


@pytest.mark.parametrize('path, expected', NEURON_SURFACES, ids=IDS)
def test_equals_NEURON_reference(path, expected):
    npt.assert_allclose(get_NEURON_equivalent_surface(path), expected, rtol=1e-6)


@pytest.mark.parametrize('path, _', NEURON_SURFACES, ids=IDS)
def test_equals_NEURON(path, _, tmp_path):
    """Compare with NEURON itself, so a NEURON change shows here."""
    pytest.importorskip('bluepyopt')
    npt.assert_allclose(get_NEURON_equivalent_surface(path),
                        get_NEURON_surface(_NEURON_readable(path, tmp_path)), rtol=1e-6)


def test_interpolate_equals_NEURON():
    """As NEURON's Vector.interpolate, also at repeated values (where np.interp differs)."""
    neuron = pytest.importorskip('neuron')
    rng = np.random.default_rng(0)
    for _ in range(200):
        xp = np.sort(rng.integers(0, 8, size=12)).astype(float)
        fp = rng.normal(size=12)
        x = np.sort(np.concatenate((rng.uniform(-1, 9, size=20), xp)))
        expected = neuron.h.Vector()
        expected.interpolate(neuron.h.Vector(x), neuron.h.Vector(xp), neuron.h.Vector(fp))
        npt.assert_allclose(soma.interpolate(x, xp, fp), np.array(expected), rtol=0, atol=1e-12)


@pytest.mark.parametrize('name', ['soma_branching_at_root.swc', 'three_point_neurite_on_outer.swc'])
def test_SWC_morphology_object_ignores_parents(name):
    """MorphIO does not keep the soma parents: only the file path gives NEURON's value."""
    path = SOMA / name
    assert not np.isclose(get_NEURON_equivalent_surface(morphio.Morphology(path)),
                          get_NEURON_equivalent_surface(path), rtol=1e-3)


@pytest.mark.parametrize('name', ['neuron.asc', 'amira_cell.asc', 'two_axons.asc',
                                  'soma_surface/tilted_contour.asc',
                                  'soma_surface/long_contour.asc',
                                  'soma_surface/z_step_contour.asc'])
def test_contour_to_cylinders_equals_NEURON(name):
    """A contour soma becomes the same stack of cylinders as in NEURON."""
    pytest.importorskip('bluepyopt')
    morphology = Morphology(DATA / name)
    soma.contour_to_cylinders(morphology)
    points, diameters = _NEURON_soma_points(DATA / name)
    npt.assert_allclose(morphology.soma.points, points, atol=1e-4)
    npt.assert_allclose(morphology.soma.diameters, diameters, atol=1e-4)


@pytest.mark.parametrize('name', ['simple3.asc', 'synthesized_cell.asc'])
def test_contour_with_edge_normal_to_major_axis(name):
    """Where a contour edge is normal to the major axis, only a valid surface can be checked.

    The points of that edge are at the same position along the axis up to round-off, so which are
    kept, and the surface, depend on the eigen solver and BLAS library (for NEURON too): changing
    the last bit of the axis moves the surface of simple3.asc by 10%, and it differs from NEURON's
    by 7% to 19% depending on the platform.
    """
    surface = get_NEURON_equivalent_surface(DATA / name)
    assert np.isfinite(surface)
    assert surface > 0


def test_accepts_morphologies():
    path = DATA / 'neuron.asc'
    expected = get_NEURON_equivalent_surface(path)
    mutable = Morphology(path)
    points = mutable.soma.points.copy()

    assert get_NEURON_equivalent_surface(morphio.Morphology(path)) == expected
    assert get_NEURON_equivalent_surface(mutable) == expected
    assert get_NEURON_equivalent_surface(str(path)) == expected
    npt.assert_array_equal(mutable.soma.points, points)


@pytest.fixture
def no_NEURON(monkeypatch):
    """Make NEURON and BluePyOpt unavailable, as if they were not installed."""
    def fail(*_):
        raise AssertionError('NEURON must not be used')
    monkeypatch.setattr(neuron_surface, 'get_NEURON_surface', fail)
    monkeypatch.setitem(sys.modules, 'neuron', None)
    monkeypatch.setitem(sys.modules, 'bluepyopt', None)


@pytest.mark.usefixtures('no_NEURON')
@pytest.mark.parametrize('output', ['out.asc', 'out.h5', 'out.swc'])
def test_convert_logs_surfaces_without_NEURON(output, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=converter.__name__)
    input_file = DATA / 'tkb061126a4_ch0_cc2_h_zk_60x_1.swc'

    convert(input_file, tmp_path / output)

    record = next(r for r in caplog.records if 'before conversion' in r.getMessage())
    before, after = record.args
    npt.assert_allclose(before, 476.050401, rtol=1e-6)
    # The logged value comes from the converted morphology in memory (single precision), the
    # file is read in double precision.
    npt.assert_allclose(after, get_NEURON_equivalent_surface(tmp_path / output), rtol=1e-9)


def test_convert_skips_surfaces_if_not_logged(monkeypatch, tmp_path, caplog):
    def fail(*_):
        raise AssertionError('computed for a log message that is not emitted')
    monkeypatch.setattr(converter, '_log_soma_surfaces', fail)
    caplog.set_level(logging.WARNING, logger=converter.__name__)

    convert(DATA / 'simple.swc', tmp_path / 'out.asc')


@pytest.mark.parametrize('input_name, output, expected', [
    ('neuron.asc', 'out.h5', 0),
    ('neuron.asc', 'out.swc', 1),
    ('simple.swc', 'out.asc', 0),
])
def test_contour_conversion_logged_once(input_name, output, expected, tmp_path, caplog):
    """Computing the surface converts a copy of the soma: that must not be logged."""
    caplog.set_level(logging.INFO, logger='morph_tool')

    convert(DATA / input_name, tmp_path / output, ensure_NRN_area=True)

    messages = [r.getMessage() for r in caplog.records]
    assert messages.count('Converting soma contour into a stack of cylinders') == expected


@pytest.mark.usefixtures('no_NEURON')
def test_convert_ensure_NRN_area_without_NEURON(tmp_path):
    convert(DATA / 'simple.swc', tmp_path / 'out.asc', ensure_NRN_area=True)
    # simple.swc is a sphere of radius 1; the search stops within 1e-2 of the radius.
    npt.assert_allclose(get_NEURON_equivalent_surface(tmp_path / 'out.asc'), 4 * np.pi, rtol=1e-2)


def test_convert_in_threads(tmp_path, caplog):
    """NEURON's state is global to the process: conversions running in threads crashed it."""
    errors = []

    def run(i):
        try:
            for ext in ('asc', 'h5'):
                convert(DATA / 'tkb061126a4_ch0_cc2_h_zk_60x_1.swc', tmp_path / f'{i}.{ext}')
        except Exception as e:  # pylint: disable=broad-exception-caught
            errors.append(e)

    caplog.set_level(logging.INFO, logger=converter.__name__)
    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
