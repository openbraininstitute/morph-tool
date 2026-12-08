"""A utility module to get the soma surface as computed by NEURON."""
from pathlib import Path

import numpy as np
from morphio import SomaType
from morphio.mut import Morphology
from neurom import morphmath

# NEURON's import3d treats a NeuroMorpho 3-point soma as a sphere only if its length matches its
# diameter to within this relative tolerance (read_swc.hoc, neuromorph_3point_soma).
NEUROMORPHO_THREE_POINT_TOLERANCE = 0.01


def get_NEURON_surface(path):
    """Return the soma surface computed by the NEURON simulator.

    Requires NEURON and BluePyOpt, and a morphology file NEURON can read (SWC or ASC). NEURON's
    state is global to the process, so do not call this from several threads at once. Use
    :func:`get_NEURON_equivalent_surface` for the same value without NEURON.
    """
    try:
        # pylint: disable=import-outside-toplevel
        from bluepyopt.ephys import simulators, morphologies, models  # pylint: disable=import-error
    except ImportError as e:
        raise ImportError(
            'bluepyopt not installed; please use `pip install morph-tool[nrn]`') from e

    SIM = simulators.NrnSimulator()

    icell = models.CellModel('model', str(path), [], [])
    morph = morphologies.NrnFileMorphology(
        str(path), do_replace_axon=False, do_set_nseg=True)
    morph.instantiate(SIM, icell)
    # A soma longer than the nseg frequency (40 um) has several segments: sum all of them.
    soma_sections = icell.soma  # pylint: disable=no-member
    return sum(seg.area() for soma_sec in soma_sections for seg in soma_sec)


def _is_NEURON_sphere(soma):
    """Whether NEURON reads this NeuroMorpho 3-point soma as a sphere (read_swc.hoc)."""
    diameters = np.asarray(soma.diameters)
    if not np.all(diameters == diameters[0]):
        return False
    points = np.asarray(soma.points)
    length = np.linalg.norm(points[1:] - points[0], axis=1).sum()
    return abs(length / diameters[0] - 1) < NEUROMORPHO_THREE_POINT_TOLERANCE


def get_NEURON_equivalent_surface(morphology):
    """Return the soma surface NEURON would compute, without running NEURON.

    This follows how NEURON's import3d builds the soma, then sums the lateral areas of the
    resulting frusta:

    - a single point soma is a sphere;
    - a NeuroMorpho 3-point soma is a sphere when NEURON detects it as such, else a cylinder stack;
    - a stack of cylinders is used as is;
    - a contour is turned into a stack of cylinders along its major axis, as NEURON does.

    Contrary to :func:`get_NEURON_surface`, any format MorphIO reads is accepted (an H5 contour
    soma gives the value NEURON computes for the same morphology written as ASC) and it is safe to
    call from several threads.

    Args:
        morphology: a morphology file path, or a morphio.Morphology or morphio.mut.Morphology.
            It is not modified.

    Returns:
        The soma surface in um^2.
    """
    # pylint: disable=import-outside-toplevel,cyclic-import
    from morph_tool.converter import contour2centroid, contourcenter

    if isinstance(morphology, (str, Path)):
        morphology = str(morphology)
    soma = Morphology(morphology).soma
    points, diameters = np.asarray(soma.points), np.asarray(soma.diameters)

    if soma.type == SomaType.SOMA_SINGLE_POINT or (
            soma.type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS
            and _is_NEURON_sphere(soma)):
        return float(np.pi * diameters[0] ** 2)
    if soma.type == SomaType.SOMA_SIMPLE_CONTOUR:
        points, diameters = contour2centroid(*contourcenter(points))

    samples = np.column_stack((points, diameters / 2))
    if soma.type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS:
        # Both outer points are children of the middle (first) one: two cylinders from it.
        segments = [(samples[0], samples[1]), (samples[0], samples[2])]
    else:
        segments = zip(samples[:-1], samples[1:])
    return float(sum(morphmath.segment_area(segment) for segment in segments))
