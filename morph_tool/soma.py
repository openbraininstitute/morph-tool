"""Soma conversions and the soma surface as NEURON computes it.

``contourcenter``, ``get_sides``, ``make_convex`` and ``contour2centroid`` port how NEURON's
import3d turns a soma contour into a stack of cylinders (``lib/hoc/import3d/import3d_sec.hoc`` and
``import3d_gui.hoc``, checked against NEURON 9.0.2): keep them identical to NEURON.
"""
import logging
from pathlib import Path

import numpy as np
from morphio import SomaType
from morphio.mut import Morphology
from neurom import morphmath
from scipy.optimize import minimize_scalar

from morph_tool.exceptions import MorphToolException

L = logging.getLogger(__name__)

# NEURON's import3d treats a NeuroMorpho 3-point soma as a sphere only if its length matches its
# diameter to within this relative tolerance (read_swc.hoc, neuromorph_3point_soma).
NEUROMORPHO_THREE_POINT_TOLERANCE = 0.01


def contourcenter(xyz):
    """Python implementation of NEURON code lib/hoc/import3d/import3d_sec.hoc."""
    POINTS = 101

    points = np.vstack((np.diff(xyz[:, :2], axis=0), xyz[0, :2]))
    perim = np.cumsum(np.hstack(((0, ), np.linalg.norm(points, axis=1))))[:-1]

    d = np.linspace(0, perim[-1], POINTS)
    new_xyz = np.zeros((POINTS, 3))
    for i in range(3):
        new_xyz[:, i] = np.interp(x=d, xp=perim, fp=xyz[:, i])

    mean = np.mean(new_xyz, axis=0)

    return mean, new_xyz


def get_sides(points, major, minor):
    """Circular permutation of the points.

    So that the point with the largest coordinate along the major axis becomes the last point
    ``tobj = major.c.mul(d.x[i])``  ###### unneeded? line 1191
    """
    major_coord, minor_coord = np.dot(points, major), np.dot(points, minor)

    imax = np.argmax(major_coord)
    # pylint: disable=invalid-unary-operand-type
    major_coord, minor_coord = (np.roll(major_coord, -imax),
                                np.roll(minor_coord, -imax))

    imin = np.argmin(major_coord)

    sides = [major_coord[:imin][::-1], major_coord[imin:]]
    rads = [minor_coord[:imin][::-1], minor_coord[imin:]]
    return sides, rads


def make_convex(sides, rads):
    """Keep only the points along which each side's major coordinate strictly increases.

    Like NEURON, walk each side from its end and drop a point that is not greater than the one
    before it.
    """
    def convex_idx(m):
        """Return the mask of the elements of m that NEURON keeps."""
        kept = list(range(len(m)))
        j = len(kept) - 1
        while j > 0:
            if m[kept[j]] <= m[kept[j - 1]]:
                del kept[j]
                if j != len(kept):
                    j += 1
            j -= 1
        idx = np.zeros(len(m), dtype=bool)
        idx[kept] = True
        return idx

    for i_side in [0, 1]:
        ci = convex_idx(sides[i_side])
        sides[i_side] = sides[i_side][ci]
        rads[i_side] = rads[i_side][ci]

    return sides, rads


def contour2centroid(mean, points):
    """This follows the function in lib/hoc/import3d/import3d_gui.hoc.

    Most of the comments are from there, so if you want to follow along, it should
    break up the function the same way.
    """
    # find the major axis of the ellipsoid that best fits the shape
    # assuming (falsely in general) that the center is the mean

    points = points - mean
    eigen_values, eigen_vectors = np.linalg.eigh(np.dot(points.T, points))

    idx = np.argmax(eigen_values)
    major = eigen_vectors[:, idx]
    # As NEURON does: the major axis points in the direction of its largest component
    if major[np.argmax(np.abs(major))] < 0:
        major = -major
    # minor is normal and in xy plane
    idx = 3 - np.argmin(eigen_values) - np.argmax(eigen_values)
    minor = eigen_vectors[:, idx]
    minor[2] = 0
    minor /= np.linalg.norm(minor)

    sides, rads = get_sides(points, major, minor)
    sides, rads = make_convex(sides, rads)

    tobj = np.sort(np.hstack(sides))
    new_major_coord = np.linspace(tobj[1], tobj[-2], 21)
    rads[0] = np.interp(new_major_coord, sides[0], rads[0])
    rads[1] = np.interp(new_major_coord, sides[1], rads[1])

    points = major * new_major_coord[:, np.newaxis] + mean
    diameters = np.abs(rads[0] - rads[1])

    # avoid 0 diameter ends
    diameters[0] = np.mean(diameters[:2])
    diameters[-1] = np.mean(diameters[-2:])

    return points, diameters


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

    Contrary to :func:`morph_tool.neuron_surface.get_NEURON_surface`, any format MorphIO reads is
    accepted (an H5 contour soma gives the value NEURON computes for the same morphology written
    as ASC) and it is safe to call from several threads.

    The value can differ from NEURON's for:

    - a contour with an edge normal to its major axis: the points of that edge are at the same
      position along the axis up to round-off, so which ones are kept, and the surface, depend on
      the eigen solver (NEURON's too), the BLAS library and the platform;
    - an SWC soma that branches at its first point: MorphIO reads it as a stack of cylinders and
      does not keep the parents of its points, so they are joined in file order;
    - a NeuroMorpho 3-point soma with a neurite on an outer point: NEURON then does not read it as
      a sphere, but MorphIO does not keep where neurites attach to the soma. The length tolerance
      of the rule bounds the error to about 1%.

    Args:
        morphology: a morphology file path, or a morphio.Morphology or morphio.mut.Morphology.
            It is not modified.

    Returns:
        The soma surface in um^2.
    """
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


def _create_contour(radius, point_count=20, line_width=0.25):
    """Create a contour from an origin and radius.

    Note: The contour is created in the xy plan.

    within the corpus of ASC files, the mean is 0.21 for the diameter.
    this diameter is used for displaying the width of the contour line in
    Neurolucida, and 0.25 seems to be a nice display value
    """
    points = np.zeros((point_count, 3))
    phase = 2 * np.pi / point_count * np.arange(point_count)
    points[:, 0] = radius * np.sin(phase)
    points[:, 1] = radius * np.cos(phase)
    diameters = np.repeat(line_width, point_count)

    return points, diameters


def cylinder_to_cylindrical_contour(neuron):
    """We convert the cylinder into a circular contour that represents the same sphere."""
    L.info('Converting 3 point soma to spherical soma with same surface')
    assert neuron.soma_type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS
    radius = neuron.soma.diameters[0] / 2.
    points, diameters = _create_contour(radius)
    origin = neuron.soma.points[0]
    neuron.soma.points = points + origin
    neuron.soma.diameters = diameters
    neuron.soma.type = SomaType.SOMA_SIMPLE_CONTOUR


def cylinder_stack_to_cylindrical_contour(neuron):
    """Convert the cylinder into a simple contour that represents the same sphere."""
    L.info('Converting soma stack of cylinders into a contour in the XY plane')
    assert neuron.soma_type == SomaType.SOMA_CYLINDERS

    direction = neuron.soma.points[-1] - neuron.soma.points[0]
    i = 2
    while np.isclose(direction, 0).all():
        if i > len(neuron.soma.points):
            msg = "Can not convert SOMA_CYLINDERS if all points are equal"
            raise MorphToolException(msg)
        direction = neuron.soma.points[-i] - neuron.soma.points[0]
        i = i + 1

    # 90 degree rotation along Z axis
    orthogonal = np.array([direction[1], -direction[0], 0])
    norm = np.linalg.norm(orthogonal)
    if abs(norm) < 1e-10:
        # if we can't rotate along Z, we do along X
        orthogonal = np.array([0, direction[2], -direction[1]])
        norm = np.linalg.norm(orthogonal)

    orthogonal /= norm
    orthogonal = np.repeat(
        orthogonal[np.newaxis, :], len(neuron.soma.points), axis=0)
    contour_side1 = neuron.soma.points + (orthogonal.T * neuron.soma.diameters / 2.).T
    contour_side2 = neuron.soma.points - (orthogonal.T * neuron.soma.diameters / 2.).T
    contour_side2 = contour_side2[::-1]

    neuron.soma.points = np.vstack((contour_side1, contour_side2))
    neuron.soma.diameters = [0] * len(neuron.soma.points)
    neuron.soma.type = SomaType.SOMA_SIMPLE_CONTOUR


def single_point_sphere_to_circular_contour(neuron, ensure_NRN_area=False):
    """Single point soma to contour soma.

    Transform a single point soma that represents a sphere into a circular contour that represents
    the same sphere.

    With ensure_NRN_area=True, we perform a search on radius to ensure an equivalent soma surface
    area, as NEURON computes it (:func:`get_NEURON_equivalent_surface`).
    """
    L.info('Converting 1-point soma (spherical soma) to circular contour '
           'representing the same sphere')
    assert neuron.soma_type == SomaType.SOMA_SINGLE_POINT

    swc_radius = neuron.soma.diameters[0] / 2.0

    def make_soma(radius):
        points, diameters = _create_contour(radius)
        origin = neuron.soma.points[0]
        neuron.soma.points = points + origin
        neuron.soma.diameters = diameters
        neuron.soma.type = SomaType.SOMA_SIMPLE_CONTOUR

    make_soma(swc_radius)

    if ensure_NRN_area:
        surf = 4.0 * np.pi * swc_radius**2

        def cost(radius):
            make_soma(radius)
            return abs(surf - get_NEURON_equivalent_surface(neuron))

        radius = minimize_scalar(
            cost, bounds=(0.8 * swc_radius, 1.2 * swc_radius), options={"xatol": 1e-2}
        ).x
        make_soma(radius)


def contour_to_cylinders(neuron):
    """Convert the simple contour into a cylinder."""
    L.info('Converting soma contour into a stack of cylinders')
    mean, new_xyz = contourcenter(neuron.soma.points)
    neuron.soma.points, neuron.soma.diameters = contour2centroid(
        mean, new_xyz)
    neuron.soma.type = SomaType.SOMA_CYLINDERS


def soma_to_single_point(soma):
    """Surface preserving cylindrical soma to a single point sphere."""
    L.info('Converting soma to a single point sphere, while preserving the surface')
    neurom_points = np.hstack((soma.points, 0.5 * soma.diameters[:, None]))
    surface_area = sum(morphmath.segment_area(seg)
                       for seg in zip(neurom_points[1:], neurom_points[:-1]))

    soma.points = np.mean(soma.points, axis=0)[None, :]
    soma.diameters = [float((surface_area / np.pi) ** 0.5)]
    soma.type = SomaType.SOMA_SINGLE_POINT
