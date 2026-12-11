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


def interpolate(x, xp, fp):
    """Linear interpolation as NEURON's ``Vector.interpolate``.

    Unlike ``np.interp``, at a value repeated in ``xp`` the result is the value of its first
    occurrence. ``xp`` must be non-decreasing.
    """
    x, xp, fp = (np.asarray(a, dtype=np.float64) for a in (x, xp, fp))
    idx = np.clip(np.searchsorted(xp, x, side='left'), 1, len(xp) - 1)
    x0, x1, y0, y1 = xp[idx - 1], xp[idx], fp[idx - 1], fp[idx]
    with np.errstate(invalid='ignore', divide='ignore'):
        y = np.where(x1 > x0, y0 + (x - x0) / (x1 - x0) * (y1 - y0), y1)
    return np.where(x <= xp[0], fp[0], np.where(x > xp[-1], fp[-1], y))


def contourcenter(xyz):
    """Python implementation of NEURON code lib/hoc/import3d/import3d_sec.hoc."""
    POINTS = 101

    # NEURON computes in double precision: do not inherit MorphIO's float32.
    xyz = np.asarray(xyz, dtype=np.float64)
    points = np.vstack((np.diff(xyz[:, :2], axis=0), xyz[0, :2]))
    perim = np.cumsum(np.hstack(((0, ), np.linalg.norm(points, axis=1))))[:-1]

    # As NEURON's indgen; consecutive points with the same x and y repeat a perimeter value.
    d = np.arange(POINTS) * (perim[-1] / (POINTS - 1))
    new_xyz = np.zeros((POINTS, 3))
    for i in range(3):
        new_xyz[:, i] = interpolate(d, perim, xyz[:, i])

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
    rads[0] = interpolate(new_major_coord, sides[0], rads[0])
    rads[1] = interpolate(new_major_coord, sides[1], rads[1])

    points = major * new_major_coord[:, np.newaxis] + mean
    diameters = np.abs(rads[0] - rads[1])

    # avoid 0 diameter ends
    diameters[0] = np.mean(diameters[:2])
    diameters[-1] = np.mean(diameters[-2:])

    return points, diameters


def _swc_samples(path):
    """The samples of an SWC file, in file order: ids, types, x y z, diameters and parent ids."""
    rows = []
    with open(path, encoding='utf-8') as swc:
        for line in swc:
            fields = line.split('#', 1)[0].split()
            if len(fields) >= 7:
                rows.append([float(field) for field in fields[:7]])
    samples = np.array(rows, dtype=np.float64).reshape(-1, 7)
    return (samples[:, 0].astype(int), samples[:, 1].astype(int), samples[:, 2:5],
            2 * samples[:, 5], samples[:, 6].astype(int))


def _swc_NEURON_surface(path):
    """The soma surface NEURON builds from an SWC file (read_swc.hoc).

    The soma points are joined to their parent soma point, as NEURON's sections do, with the
    coordinates read in double precision as NEURON does.
    """
    ids, types, points, diameters, parents = _swc_samples(path)
    index = {sample_id: i for i, sample_id in enumerate(ids)}
    parent_index = np.array([index.get(parent, -1) for parent in parents])
    soma = np.flatnonzero(types == 1)
    if len(soma) == 0:
        raise MorphToolException(f'{path} has no soma point (SWC type 1)')
    if len(soma) == 1:
        return float(np.pi * diameters[soma[0]] ** 2)
    if len(soma) == 3 and _is_NEURON_three_point_sphere(points, diameters, parent_index):
        return float(np.pi * diameters[0] ** 2)
    samples = np.column_stack((points, diameters / 2))
    return float(sum(morphmath.segment_area((samples[parent_index[i]], samples[i]))
                     for i in soma
                     if parent_index[i] >= 0 and types[parent_index[i]] == 1))


def _is_NEURON_three_point_sphere(points, diameters, parent_index=None):
    """Whether NEURON reads this NeuroMorpho 3-point soma as a sphere (read_swc.hoc).

    The 2nd and 3rd points are children of the 1st and have no children (checked only if the
    parent indices of the SWC samples are given), the 3 diameters are equal and the length (2nd
    to 1st plus 3rd to 1st) is the diameter within 1%.
    """
    if parent_index is not None and (parent_index[1] != 0 or parent_index[2] != 0
                                     or np.isin([1, 2], parent_index).any()):
        return False
    if not diameters[1] == diameters[0] == diameters[2]:
        return False
    length = np.linalg.norm(points[1:3] - points[0], axis=1).sum()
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

    For an SWC file path, the soma is read from the file, as NEURON does: each soma point is
    joined to its parent soma point (a soma may branch), the NeuroMorpho 3-point rule checks
    where neurites attach, and the coordinates are read in double precision.

    The value can differ from NEURON's for:

    - a contour with an edge normal to its major axis: the points of that edge are at the same
      position along the axis up to round-off, so which ones are kept, and the surface, depend on
      the eigen solver (NEURON's too), the BLAS library and the platform. Such edges also appear
      when a small soma far from the origin is stored in single precision (MorphIO, H5): its
      coordinates then fall on a coarse grid, and since MorphIO reads ASC and H5 in single
      precision while NEURON parses ASC in double, the two can break the tie differently (about
      1% for a 1 um soma 10 mm from the origin);
    - a morphio.Morphology or morphio.mut.Morphology with an SWC soma: MorphIO does not keep the
      parents of the soma points nor where neurites attach, so the points are joined in their
      order, and a NeuroMorpho 3-point soma with a neurite on an outer point, which NEURON does
      not read as a sphere, is (an error bounded by the 1% length tolerance). Pass the file path;
    - an SWC file whose soma points are not its first lines.

    Args:
        morphology: a morphology file path, or a morphio.Morphology or morphio.mut.Morphology.
            It is not modified.

    Returns:
        The soma surface in um^2.
    """
    if isinstance(morphology, (str, Path)):
        if Path(morphology).suffix.lower() == '.swc':
            return _swc_NEURON_surface(morphology)
        morphology = str(morphology)
    soma = Morphology(morphology).soma
    points = np.asarray(soma.points, dtype=np.float64)
    diameters = np.asarray(soma.diameters, dtype=np.float64)

    if soma.type == SomaType.SOMA_SINGLE_POINT or (
            soma.type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS
            and _is_NEURON_three_point_sphere(points, diameters)):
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
