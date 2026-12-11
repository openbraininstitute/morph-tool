"""A morphology converter that tries to keep the soma surface equal."""
import logging
from pathlib import Path

import numpy as np
from morphio import Option, SomaType
from morphio._morphio import WriterError  # pylint: disable=no-name-in-module
from morphio.mut import Morphology

from morph_tool import transform
from morph_tool.exceptions import MorphToolException
# Imported here too, so that existing imports from morph_tool.converter keep working.
from morph_tool.soma import (  # noqa: F401 pylint: disable=unused-import
    _create_contour,
    contour2centroid,
    contour_to_cylinders,
    contourcenter,
    cylinder_stack_to_cylindrical_contour,
    cylinder_to_cylindrical_contour,
    get_NEURON_equivalent_surface,
    get_sides,
    make_convex,
    single_point_sphere_to_circular_contour,
    soma_to_single_point,
)

L = logging.getLogger(__name__)

XYZ = slice(3)
X, Y, Z, R = 0, 1, 2, 3
cX, cY, cXY = np.s_[:, X], np.s_[:, Y], np.s_[:, :Z]


def from_swc(neuron, output_ext, ensure_NRN_area=False):
    """Convert to SWC."""
    if output_ext == 'swc':
        return neuron

    if neuron.soma_type == SomaType.SOMA_CYLINDERS:
        cylinder_stack_to_cylindrical_contour(neuron)
    elif neuron.soma_type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS:
        cylinder_to_cylindrical_contour(neuron)
    elif neuron.soma_type == SomaType.SOMA_SINGLE_POINT:
        single_point_sphere_to_circular_contour(neuron, ensure_NRN_area=ensure_NRN_area)
    else:
        raise MorphToolException(
            f'A SWC morphology is not supposed to have a soma of type: {neuron.soma_type}')

    return neuron


def from_h5_or_asc(neuron, output_ext, ensure_NRN_area=False):
    """Convert from ASC/H5."""
    if neuron.soma_type == SomaType.SOMA_SINGLE_POINT:
        if output_ext == 'asc':
            single_point_sphere_to_circular_contour(neuron, ensure_NRN_area=ensure_NRN_area)
    elif neuron.soma_type == SomaType.SOMA_SIMPLE_CONTOUR:
        if output_ext == 'swc':
            contour_to_cylinders(neuron)

    if output_ext != "h5":
        for sec in neuron.iter():
            sec.perimeters = []

    return neuron


def choose_target_soma_type(neuron, output_ext):
    """Choose a target soma type based on the given output extension."""
    if output_ext in ["asc", "h5"]:
        target_type = SomaType.SOMA_SIMPLE_CONTOUR
    elif neuron.soma_type == SomaType.SOMA_SINGLE_POINT:
        target_type = SomaType.SOMA_SINGLE_POINT
    elif neuron.soma_type == SomaType.SOMA_SIMPLE_CONTOUR:
        target_type = SomaType.SOMA_CYLINDERS
    else:
        target_type = None
    return target_type


def convert_soma(neuron, output_ext, ensure_NRN_area=False):
    """Convert the soma of the given neuron to the required soma type."""
    current_type = neuron.soma_type
    target_type = choose_target_soma_type(neuron, output_ext)
    L.info('Original soma type: %s', current_type)

    if target_type is not None and current_type != target_type:
        if target_type == SomaType.SOMA_SINGLE_POINT:
            soma_to_single_point(neuron.soma)
        elif target_type == SomaType.SOMA_CYLINDERS:
            contour_to_cylinders(neuron)
        elif target_type == SomaType.SOMA_SIMPLE_CONTOUR:
            if current_type == SomaType.SOMA_SINGLE_POINT:
                single_point_sphere_to_circular_contour(neuron, ensure_NRN_area=ensure_NRN_area)
            elif current_type == SomaType.SOMA_CYLINDERS:
                cylinder_stack_to_cylindrical_contour(neuron)
            elif current_type == SomaType.SOMA_NEUROMORPHO_THREE_POINT_CYLINDERS:
                cylinder_to_cylindrical_contour(neuron)


def _log_soma_surfaces(input_morphology, output_morphology):
    """Log the soma surface NEURON computes before and after the conversion."""
    try:
        before = get_NEURON_equivalent_surface(input_morphology)
        after = get_NEURON_equivalent_surface(output_morphology)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Only a log message: a soma NEURON cannot build must not fail the conversion.
        L.info('Soma surface as computed by NEURON could not be computed: %s', e)
        return
    L.info('Soma surface as computed by NEURON:\n'
           'before conversion: %s\n'
           'after conversion: %s',
           before, after)


def convert(input_file,  # pylint: disable=too-many-positional-arguments
            output_file,
            recenter=False,
            nrn_order=False,
            single_point_soma=False,
            sanitize=False,
            ensure_NRN_area=False):
    """Run the appropriate converter.

    Args:
        input_file(str): path to input file
        output_file(str): path to output file
        recenter(bool): whether to recenter the morphology based on the
        center of gravity of the soma
        nrn_order(bool): whether to traverse the neuron in the NEURON fashion
        single_point_soma(bool): For SWC only
        sanitize(bool): whether to sanitize the morphology
        ensure_NRN_area(bool): to ensure area is preserved in NEURON from swc point soma
    """
    kwargs = {}
    if nrn_order:
        kwargs['options'] = Option.nrn_order

    neuron = Morphology(input_file, **kwargs)
    if sanitize:
        neuron.remove_unifurcations()

    output_ext = Path(output_file).suffix.lower()

    if output_ext not in ('.swc', '.asc', '.h5', ):
        raise MorphToolException('Output file format should be one swc, asc or h5')

    output_ext = output_ext[1:]  # Remove the dot

    convert_soma(neuron, output_ext, ensure_NRN_area=ensure_NRN_area)

    if single_point_soma:
        soma_to_single_point(neuron.soma)

    if output_ext != "h5":
        for sec in neuron.iter():
            sec.perimeters = []

    if recenter:
        transform.translate(neuron, -1 * neuron.soma.center)

    try:
        neuron.write(output_file)
    except WriterError as e:
        raise MorphToolException('Use `sanitize` option for converting') from e

    if L.isEnabledFor(logging.INFO):
        _log_soma_surfaces(input_file, neuron)

    return neuron
