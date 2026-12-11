"""A utility module to get the soma surface as computed by NEURON."""


def get_NEURON_surface(path):
    """Return the soma surface computed by the NEURON simulator.

    Requires NEURON and BluePyOpt, and a morphology file NEURON can read (SWC or ASC). NEURON's
    state is global to the process, so do not call this from several threads at once. Use
    :func:`morph_tool.soma.get_NEURON_equivalent_surface` for the same value without
    NEURON.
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
