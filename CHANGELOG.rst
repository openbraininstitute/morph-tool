Changelog
=========

Version 2.12.0
--------------
- Drop Python 3.10, which is end of life; support Python 3.12.
- Fix ASC/H5 to SWC conversion with numpy >= 2.5, where ``np.linalg.eig`` returns complex values.
- ``convert`` no longer runs NEURON. It ran it on both files of every conversion only to log the soma surfaces, which made conversion ~20x slower when NEURON was installed and crashed the process when conversions ran in several threads. The log now uses ``get_NEURON_equivalent_surface`` and is computed only if INFO is enabled; ``ensure_NRN_area`` uses it too.
- Add ``morph_tool.soma`` with ``get_NEURON_equivalent_surface``: the soma surface NEURON computes, without NEURON, for any format. The soma conversion functions moved there from ``morph_tool.converter``, which still provides them.
- The contour to cylinders conversion follows NEURON's import3d: major axis orientation and the rule keeping each side monotonic. SWC files converted from a contour soma can list the soma points in reverse order (12 of the 24 contours of the tests; same surface).
- ``get_NEURON_equivalent_surface`` follows NEURON in more cases: a contour with consecutive points differing only in z (the contour resampling now repeats NEURON's interpolation at equal perimeter positions; 5 of 1,100 sampled staging morphologies differed by 3e-5), and, for an SWC file path, a soma branching at its first or a later point (each point joined to its parent, as NEURON does; it was 2x NEURON's value for such a staging morphology) and a NeuroMorpho 3-point soma with a neurite on an outer point (two cylinders, not a sphere). SWC coordinates are read in double precision, as NEURON does.
- ``get_NEURON_surface`` returns the whole soma surface when a soma section is 40 um or longer; it returned the middle segment only.
- Soma conversion messages are logged by the ``morph_tool.soma`` logger instead of ``morph_tool.converter``.

Version 2.9.0
-------------
- use NeuroM dependency of version >= 3.0
- use pytest instead of nosetests

Version 2.8.0
-------------
- Use numpy.isclose in spatial ``point_to_section_segment``. Add new keyword arguments ``rtol``,``atol`` to ``point_to_section_segment``.  (#84)
- Add functionality to plot morphologies with synapses. Move all plot functionality under
  ``plot`` package. (#82)

Version 2.7.0
-------------
- Fix compatibility with numpy>=1.21 (#80)
- Add missing entries of CHANGELOG (#79)
- Revert "Introduce a function to get section ids of sections with cut leaves" (#78)

Version 2.6.0
-------------
- Add sanitize to folder convert (#75)
- move MorphToolException back into package init.py so as not to break api (#75)
- Introduce a function to get section ids of sections with cut leaves (#76)

Version 2.5.1
-------------
- Update to use NeuroM v2 (#62)
- Fix apical_point_section_segment and point_to_section_segment with NeuroM v2 (#72)
- Fix compatibility with NeuroM>=2.1 (#65)
- Introduce 'sanitize' flag for conversion (#66)
- Introduce axon point module (#54)
- Allow to pass numpy rangom generators to graft_axon (#69)
- Reduce the dependencies by putting 'bluepyopt' dependency behind 'nrn' extras (#63)

Version 2.4.7
-------------
Use this version if you want to work with NeuroM v1 and MorphIO v2

- Fix upper constrains of MorphIO and NeuroM to keep old release stable

Version 2.4.1
-------------
- Fix NestedPool for py38 and CI (#60)

Version 2.4.0
-------------
- Make MorphDB.df hashable (#53)
- Improve feature (#55)
- Fix resampling issue from numerical imprecision (#58)
- automatic morphology alignment (#51)
- Introduce installation extras to lighten the package as dependency by default (#57)
