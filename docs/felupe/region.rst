Region
======

This module contains the definition of a region as well as a boundary region along with template-regions for pre-defined combinations of elements and quadrature rules.

The cell type, the element and the default quadrature of a template-region are given by its class attributes ``cell_type``, ``Element`` and ``Quadrature``, e.g. ``RegionHexahedron.Element()`` and ``RegionHexahedron.Quadrature()``. These are also available without a region. The default quadrature is used if ``quadrature=None``.

**Core**

.. currentmodule:: felupe

.. autosummary::

   Region
   RegionBoundary
   NegativeVolumeError

**Templates**

.. autosummary::

   RegionQuad
   RegionHexahedron
   RegionTriangle
   RegionTetra
   RegionConstantQuad
   RegionConstantHexahedron
   RegionQuadraticQuad
   RegionQuadraticHexahedron
   RegionQuadraticTriangle
   RegionQuadraticTetra
   RegionBiQuadraticQuad
   RegionTriQuadraticHexahedron
   RegionTriangleMINI
   RegionTetraMINI
   RegionLagrange
   RegionQuadBoundary
   RegionHexahedronBoundary
   RegionTriangleBoundary
   RegionQuadraticTriangleBoundary
   RegionTetraBoundary
   RegionQuadraticTetraBoundary
   RegionTriangleMINIBoundary
   RegionTetraMINIBoundary
   RegionVertex
   RegionTruss

**Detailed API Reference**

.. autoclass:: felupe.Region
   :members:
   :undoc-members:
   :inherited-members:
   
.. autoclass:: felupe.RegionBoundary
   :members:
   :undoc-members:
   :inherited-members:
   
.. autoclass:: felupe.RegionQuad
   :members:
   :undoc-members:
   :show-inheritance:
   
.. autoclass:: felupe.RegionQuadBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionHexahedronBoundary
   :members:
   :undoc-members:
   :show-inheritance:
   
.. autoclass:: felupe.RegionHexahedron
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTriangle
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTetra
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTriangleBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticTriangleBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTetraBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticTetraBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTriangleMINIBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTetraMINIBoundary
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionConstantQuad
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticQuad
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionBiQuadraticQuad
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionConstantHexahedron
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticHexahedron
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTriQuadraticHexahedron
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticTriangle
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionQuadraticTetra
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTriangleMINI
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTetraMINI
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionLagrange
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionVertex
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.RegionTruss
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: felupe.NegativeVolumeError
   :show-inheritance:
