## Copyright (c) 2017-2026, James Gayvert, Ruslan Tazhigulov, Alyssa Kranc, Ksenia Bravaya
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
'''Solvent-excluded surface without external programs.

:func:`get_surface` returns points on the solvent-excluded (molecular) surface of a Biopython model, in
the same form as Biopython's :func:`Bio.PDB.ResidueDepth.get_surface`, which runs the MSMS program. The
result can therefore be used with :func:`Bio.PDB.ResidueDepth.residue_depth`. The atoms and radii are
those Biopython passes to MSMS ("united" atom radii), and the probe radius is the same (1.5 Angstrom).

Method:

1. On a regular grid, mark the points where a probe centre would overlap an atom (closer than atom
   radius + probe radius).
2. Keep the free points connected to the outside of the molecule: these are the probe positions the
   solvent can reach. Internal cavities are dropped, as MSMS does by default. Connection to the outside is
   decided with a slightly smaller probe (``channel_tolerance``), so that channels the probe just fits
   through are not closed by the grid.
3. Collect probe-centre positions on the edge of that region: the edge grid points, plus grid points in
   narrow grooves that the grid misses (free for a probe ``groove_tolerance`` smaller, next to the
   region). Each is moved onto the exact probe-centre spheres: onto the nearest sphere, then out of every
   sphere it is still inside, so points in grooves end on the line where two spheres meet.
4. The solvent-excluded surface is where the distance to the nearest probe-centre position equals the
   probe radius. Surface points are placed where that distance crosses the probe radius along grid edges
   (linear interpolation).

Unlike MSMS as called by Biopython, all parts of the model are surfaced, also chains that do not touch
each other. On 13 test structures (6420 residues), residue depths agree with MSMS 2.6.1 to 0.03 Angstrom
(median absolute difference; 95% within 0.11 Angstrom; mean difference -0.003 Angstrom).
'''

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from Bio.PDB import Selection
from Bio.PDB.ResidueDepth import _get_atom_radius

_CUBE = np.ones((3, 3, 3), dtype=bool)      # 26-neighbourhood


def _atom_coords_and_radii(model):
    atoms = Selection.unfold_entities(model, 'A')
    coords = np.array([atom.coord for atom in atoms], dtype=float)
    radii = np.array([_get_atom_radius(atom, rtype='united') for atom in atoms], dtype=float)
    # Biopython writes MSMS's input with 3 decimals for coordinates and 2 for radii
    return np.round(coords, 3), np.round(radii, 2)


def _probe_excluded(coords, radii, probe_radius, origin, shape, h):
    '''Boolean grid: True where a probe centre would overlap an atom.'''
    excluded = np.zeros(shape, dtype=bool)
    axes = [origin[k] + h * np.arange(shape[k]) for k in range(3)]
    for c, r in zip(coords, radii):
        reach = r + probe_radius
        lo = np.maximum(np.floor((c - reach - origin) / h).astype(int), 0)
        hi = np.minimum(np.ceil((c + reach - origin) / h).astype(int) + 1, shape)
        dx = (axes[0][lo[0]:hi[0]] - c[0]) ** 2
        dy = (axes[1][lo[1]:hi[1]] - c[1]) ** 2
        dz = (axes[2][lo[2]:hi[2]] - c[2]) ** 2
        excluded[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= \
            dx[:, None, None] + dy[None, :, None] + dz[None, None, :] < reach * reach
    return excluded


def _onto_probe_spheres(points, coords, reach, iterations=30, neighbours=12):
    '''Moves points onto the nearest probe-centre sphere (radius `reach` around each atom), then out of
    every sphere they are still inside. Returns the points that end outside all spheres.'''
    tree = cKDTree(coords)
    k = min(neighbours, len(coords))
    points = points.copy()
    active = np.arange(len(points))
    for it in range(iterations):
        d, j = tree.query(points[active], k=k, workers=-1)
        d = d.reshape(len(active), k)
        j = j.reshape(len(active), k)
        gap = d - reach[j]                       # distance outside each sphere
        nearest = np.argmin(gap, axis=1)
        g = gap[np.arange(len(active)), nearest]
        move = np.abs(g) > 1e-6 if it == 0 else g < -1e-4
        if not move.any():
            break
        active = active[move]
        atom = j[move, nearest[move]]
        v = points[active] - coords[atom]
        n = np.linalg.norm(v, axis=1)
        n[n == 0] = 1.0
        points[active] = coords[atom] + v * (reach[atom] / n)[:, None]
    d, j = tree.query(points, k=k, workers=-1)
    d = d.reshape(len(points), k)
    j = j.reshape(len(points), k)
    return points[(d - reach[j]).min(axis=1) > -1e-3]


def get_surface(model, probe_radius=1.5, grid_spacing=0.3, channel_tolerance=0.15, groove_tolerance=0.08):
    '''Returns points on the solvent-excluded surface of `model`.

    Parameters
    ----------
    model: :class:`Bio.PDB.Model.Model`
        All atoms of the model are used, as by :func:`Bio.PDB.ResidueDepth.get_surface`.
    probe_radius: float, optional
        Solvent probe radius in Angstrom (1.5, as Biopython uses with MSMS).
    grid_spacing: float, optional
        Grid spacing in Angstrom. Smaller is more accurate, but memory and time grow with its inverse cube.
    channel_tolerance: float, optional
        Probe made smaller by this amount (Angstrom) when deciding which probe positions are connected to
        the outside, so that channels the probe just fits through stay open on the grid.
    groove_tolerance: float, optional
        Grid points free for a probe smaller by this amount (Angstrom) and next to the reachable region
        are used, after moving them onto the probe-centre spheres, to find the bottom of narrow grooves.

    Returns
    -------
    surface: numpy.ndarray of float, shape (n, 3)
        Coordinates of points on the solvent-excluded surface.
    '''
    coords, radii = _atom_coords_and_radii(model)
    h = float(grid_spacing)
    p = float(probe_radius)
    pad = radii.max() + 2 * p + 3 * h
    origin = coords.min(axis=0) - pad
    shape = tuple(np.ceil((coords.max(axis=0) + pad - origin) / h).astype(int) + 1)

    # 1. grid points where a probe centre can be
    free = ~_probe_excluded(coords, radii, p, origin, shape, h)

    # 2. probe positions reachable from outside (cavities dropped); connection decided with a smaller probe
    outside = ~ndimage.binary_fill_holes(_probe_excluded(coords, radii, p - channel_tolerance, origin,
                                                        shape, h))
    reachable = ndimage.binary_propagation(outside & free, mask=free)
    del outside

    # 3. probe-centre positions on the edge of the reachable region, moved onto the probe-centre spheres
    edge = reachable & ~ndimage.binary_erosion(reachable, structure=_CUBE, border_value=1)
    candidates = [np.argwhere(edge)]
    del edge
    if groove_tolerance > 0:
        groove = ~_probe_excluded(coords, radii, p - groove_tolerance, origin, shape, h) & ~free
        groove &= ndimage.binary_dilation(reachable, structure=_CUBE, iterations=2)
        candidates.append(np.argwhere(groove))
        del groove
    del free
    candidates = np.concatenate(candidates)
    centres = np.concatenate([_onto_probe_spheres(origin + h * candidates[i:i + 200000], coords, radii + p)
                              for i in range(0, len(candidates), 200000)])
    del candidates
    tree = cKDTree(centres)

    # 4. f = distance to the nearest probe-centre position minus the probe radius: negative outside the
    #    molecule, zero on the solvent-excluded surface. Only points within p + 2h of the reachable region
    #    can cross zero (dilation by whole cells reaches at least that far); deeper points stay positive.
    band = ndimage.binary_dilation(reachable, structure=_CUBE, iterations=int(np.ceil((p + 2 * h) / h)))
    band &= ~reachable
    f = np.full(shape, -p, dtype=np.float32)
    f[~reachable] = 2 * h
    del reachable
    slab = max(1, 2000000 // (shape[1] * shape[2]))      # about 2 million grid points at a time
    for x0 in range(0, shape[0], slab):
        inner = np.argwhere(band[x0:x0 + slab])
        inner[:, 0] += x0
        dist = tree.query(origin + h * inner, distance_upper_bound=p + 2 * h, workers=-1)[0]
        f[tuple(inner.T)] = np.minimum(dist, p + 2 * h) - p
    del band, inner, dist, tree

    # 5. surface points: zero crossings of f along the grid edges (linear interpolation)
    points = []
    for axis in range(3):
        a = f[tuple(slice(None, -1) if k == axis else slice(None) for k in range(3))]
        b = f[tuple(slice(1, None) if k == axis else slice(None) for k in range(3))]
        crossing = (a > 0) != (b > 0)
        idx = np.nonzero(crossing)
        fa, fb = a[crossing], b[crossing]
        del crossing
        pts = origin + h * np.stack(idx, axis=1).astype(float)
        pts[:, axis] += h * fa / (fa - fb)
        points.append(pts)
    return np.concatenate(points)
