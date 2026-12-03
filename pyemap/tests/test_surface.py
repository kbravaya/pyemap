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


"""Tests for the built-in solvent-excluded surface (pyemap.surface) and residue depth, offline.

Reference depths are from MSMS on the eMAP server (see surface_data/1u3d_msms_depths.json).
"""
import json
import os
import shutil

import numpy as np
import pytest
from Bio.PDB import PDBParser
from Bio.PDB.ResidueDepth import _get_atom_radius
from Bio.PDB.StructureBuilder import StructureBuilder
from scipy.spatial import cKDTree

import pyemap
from pyemap import process_data
from pyemap.surface import get_surface

HERE = os.path.dirname(os.path.abspath(__file__))
PDB_1U3D = os.path.join(HERE, "test_pdbs", "1u3d.pdb")
with open(os.path.join(HERE, "surface_data", "1u3d_msms_depths.json")) as f:
    MSMS = json.load(f)


def residue_key(res):
    hetflag, resseq, icode = res.id
    return '%s:%s:%s:%d:%s' % (res.get_parent().id, res.resname, hetflag.strip() or '-', resseq,
                                icode.strip() or '-')


@pytest.fixture(scope="module")
def model_1u3d():
    return PDBParser(QUIET=True).get_structure("1u3d", PDB_1U3D)[0]


@pytest.fixture(scope="module")
def surface_1u3d(model_1u3d):
    return get_surface(model_1u3d)


def test_depths_agree_with_msms(model_1u3d, surface_1u3d):
    tree = cKDTree(surface_1u3d)
    diff, exposed_msms, exposed_builtin = [], set(), set()
    for res in model_1u3d['A']:
        key = residue_key(res)
        if key not in MSMS['depth']:
            continue
        depth = tree.query(np.array([a.coord for a in res], dtype=float))[0].mean()
        diff.append(depth - MSMS['depth'][key])
        if MSMS['depth'][key] <= 3.03:
            exposed_msms.add(key)
        if depth <= 3.03:
            exposed_builtin.add(key)
    diff = np.abs(diff)
    assert len(diff) == 493
    assert np.median(diff) < 0.05
    assert np.percentile(diff, 95) < 0.2
    assert exposed_builtin == exposed_msms        # all 493 residues of chain A, not only W/Y


def test_process_rd_builtin(tmp_path):
    path = str(tmp_path / "1u3d.pdb")
    shutil.copy(PDB_1U3D, path)
    emap = pyemap.parse(path, quiet=True)
    pyemap.process(emap, chains=["A"], sdef="RD", rd_thresh=3.03)
    assert sorted(emap.get_surface_exposed_residues()) == MSMS["rd303_surface_exposed_chain_A"]


def test_invalid_surface_method(tmp_path):
    path = str(tmp_path / "1u3d.pdb")
    shutil.copy(PDB_1U3D, path)
    emap = pyemap.parse(path, quiet=True)
    with pytest.raises(pyemap.pyemap_exceptions.PyeMapException):
        pyemap.process(emap, chains=["A"], sdef="RD", surface_method="other")


def two_far_atoms():
    '''Model with two single-atom chains 30 Angstrom apart (separate parts, as two chains that do not touch).'''
    sb = StructureBuilder()
    sb.init_structure("two")
    sb.init_model(0)
    for chain, x in (("A", 0.0), ("B", 30.0)):
        sb.init_chain(chain)
        sb.init_seg("    ")
        sb.init_residue("GLY", " ", 1, " ")
        sb.init_atom("CA", np.array([x, 0.0, 0.0]), 0.0, 1.0, " ", " CA ", 1, element="C")
    return sb.get_structure()[0]


def test_all_parts_surfaced():
    '''Each isolated atom is surfaced, as a sphere of its radius (MSMS through Biopython keeps only one part).'''
    model = two_far_atoms()
    surface = get_surface(model)
    for atom in model.get_atoms():
        r = np.linalg.norm(surface - atom.coord, axis=1)
        near = r[r < 10]
        assert len(near) > 100
        radius = _get_atom_radius(atom, rtype='united')
        assert np.abs(near - radius).max() < 0.05


def test_missing_msms_falls_back_to_builtin(monkeypatch):
    model = two_far_atoms()
    residues = list(model.get_residues())
    for res in residues:
        res.node_label = "G1(%s)" % res.get_parent().id
    monkeypatch.setattr(process_data.shutil, "which", lambda name: None)
    with pytest.warns(RuntimeWarning, match="MSMS is not installed"):
        exposed = process_data.calculate_residue_depth(model, residues, 3.03, surface_method="msms")
    assert sorted(exposed) == ["G1(A)", "G1(B)"]


@pytest.mark.deps
@pytest.mark.skipif(shutil.which("msms") is None, reason="MSMS is not installed (it runs on Linux x86-64)")
def test_process_rd_msms(tmp_path):
    path = str(tmp_path / "1u3d.pdb")
    shutil.copy(PDB_1U3D, path)
    emap = pyemap.parse(path, quiet=True)
    pyemap.process(emap, chains=["A"], sdef="RD", rd_thresh=3.03, surface_method="msms")
    assert sorted(emap.get_surface_exposed_residues()) == MSMS["rd303_surface_exposed_chain_A"]
