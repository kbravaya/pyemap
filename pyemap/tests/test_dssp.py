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


"""Relative solvent accessibility (sdef='RSA') with PDB files that have a full header.

DSSP 4 rejects many PDB files from the PDB: when REMARK 3 and REMARK 200 are both present (X-ray
structures), its mmCIF conversion has duplicate rows in the "refine" category. pyemap therefore gives
DSSP a copy with only the coordinate records. dssp_data/1u3d_rcsb_header.txt holds the HEADER,
REMARK 3 and REMARK 200 records of PDB entry 1U3D.
"""
import os
import shutil

import pytest

import pyemap
from pyemap.process_data import _write_coordinates_only

HERE = os.path.dirname(os.path.abspath(__file__))
PDB_1U3D = os.path.join(HERE, "test_pdbs", "1u3d.pdb")
HEADER_1U3D = os.path.join(HERE, "dssp_data", "1u3d_rcsb_header.txt")


@pytest.fixture
def pdb_with_header(tmp_path):
    path = str(tmp_path / "1u3d_header.pdb")
    with open(path, "w") as f:
        f.write(open(HEADER_1U3D).read())
        f.write(open(PDB_1U3D).read())
    return path


def test_coordinates_only_copy(pdb_with_header):
    copy = _write_coordinates_only(pdb_with_header)
    try:
        lines = open(copy).read().splitlines()
    finally:
        os.remove(copy)
    original = open(PDB_1U3D).read().splitlines()
    assert lines == [l for l in original if l.startswith(('ATOM  ', 'HETATM', 'TER', 'MODEL ', 'ENDMDL', 'END'))]
    assert not any(l.startswith(('HEADER', 'REMARK')) for l in lines)


@pytest.mark.deps
def test_rsa_with_full_header(pdb_with_header, tmp_path):
    plain = str(tmp_path / "1u3d.pdb")
    shutil.copy(PDB_1U3D, plain)
    exposed = []
    for path in (plain, pdb_with_header):
        emap = pyemap.parse(path, quiet=True)
        pyemap.process(emap, chains=["A"], sdef="RSA")
        exposed.append(sorted(emap.get_surface_exposed_residues()))
    assert len(exposed[0]) == 12
    assert exposed[1] == exposed[0]
