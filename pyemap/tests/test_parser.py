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

import os
import shutil
import pyemap

CIF_1U3D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_pdbs", "1u3d.cif")


def test_parse(tmp_path):
    #from PDB file
    my_emap = pyemap.fetch_and_parse("1u3d", dest=str(tmp_path), quiet=True)
    assert len(list(my_emap._structure.get_residues()))==577
    #from CIF file (a copy: parsing a CIF file writes a .pdb file next to it)
    cif_dir = tmp_path / "cif"
    cif_dir.mkdir()
    shutil.copy(CIF_1U3D, cif_dir)
    my_emap = pyemap.parse(str(cif_dir / "1u3d.cif"))
    assert len(list(my_emap._structure.get_residues()))==577


def test_fetch(tmp_path):
    #fetch from pdb database
    my_emap = pyemap.fetch_and_parse("1u3d", dest=str(tmp_path), quiet=True)
    assert os.path.isfile(str(tmp_path / "1u3d.pdb"))
    assert len(list(my_emap._structure.get_residues()))==577
