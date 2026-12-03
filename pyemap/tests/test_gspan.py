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

"""Regression tests for the vendored gSpan (pyemap.graph_mining.gspan).

The graph databases in gspan_data/ were written by pyemap 2.1.0 (PDBGroup._graph_database):
  test14.db.txt  the 14 PDBs of test_mining.py, process_emaps(edge_prune='DEGREE'), default database
  web2.db.txt    1U3C(A) + 1U3D(A) with eMAP web defaults (no surface, COM distances, edge threshold 12)
The expected SHA-256 values are those of the output printed by gspan_mining 0.2.3, the library
pyemap used before vendoring; pyemap parses this output, so it must not change.
No network access is needed.
"""
import hashlib
import os
import sys
from io import StringIO

import pytest

from pyemap.graph_mining.gspan import gSpan
from pyemap.pyemap_exceptions import PyeMapAbortedException, PyeMapMiningException

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gspan_data")

CASES = [
    # database, gSpan arguments, number of patterns, sha256 of the printed output
    ("test14.db.txt", dict(min_support=20), 0,
     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("test14.db.txt", dict(min_support=14, min_num_vertices=4, max_num_vertices=5), 50,
     "ffa6159ff34261752f4f909ab7b922007c39bbf29b6f7341ad7d6c415baa0d3d"),
    ("test14.db.txt", dict(min_support=14, min_num_vertices=3, max_num_vertices=3), 12,
     "70e7d97baefa46079e5d4d9ded07343ae4a01f59550e80bda60a62580a0bdfda"),
    ("test14.db.txt", dict(min_support=14, min_num_vertices=4, max_num_vertices=4), 20,
     "d7ec1cb69e5a77b5f476ecedd47405feb757ee0609aa18a4e3295283ec3e0ff6"),
    ("web2.db.txt", dict(min_support=2, min_num_vertices=4, max_num_vertices=6), 2355,
     "1e80142e95e0223872c1caa71e954aba36d5c10557160809bb28e01fcbf7a7e3"),
]


def run_gspan(db, **kwargs):
    """Run gSpan as PDBGroup.run_gspan does and return what it printed."""
    old_stdout = sys.stdout
    sys.stdout = buf = StringIO()
    try:
        gSpan(database_file_name=os.path.join(DATA, db), where=True, **kwargs).run()
    finally:
        sys.stdout = old_stdout
    return buf.getvalue()


@pytest.mark.parametrize("db,kwargs,npatterns,sha256", CASES)
def test_output_unchanged(db, kwargs, npatterns, sha256):
    out = run_gspan(db, **kwargs)
    assert out.count("\nSupport: ") == npatterns
    assert hashlib.sha256(out.encode()).hexdigest() == sha256


def test_progress():
    calls = []
    out = run_gspan("web2.db.txt", min_support=2, min_num_vertices=4, max_num_vertices=6,
                    progress=lambda done, total: calls.append((done, total)))
    total = calls[0][1]
    assert calls == [(i, total) for i in range(1, total + 1)]
    assert hashlib.sha256(out.encode()).hexdigest() == CASES[-1][3]


def test_should_abort():
    checks = {"n": 0}

    def should_abort():
        checks["n"] += 1
        return checks["n"] > 20

    with pytest.raises(PyeMapAbortedException):
        run_gspan("web2.db.txt", min_support=2, min_num_vertices=4, max_num_vertices=6,
                  should_abort=should_abort)
    assert checks["n"] == 21                       # stops at the first check that returns True
    assert issubclass(PyeMapAbortedException, PyeMapMiningException)


def test_should_abort_false_changes_nothing():
    out = run_gspan("web2.db.txt", min_support=2, min_num_vertices=4, max_num_vertices=6,
                    should_abort=lambda: False)
    assert hashlib.sha256(out.encode()).hexdigest() == CASES[-1][3]
