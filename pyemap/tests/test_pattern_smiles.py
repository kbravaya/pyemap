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

"""Regression tests for pattern strings (pyemap.graph_mining.pattern_smiles), offline.

Pattern names such as "WWW#" or "[W][W]1[W][W]1" are part of subgraph-pattern IDs. They were produced
with pysmiles 1.0.1, which pyemap no longer uses for patterns; the expected values below are from
pyemap 2.1.0 with pysmiles 1.0.1.
"""
import hashlib
import json
import os
import sys
from io import StringIO

import networkx as nx
import pytest

from pyemap.graph_mining.gspan import gSpan
from pyemap.graph_mining.utils import write_graph_smiles, nodes_and_edges_from_smiles

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gspan_data")


def web2_pattern_graphs():
    """Subgraph patterns of 1U3C+1U3D (eMAP web defaults) as graphs with residue labels."""
    old_stdout = sys.stdout
    sys.stdout = buf = StringIO()
    try:
        gSpan(database_file_name=os.path.join(DATA, "web2.db.txt"), where=True, min_support=2,
              min_num_vertices=4, max_num_vertices=6).run()
    finally:
        sys.stdout = old_stdout
    labels = {2: 'W', 3: 'Y', 4: 'X', 5: '#'}      # node labels of this graph database
    graphs, G = [], None
    for line in buf.getvalue().splitlines():
        p = line.split()
        if p[:2] == ['t', '#']:
            G = nx.Graph()
        elif p[:1] == ['v']:
            G.add_node(int(p[1]), label=labels[int(p[2])])
        elif p[:1] == ['e']:
            G.add_edge(int(p[1]), int(p[2]))
        elif line.startswith('Support'):
            graphs.append(G)
    return graphs


def test_pattern_names_unchanged():
    names = [write_graph_smiles(G) for G in web2_pattern_graphs()]
    assert len(names) == 2355
    assert names[:3] == ['WWWW', '[W][W]1[W][W]1', '[W][W][W]1[W][W]1']
    assert hashlib.sha256('\n'.join(names).encode()).hexdigest() == \
        "6e59255a6881812a562cda8d9563b028a2eecd0f3207c11fa44a4934ca782638"


def test_pattern_names_simple():
    G = nx.Graph()
    G.add_nodes_from([(0, {'label': 'W'}), (1, {'label': 'W'}), (2, {'label': 'W'}), (3, {'label': '#'})])
    G.add_edges_from([(0, 1), (1, 2), (2, 3)])
    assert write_graph_smiles(G) == 'WWW#'


with open(os.path.join(DATA, "pattern_specs.json")) as f:
    SPECS = json.load(f)["results"]


@pytest.mark.parametrize("key", sorted(SPECS))
def test_pattern_specifications_unchanged(key):
    spec, thresholds = key.split("|")
    result = nodes_and_edges_from_smiles(spec, json.loads(thresholds), ['W', 'Y', 'X', '#'])
    as_lists = json.loads(json.dumps(result))      # tuples -> lists, as stored
    assert as_lists == SPECS[key]
