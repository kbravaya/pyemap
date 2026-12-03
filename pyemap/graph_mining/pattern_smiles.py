# Pseudo-SMILES strings for subgraph patterns (e.g. "WWW#", "[Y][Y]([W])[W]").
#
# Pattern strings name residue patterns, not molecules: node labels are residue codes or placeholders
# (W, Y, X, #, *, C0, C1, ...), not chemical elements. pysmiles 1.0.1 accepted such labels; pysmiles 2
# validates elements and valences and rejects them. This module therefore contains the graph logic
# of pysmiles 1.0.1 (https://github.com/pckroon/pysmiles, Copyright 2018 Peter C Kroon, Apache License
# 2.0, see LICENSE-pysmiles in this folder), so that pyemap writes and reads pattern strings exactly
# as before. Changes from pysmiles 1.0.1:
#   - write_pattern_smiles: from pysmiles.write_smiles.write_smiles. Atoms are always written as
#     "[element]" (format_atom without charge, hydrogen, isotope or aromaticity handling, which pattern
#     graphs never have); explicit hydrogens are not removed (pattern graphs have no hydrogens).
#   - read_pattern_smiles: from pysmiles.read_smiles.read_smiles and smiles_helper.parse_atom, with
#     the same tokenizer and atom pattern. The chemistry steps (aromaticity, valence, implicit
#     hydrogens) are left out; they do not change the nodes and edges that pyemap uses.
'''Writing and reading pseudo-SMILES strings of subgraph patterns.'''

import re
from collections import defaultdict

import networkx as nx

_ELEMENT_PATTERN = r'(?P<element>b|c|n|o|s|p|\*|[A-Z][a-z]{0,2})'
_ATOM_PATTERN = re.compile(r'^\[' + r'(?P<isotope>[\d]+)?' + _ELEMENT_PATTERN +
                           r'(?P<stereo>@|@@|@TH[1-2]|@AL[1-2]|@SP[1-3]|@OH[\d]{1,2}|@TB[\d]{1,2})?' +
                           r'(?P<hcount>H[\d]?)?' + r'(?P<charge>(-|\+)(\++|-+|[\d]{1,2})?)?' +
                           r'(?::(?P<class>[\d]+))?' + r'\]$')

_ORDER_TO_SYMBOL = {0: '.', 1: '-', 1.5: ':', 2: '=', 3: '#', 4: '$'}
_BOND_TO_ORDER = {'-': 1, '=': 2, '#': 3, '$': 4, ':': 1.5, '.': 0}


def _get_ring_marker(used_markers):
    new_marker = 1
    while new_marker in used_markers:
        new_marker += 1
    return new_marker


def _write_edge_symbol(graph, n_idx, n_jdx):
    order = graph.edges[n_idx, n_jdx].get('order', 1)
    aromatic_atoms = graph.nodes[n_idx].get('element', '*').islower() and \
        graph.nodes[n_jdx].get('element', '*').islower()
    aromatic_bond = aromatic_atoms and order == 1.5
    cross_aromatic = aromatic_atoms and order == 1
    single_bond = order == 1
    return cross_aromatic or not (aromatic_bond or single_bond)


def write_pattern_smiles(graph, default_element='*'):
    '''Returns a pseudo-SMILES string for `graph`, as pysmiles 1.0.1 write_smiles did.

    Each node is written as "[" + its 'element' attribute + "]". Only the component containing the
    start node is written.
    '''
    def keyfunc(idx):
        return (graph.degree(idx), graph.nodes[idx].get('element', default_element) == 'C', idx)
    start = min(graph.nodes, key=keyfunc)

    dfs_successors = nx.dfs_successors(graph, source=start)
    predecessors = defaultdict(list)
    for node_key, successors in dfs_successors.items():
        for successor in successors:
            predecessors[successor].append(node_key)
    predecessors = dict(predecessors)
    edges = set()
    for n_idx, n_jdxs in dfs_successors.items():
        for n_jdx in n_jdxs:
            edges.add(frozenset((n_idx, n_jdx)))
    total_edges = set(map(frozenset, graph.edges))
    ring_edges = total_edges - edges

    atom_to_ring_idx = defaultdict(list)
    ring_idx_to_bond = {}
    ring_idx_to_marker = {}
    for ring_idx, (n_idx, n_jdx) in enumerate(ring_edges, 1):
        atom_to_ring_idx[n_idx].append(ring_idx)
        atom_to_ring_idx[n_jdx].append(ring_idx)
        ring_idx_to_bond[ring_idx] = (n_idx, n_jdx)

    branch_depth = 0
    branches = set()
    to_visit = [start]
    smiles = ''
    while to_visit:
        current = to_visit.pop()
        if current in branches:
            branch_depth += 1
            smiles += '('
            branches.remove(current)
        if current in predecessors:
            previous = predecessors[current]
            assert len(previous) == 1
            previous = previous[0]
            if _write_edge_symbol(graph, previous, current):
                smiles += _ORDER_TO_SYMBOL[graph.edges[previous, current].get('order', 1)]
        smiles += '[' + str(graph.nodes[current].get('element', default_element)) + ']'
        if current in atom_to_ring_idx:
            for ring_idx in atom_to_ring_idx[current]:
                ring_bond = ring_idx_to_bond[ring_idx]
                if ring_idx not in ring_idx_to_marker:
                    marker = _get_ring_marker(ring_idx_to_marker.values())
                    ring_idx_to_marker[ring_idx] = marker
                    new_marker = True
                else:
                    marker = ring_idx_to_marker.pop(ring_idx)
                    new_marker = False
                if _write_edge_symbol(graph, *ring_bond) and new_marker:
                    smiles += _ORDER_TO_SYMBOL[graph.edges[ring_bond].get('order', 1)]
                smiles += str(marker) if marker < 10 else '%{}'.format(marker)
        if current in dfs_successors:
            next_nodes = dfs_successors[current]
            branches.update(next_nodes[1:])
            to_visit.extend(next_nodes)
        elif branch_depth:
            smiles += ')'
            branch_depth -= 1
    smiles += ')' * branch_depth
    return smiles


def _tokenize(smiles):
    organic_subset = 'B C N O P S F Cl Br I * b c n o s p'.split()
    smiles = iter(smiles)
    peek = None
    while True:
        char = peek if peek else next(smiles, '')
        peek = None
        if not char:
            break
        if char == '[':
            token = char
            for char in smiles:
                token += char
                if char == ']':
                    break
            yield 'atom', token
        elif char in organic_subset:
            peek = next(smiles, '')
            if char + peek in organic_subset:
                yield 'atom', char + peek
                peek = None
            else:
                yield 'atom', char
        elif char in '-=#$:.':
            yield 'bond', char
        elif char == '(':
            yield 'branch_start', '('
        elif char == ')':
            yield 'branch_end', ')'
        elif char == '%':
            yield 'ring', int(next(smiles, '') + next(smiles, ''))
        elif char in '/\\':
            yield 'ezstereo', char
        elif char.isdigit():
            yield 'ring', int(char)


def _parse_atom(atom):
    '''Returns the node attributes 'element' (absent for "*") and 'aromatic' of an atom token.'''
    if not atom.startswith('[') and not atom.endswith(']'):
        if atom != '*':
            return {'element': atom.capitalize(), 'aromatic': atom.islower()}
        return {'aromatic': False}
    match = _ATOM_PATTERN.match(atom)
    if match is None:
        raise ValueError('The atom {} is malformatted'.format(atom))
    element = match.group('element')
    out = {'aromatic': element.islower()}
    if element != '*':
        out['element'] = element.capitalize()
    hcount = match.group('hcount')
    hcount = 0 if not hcount else (1 if hcount == 'H' else int(hcount[1:]))
    if out.get('element') == 'H' and hcount:
        raise ValueError("A hydrogen atom can't have hydrogens")
    return out


def read_pattern_smiles(smiles):
    '''Parses a pseudo-SMILES string into a graph, as pysmiles 1.0.1 read_smiles did.

    Nodes are numbered in the order they appear and have an 'element' attribute (absent for "*");
    edges have an 'order' attribute.
    '''
    graph = nx.Graph()
    anchor = None
    idx = 0
    default_bond = 1
    next_bond = None
    branches = []
    ring_nums = {}
    for tokentype, token in _tokenize(smiles):
        if tokentype == 'atom':
            graph.add_node(idx, **_parse_atom(token))
            if anchor is not None:
                if next_bond is None:
                    next_bond = default_bond
                graph.add_edge(anchor, idx, order=next_bond)
                next_bond = None
            anchor = idx
            idx += 1
        elif tokentype == 'branch_start':
            branches.append(anchor)
        elif tokentype == 'branch_end':
            anchor = branches.pop()
        elif tokentype == 'bond':
            if next_bond is not None:
                raise ValueError('Previous bond (order {}) not used. '
                                 'Overwritten by "{}"'.format(next_bond, token))
            next_bond = _BOND_TO_ORDER[token]
        elif tokentype == 'ring':
            if token in ring_nums:
                jdx, order = ring_nums[token]
                if next_bond is None and order is None:
                    next_bond = default_bond
                elif next_bond is None:
                    next_bond = order
                elif order is not None and next_bond != order:
                    raise ValueError('Conflicting bond orders for ring between indices {}'.format(token))
                if graph.has_edge(idx - 1, jdx):
                    raise ValueError('Edge specified by marker {} already exists'.format(token))
                if idx - 1 == jdx:
                    raise ValueError('Marker {} specifies a bond between an atom and itself'.format(token))
                graph.add_edge(idx - 1, jdx, order=next_bond)
                next_bond = None
                del ring_nums[token]
            else:
                if idx == 0:
                    raise ValueError("Can't have a marker ({}) before an atom".format(token))
                ring_nums[token] = (idx - 1, next_bond)
                next_bond = None
    if ring_nums:
        raise KeyError('Unmatched ring indices {}'.format(list(ring_nums.keys())))
    ring_idxs = set()
    for cycle in nx.cycle_basis(graph):
        ring_idxs.update(cycle)
    for n_idx in set(graph.nodes) - ring_idxs:
        if graph.nodes[n_idx].get('aromatic', False):
            raise ValueError('You specified an aromatic atom outside of a ring. This is impossible')
    return graph
