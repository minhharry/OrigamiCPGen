import json
import math
import random
import os
import argparse
import itertools
from z3 import Solver, Int, Or, And, Sum, If, Implies, sat

ALLOWED_VALUES = [
    -math.pi,
    # -3 / 4 * math.pi,
    # -1 / 2 * math.pi,
    # -1 / 4 * math.pi,
    0.0,
    # 1 / 4 * math.pi,
    # 1 / 2 * math.pi,
    # 3 / 4 * math.pi,
    math.pi,
]

POS_VALUES = [v for v in ALLOWED_VALUES if v > 0]
NEG_VALUES = [v for v in ALLOWED_VALUES if v < 0]

def get_angle(u, v, nodes):
    xu, yu = nodes[u]
    xv, yv = nodes[v]
    ang = math.atan2(yv - yu, xv - xu)
    return (math.degrees(ang) + 360) % 360

def is_boundary(u, nodes):
    x, y = nodes[u]
    return x <= -4.0 or x >= 4.0 or y <= -4.0 or y >= 4.0

def is_valid_vertex(assign, angles):
    active = [(angles[i], assign[i]) for i in range(len(assign)) if assign[i] != 0]

    if not active:
        return True

    # Kawasaki requirement: Even number of active creases
    if len(active) % 2 != 0:
        return False

    # Maekawa requirement: |M - V| == 2
    m_count = sum(1 for _, val in active if val == 1)
    v_count = sum(1 for _, val in active if val == -1)

    # Constraint: if degree 2 (only 2 active edges), they must be equal in value
    if len(active) == 2:
        if active[0][1] != active[1][1]:
            return False

    if abs(m_count - v_count) != 2:
        return False

    # Kawasaki requirement: Alternating sector angles must sum to 180
    sum_even = 0.0
    sum_odd = 0.0
    num_active = len(active)
    
    for j in range(num_active):
        a1 = active[j][0]
        a2 = active[(j + 1) % num_active][0]
        sector = (a2 - a1) % 360
        if sector <= 0.01:
            sector += 360
            
        if j % 2 == 0:
            sum_even += sector
        else:
            sum_odd += sector

    if abs(sum_even - 180) > 0.1 or abs(sum_odd - 180) > 0.1:
        return False

    return True

def main():
    parser = argparse.ArgumentParser(description="Z3 Solver for Symmetric Flat-Foldable Origami.")
    parser.add_argument('-n', type=int, default=1, help="Number of patterns to generate.")
    parser.add_argument('--output', type=str, default='./output8/', help="Output directory.")
    parser.add_argument('--template', type=str, default='template_9x9.json', help="Input template JSON.")
    parser.add_argument('--threshold', type=float, default=0.05, help="Similarity threshold (0.0 to 1.0, fraction of edges that can differ to be in same group).")
    parser.add_argument('--density', type=float, default=0.1, help="Target density of active creases (0.0 to 1.0).")
    args = parser.parse_args()

    with open(args.template, 'r') as f:
        base_data = json.load(f)

    nodes = base_data['nodes']
    nodes_dict = {int(k): tuple(v) for k, v in nodes.items()}
    edges_list = base_data['edges']
    num_edges = len(edges_list)

    # 1. Map mirrored nodes across the y-axis
    node_mirror = {}
    for k, (x, y) in nodes_dict.items():
        for mk, (mx, my) in nodes_dict.items():
            if abs(x + mx) < 0.01 and abs(y - my) < 0.01:
                node_mirror[k] = mk
                break

    # 2. Map mirrored edges
    edge_mirror = {}
    for idx, edge in enumerate(edges_list):
        u, v = edge['u'], edge['v']
        mu, mv = node_mirror[u], node_mirror[v]
        for midx, medge in enumerate(edges_list):
            if (medge['u'] == mu and medge['v'] == mv) or (medge['u'] == mv and medge['v'] == mu):
                edge_mirror[idx] = midx
                break

    solver = Solver()
    E = [Int(f'e_{i}') for i in range(num_edges)]

    # 3. Domain Constraints (-1 = Valley, 0 = Flat, 1 = Mountain)
    for i in range(num_edges):
        solver.add(Or(E[i] == -1, E[i] == 0, E[i] == 1))

    # 4. Symmetry Constraints
    for i in range(num_edges):
        solver.add(E[i] == E[edge_mirror[i]])

    print("Precomputing node constraints...")
    # 5. Node Constraints (Maekawa & Kawasaki for interior nodes)
    for c, coords in nodes_dict.items():
        incident = []
        for idx, edge in enumerate(edges_list):
            if edge['u'] == c:
                incident.append((idx, get_angle(c, edge['v'], nodes_dict)))
            elif edge['v'] == c:
                incident.append((idx, get_angle(c, edge['u'], nodes_dict)))

        incident.sort(key=lambda x: x[1])
        edge_indices = [x[0] for x in incident]
        angles = [x[1] for x in incident]

        # Explicit degree-2 active constraint: if exactly 2 edges are active, they must be equal
        # This applies to all nodes, including boundary ones.
        if len(edge_indices) >= 2:
            for i, j in itertools.combinations(range(len(edge_indices)), 2):
                idx_i = edge_indices[i]
                idx_j = edge_indices[j]
                others = [edge_indices[k] for k in range(len(edge_indices)) if k != i and k != j]
                
                # Condition: E[idx_i] != 0 AND E[idx_j] != 0 AND all other incident edges are 0
                cond = [E[idx_i] != 0, E[idx_j] != 0]
                for o_idx in others:
                    cond.append(E[o_idx] == 0)
                
                solver.add(Implies(And(cond), E[idx_i] == E[idx_j]))

        if is_boundary(c, nodes_dict):
            continue

        valid_clauses = []
        for assign in itertools.product([-1, 0, 1], repeat=len(incident)):
            if is_valid_vertex(assign, angles):
                clause = And([E[edge_indices[k]] == val for k, val in enumerate(assign)])
                valid_clauses.append(clause)

        if valid_clauses:
            solver.add(Or(valid_clauses))

    # 6. Density Constraint
    target_active = int(num_edges * args.density)
    active_flags = [If(E[i] != 0, 1, 0) for i in range(num_edges)]
    total_active = Sum(active_flags)
    
    solver.add(total_active >= target_active - 4)
    solver.add(total_active <= target_active + 4)

    os.makedirs(args.output, exist_ok=True)

    clusters = [] # List of (representative_discrete_pattern, cluster_id)
    cluster_counts = {} # cluster_id -> number of patterns in cluster

    for i in range(args.n):
        print(f"Solving symmetric pattern {i+1}/{args.n}...")
        if solver.check() == sat:
            model = solver.model()
            
            # 0. Get discrete pattern for similarity grouping
            discrete_pattern = [model[E[j]].as_long() for j in range(num_edges)]
            
            # Find or create cluster
            current_cluster_id = None
            max_diff = num_edges * args.threshold
            
            for rep, cid in clusters:
                diff = sum(1 for x, y in zip(discrete_pattern, rep) if x != y)
                if diff <= max_diff:
                    current_cluster_id = cid
                    break
            
            if current_cluster_id is None:
                current_cluster_id = len(clusters)
                clusters.append((discrete_pattern, current_cluster_id))
            
            cluster_counts[current_cluster_id] = cluster_counts.get(current_cluster_id, 0) + 1
            
            # 1. Group edges that must have identical numerical values
            # (connected by degree-2 active vertices or tied via symmetry)
            parent = list(range(num_edges))
            def find(i):
                if parent[i] == i: return i
                parent[i] = find(parent[i])
                return parent[i]
            def union(i, j):
                root_i, root_j = find(i), find(j)
                if root_i != root_j: parent[root_i] = root_j

            # Symmetry grouping
            for j in range(num_edges):
                union(j, edge_mirror[j])

            # Degree-2 active vertex grouping
            for c in nodes_dict:
                node_incident = []
                for idx, edge in enumerate(edges_list):
                    if edge['u'] == c or edge['v'] == c:
                        if model[E[idx]].as_long() != 0:
                            node_incident.append(idx)
                if len(node_incident) == 2:
                    union(node_incident[0], node_incident[1])

            # 2. Assign one random value per group
            group_assignments = {}
            out_data = json.loads(json.dumps(base_data))
            
            for j in range(num_edges):
                root = find(j)
                if root not in group_assignments:
                    val = model[E[j]].as_long()
                    if val == 1:
                        group_assignments[root] = random.choice(POS_VALUES)
                    elif val == -1:
                        group_assignments[root] = random.choice(NEG_VALUES)
                    else:
                        group_assignments[root] = 0.0
                
                out_data['edges'][j]['value'] = group_assignments[root]

            active_count = sum(1 for edge in out_data['edges'] if edge['value'] != 0.0)

            cluster_dir = os.path.join(args.output, f'group_{current_cluster_id}')
            os.makedirs(cluster_dir, exist_ok=True)
            
            out_filename = f'pattern_{cluster_counts[current_cluster_id]}.json'
            out_path = os.path.join(cluster_dir, out_filename)
            
            with open(out_path, 'w') as f:
                json.dump(out_data, f, indent=4)
                
            print(f"[{i+1}/{args.n}] Success: {active_count} creases -> {out_path} (Group {current_cluster_id})")

            # 7. Blocking Clause
            block = []
            for j in range(num_edges):
                block.append(E[j] != model[E[j]])
            solver.add(Or(block))
        else:
            print(f"[{i+1}/{args.n}] UNSAT: No further solutions found satisfying the constraints.")
            break

    print(f"\nGeneration complete. Found {len(clusters)} unique groups across {sum(cluster_counts.values())} patterns.")
    for cid, count in cluster_counts.items():
        print(f"  Group {cid}: {count} patterns")

if __name__ == "__main__":
    main()