# -*- coding: utf-8 -*-
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .framework import Framework
from .local_structure import LocalStructure
from .locator import Locator
from .log import logger
from .scaler import Scaler
from .edge_rotation import rotate_edge, CollisionChecker
from .symmetry import EdgeSymmetryManager


# --------------------- Builder ---------------------
class Builder:
    def __init__(self, locator=None, scaler=None):
        if locator is None:
            self.locator = Locator()
        else:
            self.locator = locator
        if scaler is None:
            self.scaler = Scaler()
        else:
            self.scaler = scaler

    def make_bbs_by_type(self, topology, node_bbs, edge_bbs=None):
        """
        Make bbs for Builder.build by node and edge type.

        Args:
            node_bbs: dict of list like containing node building blocks.
                The key is the type of node (integer).
            edge_bbs: dict containing edge building blocks. The key is the
                type of edge (tuple of two integers).
        """
        bbs = [None] * topology.n_slots

        for i in topology.node_indices:
            t = topology.node_types[i]
            bbs[i] = node_bbs[t].copy()

        if edge_bbs is None:
            # Empty dictionary.
            edge_bbs = {}

        # Log undefined edge building blocks.
        for t in topology.unique_edge_types:
            t = tuple(t)
            if t not in edge_bbs:
                logger.info(
                    "No edge building block for type %s in edge_bbs.", t
                )

        for i in topology.edge_indices:
            t = tuple(topology.edge_types[i])
            if t in edge_bbs:
                if edge_bbs[t] is None:
                    continue
                bbs[i] = edge_bbs[t].copy()

        return bbs

    def build_by_type(
        self,
        topology,
        node_bbs,
        edge_bbs=None,
        first_valid_edge_index=0,
        **kwargs,
    ):
        bbs = self.make_bbs_by_type(topology, node_bbs, edge_bbs)
        return self.build(topology, bbs, first_valid_edge_index, **kwargs)

    def build(self, topology, bbs, first_valid_edge_index, permutations=None, **kwargs):
        """
        Build a framework from a topology and building blocks.

        New options (edge orbit rotation + collision avoidance)
        ------------------------------------------------------
        edge_collision_avoidance : bool
            - False (default): 기존 방식 유지. (rotating_angle_list가 있으면 그대로 사용)
            - True : 공간군 기반 orbit으로 edge를 그룹화한 뒤,
                     30° 간격(기본)으로 회전 각도를 탐색하며
                     노드-엣지 / 엣지-엣지 충돌을 최소화하는 각도 선택.

        collision_mode : {"loose", "strict"}, default "loose"
            - "loose" : min_scale < 1.0 사용, vdW 반경을 약간 줄여서 충돌 기준 완화.
            - "strict": min_scale = 1.0, MIC 사용, 더 엄격한 충돌 판정.

        collision_min_scale : float, default 0.95
            - loose 모드에서만 사용. 유효 거리 = min_scale * (R_i + R_j)

        edge_angle_step : int, default 30
            - orbit 기반 회전에서 사용하는 각도 간격 (deg).
              예: 30 → 0, 30, 60, ..., 330

        edge_cd_passes : int, default 1
            - orbit 그룹별 좌표강하(coordinate descent)를 몇 번 반복할지.

        rotating_angle_list : list[float]
            - edge_collision_avoidance == False 일 때만 사용.
            - topology.edge_indices를 enumerate한 순서의 index i에 대해
              angle = rotating_angle_list[i] 를 그대로 적용.
        """
        # Parse keyword arguments.
        max_n_slices = kwargs.get("accuracy", 6)

        # Edge orbit-based rotation & collision options
        edge_collision_avoidance = kwargs.get("edge_collision_avoidance", False)
        collision_mode = kwargs.get("collision_mode", "loose")
        collision_min_scale = kwargs.get("collision_min_scale", 0.95)
        edge_angle_step = int(kwargs.get("edge_angle_step", 30))
        edge_cd_passes = int(kwargs.get("edge_cd_passes", 1))
        applied_edge_angles = {}  # {edge_index: angle_deg} - 결과 저장용

        # Empty dictionary.
        if permutations is None:
            permutations = {}

        logger.debug("Builder.build starts.")
        locator = self.locator

        # Determine space group number (for orbit grouping)
        current_file = Path(__file__).resolve()
        current_dir = current_file.parent
        target_file = current_dir / "database" / "spacegroup.json"
        try:
            with open(target_file, "r") as json_file:
                _spacegroup_dict = json.load(json_file)
        except FileNotFoundError:
            _spacegroup_dict = {}

        spacegroup_name = getattr(topology, "spacegroup", None)
        spacegroup_number = _spacegroup_dict.get(spacegroup_name, 1)
        if "spg" in kwargs:
            spacegroup_number = kwargs["spg"]

        # Locate nodes and edges.
        located_bbs = [None for _ in range(topology.n_slots)]

        _permutations = [None for _ in range(topology.n_slots)]
        for i, perm in permutations.items():
            _permutations[i] = np.array(perm)
        permutations = _permutations

        slot_min_rmsd = defaultdict(lambda: -1.0)

        # ---------- Locate nodes ----------
        for i in topology.node_indices:
            node_bb = bbs[i]
            target = topology.local_structure(i)

            if permutations[i] is not None:
                perm = permutations[i]
                logger.info(
                    "Use given permutation for node slot index %d, permutation: %s",
                    i,
                    perm,
                )
                located_node, rmsd = locator.locate_with_permutation(target, node_bb, perm)
                logger.info("Pre-location of node slot %d, RMSD: %.2E", i, rmsd)
                located_bbs[i] = located_node
                continue

            t = topology.get_node_type(i)
            key = (t, node_bb.name)
            if slot_min_rmsd[key] < 0.0:
                rmsd = locator.calculate_rmsd(target, node_bb, max_n_slices=max_n_slices)
                chiral_node_bb = node_bb.make_chiral_building_block()
                c_rmsd = locator.calculate_rmsd(target, chiral_node_bb)
                slot_min_rmsd[key] = min(rmsd, c_rmsd)
                logger.info(
                    "== Min RMSD of (node type: %s, node bb: %s): %.2E",
                    *key,
                    slot_min_rmsd[key],
                )

            located_node, perm, rmsd = locator.locate(target, node_bb)
            logger.info(
                "Pre-location at node slot %d, (node type: %s, node bb: %s), RMSD: %.2E",
                i,
                *key,
                rmsd,
            )
            ratio = rmsd / slot_min_rmsd[key]
            if ratio > 1.01:
                located_node, perm, rmsd = locator.locate(target, node_bb, max_n_slices=max_n_slices)
                logger.info(
                    "RMSD > MIN_RMSD*1.01, relocate Node %d with %d trial orientations, RMSD: %.2E",
                    i,
                    max_n_slices**3,
                    rmsd,
                )

            ratio = rmsd / slot_min_rmsd[key]
            if ratio > 1.01:
                node_bb = node_bb.make_chiral_building_block()
                located_node, perm, rmsd = locator.locate(target, node_bb, max_n_slices=max_n_slices)
                logger.info(
                    "RMSD > MIN_RMSD*1.01, relocate Node %d with %d trial orientations and chiral building block, RMSD: %.2E",
                    i,
                    max_n_slices**3,
                    rmsd,
                )

            if (ratio < 0.99) and (slot_min_rmsd[key] > 1e-3):
                message = (
                    "MIN_RMSD is not correct. Topology: %s; Slot: %s; Building block: %s; rmsd: %.3E."
                    % (topology, key, node_bb, rmsd)
                )
                logger.error(message)
                raise Exception(message)

            located_bbs[i] = located_node
            permutations[i] = perm

        # ---------- Append edges for scaling ----------
        for e in topology.edge_indices:
            edge_bb = bbs[e]
            if edge_bb is None:
                continue

            if permutations[e] is not None:
                logger.info(
                    "Use given permutation for edge slot %d, permutation: %s",
                    e,
                    permutations[e],
                )
                located_bbs[e] = edge_bb
                continue

            n1, n2 = topology.neighbor_list[e]
            i1 = n1.index
            i2 = n2.index

            if topology.node_types[i1] <= topology.node_types[i2]:
                perm = [0, 1]
            else:
                perm = [1, 0]

            located_bbs[e] = edge_bb
            permutations[e] = np.array(perm)

        # ---------- Scale topology ----------
        original_topology = topology
        topology, scaling_result = self.scaler.scale(
            topology=topology, bbs=located_bbs, perms=permutations, return_result=True
        )

        # ---------- Relocate / translate nodes ----------
        rmsd_values = []
        for i in topology.node_indices:
            perm = permutations[i]
            node_bb = located_bbs[i]
            target = topology.local_structure(i)
            located_node, rmsd = locator.locate_with_permutation(target, node_bb, perm)
            centroid = topology.atoms.positions[i]
            located_node.set_centroid(centroid)
            located_bbs[i] = located_node

            t = topology.node_types[i]
            logger.info(
                "Location at node slot %d, (node type: %s, node bb: %s), RMSD: %.2E",
                i,
                t,
                node_bb.name,
                rmsd,
            )
            rmsd_values.append(rmsd)
        rmsd_values = np.array(rmsd_values)

        # ---------- helpers ----------
        def find_matched_atom_indices(e):
            """
            Inputs:
                e: Edge index.
            Uses: original_topology, located_bbs, permutations.
            """
            topology_loc = original_topology
            n1, n2 = topology_loc.neighbor_list[e]
            i1 = n1.index
            i2 = n2.index
            bb1 = located_bbs[i1]
            bb2 = located_bbs[i2]

            # for i1
            for o, n in enumerate(topology_loc.neighbor_list[i1]):
                s = np.linalg.norm(n.distance_vector + n1.distance_vector)
                if s < 0.01:
                    perm = permutations[i1]
                    a1 = bb1.connection_point_indices[perm][o]
                    break
            # for i2
            for o, n in enumerate(topology_loc.neighbor_list[i2]):
                s = np.linalg.norm(n.distance_vector + n2.distance_vector)
                if s < 0.01:
                    perm = permutations[i2]
                    a2 = bb2.connection_point_indices[perm][o]
                    break
            return a1, a2

        def calc_image(ni, nj, invc):
            """
            Calculate image number for periodic boundary.
            """
            i = ni.index
            j = nj.index
            d = nj.distance_vector - ni.distance_vector
            ri = topology.atoms.positions[i]
            rj = topology.atoms.positions[j]
            image = (d - (rj - ri)) @ invc
            return image

        # ---------- Locate edges ----------
        none_edge_list = []
        logger.info("Start placing edges.")
        c = topology.atoms.cell
        invc = np.linalg.inv(topology.atoms.cell)

        ori_symbol_map = {}
        rotating_angle_list = kwargs.get("rotating_angle_list", None)

        for i_enum, e in enumerate(topology.edge_indices):
            edge_bb = located_bbs[e]
            if edge_bb is None:
                none_edge_list.append(1)
                continue
            none_edge_list.append(0)

            n1, n2 = topology.neighbor_list[e]
            i1 = n1.index
            i2 = n2.index
            bb1 = located_bbs[i1]
            bb2 = located_bbs[i2]

            a1, a2 = find_matched_atom_indices(e)
            r1 = bb1.atoms.positions[a1]
            r2 = bb2.atoms.positions[a2]
            image = calc_image(n1, n2, invc)
            d = r2 - r1 + image @ c

            centroid = r1 + 0.5 * d
            perm = permutations[e]
            target = LocalStructure(np.array([r1, r1 + d]), [i1, i2])
            located_edge, rmsd = locator.locate_with_permutation(target, edge_bb, perm)

            # --- 기존 방식: rotating_angle_list가 있고 충돌회피를 사용하지 않을 때만 즉시 회전 ---
            if (not edge_collision_avoidance) and (rotating_angle_list is not None):
                angle_deg = float(rotating_angle_list[i_enum])
                rotated_atoms = rotate_edge(located_edge, angle_deg, inplace=False)
                located_edge.atoms = rotated_atoms
                applied_edge_angles[e] = angle_deg

            located_edge.set_centroid(centroid)

            # Edge representer tags (Ar/Kr swap)
            if "edge_representer" in kwargs and i_enum == first_valid_edge_index:
                orig = located_edge.atoms[kwargs["edge_representer"]].symbol
                located_edge.atoms[kwargs["edge_representer"]].symbol = "Ar"
                located_edge.atoms[kwargs["edge_representer"]].tag = i_enum + 1
                ori_symbol_map[i_enum + 1] = orig
            elif "edge_representer" in kwargs:
                located_edge.atoms[kwargs["edge_representer"]].tag = i_enum + 1

            if "extra" in kwargs and i_enum in kwargs["extra"]:
                orig = located_edge.atoms[kwargs["edge_representer"]].symbol
                located_edge.atoms[kwargs["edge_representer"]].symbol = "Kr"
                located_edge.atoms[kwargs["edge_representer"]].tag = i_enum + 1
                ori_symbol_map[i_enum + 1] = orig

            located_bbs[e] = located_edge
            logger.debug(f"Edge {e}, RMSD: {rmsd:.2E}")

        # ---------- Orbit-based edge rotation + collision avoidance ----------
        if edge_collision_avoidance:
            logger.info(
                "Start orbit-based edge rotation with collision avoidance "
                f"(mode={collision_mode}, min_scale={collision_min_scale}, "
                f"angle_step={edge_angle_step}, passes={edge_cd_passes})"
            )

            sym_manager = EdgeSymmetryManager(topology, spacegroup_number)
            edge_groups = sym_manager.edge_groups  # list[list[int]]: edge index groups

            checker = CollisionChecker(mode=collision_mode, min_scale=collision_min_scale)
            cell = topology.atoms.cell
            pbc = topology.atoms.pbc

            for _pass in range(edge_cd_passes):
                changed = False

                for group in edge_groups:
                    if not group:
                        continue

                    # 1) context: 모든 노드 + 이 orbit에 속하지 않는 엣지들
                    atoms_context = []
                    # nodes
                    for i_node in topology.node_indices:
                        bb = located_bbs[i_node]
                        if bb is None:
                            continue
                        atoms_context.append((bb.atoms, f"node:{i_node}"))
                    # other edges
                    for e_idx in topology.edge_indices:
                        if e_idx in group:
                            continue
                        bb = located_bbs[e_idx]
                        if bb is None:
                            continue
                        atoms_context.append((bb.atoms, f"edge:{e_idx}"))

                    # 2) 후보 각도들 (0, step, 2*step, ...)
                    candidate_angles = list(range(0, 360, edge_angle_step))
                    if not candidate_angles:
                        candidate_angles = [0]

                    best_angle = None
                    best_score = None  # (n_clash, -min_gap)

                    for ang in candidate_angles:
                        trial_edges = []
                        for e_idx in group:
                            bb = located_bbs[e_idx]
                            if bb is None:
                                continue
                            rotated_atoms = rotate_edge(bb, ang, inplace=False)
                            trial_edges.append((rotated_atoms, f"edge:{e_idx}"))

                        atoms_list = atoms_context + trial_edges
                        n_clash, min_gap = checker.evaluate(atoms_list, cell=cell, pbc=pbc)
                        # n_clash 최소화 우선, 같으면 min_gap 최대화(= -min_gap 최소화)
                        score = (n_clash, -float(min_gap))

                        if (best_score is None) or (score < best_score):
                            best_score = score
                            best_angle = ang
                            # strict 모드에서 clash = 0이면 더 볼 필요 없음
                            if collision_mode == "strict" and n_clash == 0:
                                break

                    if best_angle is None:
                        best_angle = 0.0

                    # 실제 located_bbs에 반영
                    prev_angles = [applied_edge_angles.get(e_idx, None) for e_idx in group]
                    for e_idx in group:
                        bb = located_bbs[e_idx]
                        if bb is None:
                            continue
                        bb.atoms = rotate_edge(bb, best_angle, inplace=False)
                        applied_edge_angles[e_idx] = float(best_angle)

                    if any(a != best_angle for a in prev_angles):
                        changed = True

                if not changed:
                    logger.info("Edge orbit rotation converged early (no angle changes).")
                    break

            logger.info("Finished orbit-based edge rotation.")

        # ---------- Bonds within BBs ----------
        logger.info("Start finding bonds in generated framework.")
        logger.info("Start finding bonds in building blocks.")
        index_offsets = [None for _ in range(topology.n_slots)]
        index_offsets[0] = 0
        for i, bb in enumerate(located_bbs[:-1]):
            if bb is None:
                index_offsets[i + 1] = index_offsets[i] + 0
            else:
                index_offsets[i + 1] = index_offsets[i] + bb.n_atoms

        bb_bonds = []
        bb_bond_types = []
        for offset, bb in zip(index_offsets, located_bbs):
            if bb is None:
                continue
            bb_bonds.append(bb.bonds + offset)
            bb_bond_types += bb.bond_types
        bb_bonds = np.concatenate(bb_bonds, axis=0)

        # ---------- Bonds between BBs ----------
        logger.info("Start finding bonds between building blocks.")
        bonds = []
        bond_types = []
        for j in topology.edge_indices:
            a1, a2 = find_matched_atom_indices(j)
            n1, n2 = topology.neighbor_list[j]
            i1 = n1.index
            i2 = n2.index
            a1 += index_offsets[i1]
            a2 += index_offsets[i2]

            if located_bbs[j] is not None:
                perm = permutations[j]
                e1, e2 = located_bbs[j].connection_point_indices[perm] + index_offsets[j]
                bonds.append((e1, a1))
                bonds.append((e2, a2))
                bond_types += ["S", "S"]
                logger.debug("Bonds on topology edge %s are connected %s, %s.", j, bonds[-2], bonds[-1])
            else:
                bonds.append((a1, a2))
                bond_types += ["S"]
                logger.debug("Bonds on topology edge %s are connected %s.", j, bonds[-1])

        bonds = np.array(bonds)

        # ---------- All bonds ----------
        all_bonds = np.concatenate([bb_bonds, bonds], axis=0)
        all_bond_types = bb_bond_types + bond_types

        logger.info("Start making Framework instance.")
        bb_atoms_list = [v.atoms for v in located_bbs if v is not None]
        framework_atoms = sum(bb_atoms_list[1:], bb_atoms_list[0])
        framework_atoms.set_pbc(True)
        framework_atoms.set_cell(topology.atoms.cell)

        # Remove connection points (X) from the framework.
        count = 0
        new_indices = {}
        for a in framework_atoms:
            if a.symbol == "X":
                continue
            new_indices[a.index] = count
            count += 1

        def is_X(i):
            return framework_atoms[i].symbol == "X"

        XX_bonds = []
        new_bonds = []
        new_bond_types = []
        X_neighbor_list = defaultdict(list)
        for (i, j), t in zip(all_bonds, all_bond_types):
            if is_X(i) and is_X(j):
                XX_bonds.append((i, j))
            elif is_X(i):
                X_neighbor_list[i] = j
            elif is_X(j):
                X_neighbor_list[j] = i
            else:
                new_bonds.append((i, j))
                new_bond_types.append(t)

        for i, j in XX_bonds:
            new_bonds.append((X_neighbor_list[i], X_neighbor_list[j]))
            new_bond_types.append("S")

        all_bonds = [(new_indices[i], new_indices[j]) for i, j in new_bonds]
        all_bonds = np.array(all_bonds)
        all_bond_types = new_bond_types

        del framework_atoms[[a.symbol == "X" for a in framework_atoms]]

        info = {
            "topology": topology,
            "located_bbs": located_bbs,
            "permutations": permutations,
            "relax_obj": scaling_result.fun,
            "max_rmsd": np.max(rmsd_values),
            "mean_rmsd": np.mean(rmsd_values),
        }
        if applied_edge_angles:
            info["applied_edge_angles"] = applied_edge_angles
        info["spacegroup_number"] = spacegroup_number

        wrap = kwargs.get("wrap", True)
        framework = Framework(framework_atoms, all_bonds, all_bond_types, info=info, wrap=wrap)
        logger.info("Construction of framework done.")

        # Store the minimum distance to Ne atoms in the min_array
        min_array = []
        if "edge_representer" in kwargs:
            for k in range(1, topology.n_edges + 1):
                min_distance = float("inf")
                for i in range(len(framework.atoms)):
                    for j in range(i + 1, len(framework.atoms)):
                        if (
                            framework.atoms[i].tag == k
                            and framework.atoms[j].symbol == "Ne"
                        ) or (
                            framework.atoms[i].symbol == "Ne"
                            and framework.atoms[j].tag == k
                        ):
                            distance = framework.atoms.get_distance(i, j, mic=True)
                            if distance < min_distance:
                                min_distance = distance
                min_array.append(min_distance)
            for i, n in enumerate(none_edge_list):
                if n == 1:
                    min_array[i] = 0

        framework.min_array = min_array
        return framework
