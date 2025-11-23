# -*- coding: utf-8 -*-
"""
symmetry.py

- spglib 을 이용해 edge center 의 공간군 대칭 궤도(orbit)를 묶고
- 각 orbit 별로 "대표 edge" 에만 회전 각도를 지정한 다음
- 같은 orbit 에 속한 edge 들에 동일 각도를 복사하는 헬퍼.

Builder 안에서는 직접 쓰지 않고,
사용자가 필요하면:

    mgr = EdgeSymmetryManager(topology, spacegroup_number)
    groups = mgr.edge_groups
    indep  = mgr.get_independent_edges()

처럼 orbit 정보를 조회해서
rotating_angle_list 를 구성하는 용도로 사용 가능.
"""

import numpy as np
import spglib


class EdgeSymmetryManager:
    """
    Edge center (두 노드의 중점) 를 기준으로 spglib symmetry orbit을 구성.

    Attributes
    ----------
    topology : Topology
        topology.atoms, topology.edge_indices, topology.neighbor_list 등을 가진 객체
    spacegroup_number : int
        spglib 공간군 번호
    edge_groups : list[list[int]]
        같은 대칭 궤도에 속한 edge 인덱스들의 리스트
    """

    def __init__(self, topology, spacegroup_number):
        self.topology = topology
        self.spacegroup_number = int(spacegroup_number)

        self._edge_centers_frac = self._compute_edge_centers()
        self.edge_groups = self._compute_edge_orbits()

    # --------------------------------------------------------
    #  내부 유틸
    # --------------------------------------------------------
    def _compute_edge_centers(self):
        """
        edge_indices 에 대해 (node1,node2) 의 fractional 중점을 계산.
        """
        topo = self.topology
        fracs = topo.atoms.get_scaled_positions()
        centers = []

        for e in topo.edge_indices:
            n1, n2 = topo.neighbor_list[e]
            i1, i2 = n1.index, n2.index
            c = 0.5 * (fracs[i1] + fracs[i2])
            centers.append(c % 1.0)

        return np.asarray(centers, dtype=float)

    def _compute_edge_orbits(self, tol=1e-3):
        """
        spglib.get_symmetry_from_database 를 이용해 edge center 들을
        공간군 대칭 궤도(orbit)로 묶음.

        Returns
        -------
        edge_groups : list[list[int]]
            각 orbit 에 해당하는 edge index 리스트.
        """
        sym = spglib.get_symmetry_from_database(self.spacegroup_number)
        R_list = sym["rotations"]
        t_list = sym["translations"]

        centers = self._edge_centers_frac
        n_edges = len(centers)

        groups = []  # list of [edge_idx, edge_idx, ...]
        for i in range(n_edges):
            ci = centers[i]
            matched = False

            for g in groups:
                rep_idx = g[0]
                cj = centers[rep_idx]

                # rep center 를 모든 symmetry op 에 적용해서
                # ci 와 가까운지 확인
                for R, t in zip(R_list, t_list):
                    new = (R @ cj + t) % 1.0
                    diff = (ci - new + 0.5) % 1.0 - 0.5
                    if np.linalg.norm(diff) < tol:
                        g.append(i)
                        matched = True
                        break
                if matched:
                    break

            if not matched:
                groups.append([i])

        return groups

    # --------------------------------------------------------
    #  Public API
    # --------------------------------------------------------
    def get_independent_edges(self):
        """
        각 orbit 마다 대표 edge index (첫 번째 원소) 만 추려서 반환.

        Returns
        -------
        list[int]
            orbit 별 대표 edge index
        """
        indep = []
        for g in self.edge_groups:
            if not g:
                continue
            indep.append(g[0])
        return indep

    def propagate_angles(self, angle_by_edge):
        """
        orbit 구조를 이용해 각도를 전파.

        Parameters
        ----------
        angle_by_edge : dict[int, float]
            대표 edge 에 대해 설정한 angle 을
            같은 orbit 내 다른 edge 들에도 복사하는 용도.

        Returns
        -------
        dict[int, float]
            모든 edge index 에 대해 angle 이 채워진 사전.
            (대표 edge 에 angle 이 없으면 해당 그룹은 건너뜀)
        """
        out = dict(angle_by_edge)
        for group in self.edge_groups:
            if not group:
                continue
            rep = group[0]
            if rep not in angle_by_edge:
                continue
            ang = angle_by_edge[rep]
            for e_idx in group:
                out[e_idx] = ang
        return out
