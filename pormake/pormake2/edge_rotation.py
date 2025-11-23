# -*- coding: utf-8 -*-
"""
edge_rotation.py

- Edge 회전(rotate_edge)
- vdW 기반 Clash 계산(CollisionChecker)
- 회전 각도 스캔 및 최적 회전 선택(FindBestRotation)

Builder 쪽에서는
  1) 이 모듈로 clash / min_gap / energy를 미리 평가해서
  2) 가장 좋은 각도 리스트 rotating_angle_list 를 만든 다음
  3) Builder.build(..., rotating_angle_list=angles) 로 넘겨주면 됨.
"""

import math
import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from scipy.spatial.transform import Rotation as R

# ------------------------------------------------------------
# vdW radius table (Å)
#  - 대부분은 ASE covalent_radii 기반
#  - NaN / 없는 값들은 1.70 으로 통일
#  - 'X' 는 연결용 dummy atom → 0.0
# ------------------------------------------------------------
VDW_TABLE = {
    "Ag": 1.720,
    "Al": 1.840,
    "B": 1.920,
    "Ba": 2.490,
    "Be": 1.530,
    "Bi": 2.070,
    "Br": 1.850,
    "C": 1.700,
    "Ca": 2.310,
    "Cd": 1.580,
    "Ce": 1.700,  # NaN → 1.700
    "Cl": 1.750,
    "Co": 1.700,
    "Cr": 1.700,
    "Cs": 3.430,
    "Cu": 1.400,
    "Dy": 1.700,  # NaN → 1.700
    "Er": 1.700,  # NaN → 1.700
    "Eu": 1.700,  # NaN → 1.700
    "F": 1.470,
    "Fe": 1.700,
    "Ga": 1.870,
    "Gd": 1.700,  # NaN → 1.700
    "Ge": 2.110,
    "H": 1.200,
    "Hf": 1.700,  # NaN → 1.700
    "Ho": 1.700,  # NaN → 1.700
    "I": 1.980,
    "In": 1.930,
    "Ir": 1.700,  # NaN → 1.700
    "K": 2.750,
    "La": 1.700,  # NaN → 1.700
    "Li": 1.820,
    "Lu": 1.700,  # NaN → 1.700
    "Mg": 1.730,
    "Mn": 1.700,  # NaN → 1.700
    "Mo": 1.700,  # NaN → 1.700
    "N": 1.550,
    "Na": 2.270,
    "Nd": 1.700,  # NaN → 1.700
    "Ni": 1.630,
    "O": 1.520,
    "P": 1.800,
    "Pd": 1.630,
    "Pr": 1.700,  # NaN → 1.700
    "Pt": 1.750,
    "Rh": 1.700,  # NaN → 1.700
    "S": 1.800,
    "Sc": 1.700,  # NaN → 1.700
    "Se": 1.900,
    "Si": 2.100,
    "Sm": 1.700,  # NaN → 1.700
    "Sn": 2.170,
    "Tb": 1.700,  # NaN → 1.700
    "Ti": 1.700,  # NaN → 1.700
    "Tm": 1.700,  # NaN → 1.700
    "U": 1.860,
    "W": 1.700,   # NaN → 1.700
    "Y": 1.700,   # NaN → 1.700
    "Yb": 1.700,  # NaN → 1.700
    "Zn": 1.390,
    "Zr": 1.700,  # NaN → 1.700
    "X": 0.0,     # connection point
}


def _vdw_radius(symbol):
    """vdW radius lookup."""
    sym = symbol.capitalize()
    return float(VDW_TABLE.get(sym, 1.70))


# ------------------------------------------------------------
#  Edge 회전 유틸
# ------------------------------------------------------------
def rotate_edge(edge, angle_deg, inplace=False):
    """
    Edge BuildingBlock을 connection axis 기준으로 angle_deg(deg)만큼 회전.

    Parameters
    ----------
    edge
        BuildingBlock 인스턴스라고 가정. 최소한
        - edge.atoms      : ase.Atoms
        - edge.connection_points : (2, 3) array-like
      를 가지고 있어야 한다.
    angle_deg : float
        회전 각도 (degree).
    inplace : bool
        True 이면 edge.atoms 를 직접 수정하고, 그 Atoms 를 반환.
        False 이면 복사본을 회전시켜 반환(원본은 그대로).

    Returns
    -------
    ase.Atoms
        회전된 Atoms 객체.
    """
    atoms = edge.atoms if inplace else edge.atoms.copy()

    cps = np.asarray(edge.connection_points, dtype=float)
    if cps.shape[0] < 2:
        raise ValueError("Edge must have at least 2 connection points for rotation.")
    axis_start = cps[0]
    axis_end = cps[1]

    axis_vec = axis_end - axis_start
    norm = np.linalg.norm(axis_vec)
    if norm < 1e-12:
        raise ValueError("Connection points are identical; cannot define rotation axis.")
    axis_vec /= norm

    angle_rad = np.deg2rad(angle_deg)
    rot = R.from_rotvec(angle_rad * axis_vec)

    pos = atoms.get_positions()
    pos_rel = pos - axis_start
    pos_rot = rot.apply(pos_rel)
    atoms.set_positions(pos_rot + axis_start)

    return atoms


# ------------------------------------------------------------
#  Clash / min_gap 계산기
# ------------------------------------------------------------
class CollisionChecker:
    """
    충돌(clash) 계산기.

    mode:
        - 'strict' : 더 엄격한 기준 (min_scale=1.0, MIC 사용, same-BB 포함)
        - 'loose'  : 완화된 기준 (min_scale<1, same-BB 무시, MIC 기본 off)
    """

    def __init__(self, mode="loose", min_scale=0.95):
        if mode not in ("strict", "loose"):
            raise ValueError("mode must be 'strict' or 'loose'.")
        self.mode = mode
        self.min_scale = float(min_scale)

    def evaluate(self, atoms_list, cell=None, pbc=None):
        """
        atoms_list: [(Atoms, tag_string), ...]
            tag_string는 'node:0', 'edge:3' 같은 식으로 아무 문자열이면 됨.

        Returns
        -------
        n_clash : int
            vdW 기준으로 겹친(충돌) 쌍의 개수.
        min_gap : float
            gap = d_actual - (scale * (R_vdW_i + R_vdW_j)) 의 최소값.
            음수면 겹치고, 양수면 여유가 있는 상태.
        """
        use_mic = (self.mode == "strict")
        if pbc is not None:
            pbc = np.array(pbc, dtype=bool)

        n_clash = 0
        min_gap = float("inf")

        for ia, (atoms_a, tag_a) in enumerate(atoms_list):
            pos_a = atoms_a.get_positions()
            sym_a = atoms_a.get_chemical_symbols()

            for ib, (atoms_b, tag_b) in enumerate(atoms_list):
                if ib < ia:
                    continue

                same_bb = (ia == ib)
                # loose 모드에서는 같은 BB 내 충돌은 무시
                if same_bb and self.mode == "loose":
                    continue

                pos_b = atoms_b.get_positions()
                sym_b = atoms_b.get_chemical_symbols()

                for i, ra in enumerate(pos_a):
                    for j, rb in enumerate(pos_b):
                        if same_bb and j <= i:
                            # 같은 Atoms 객체에서는 (i<j)만 보도록
                            continue

                        diff = rb - ra
                        if use_mic and (cell is not None) and (pbc is not None) and np.any(pbc):
                            diff, _ = find_mic(diff, cell, pbc)
                        d = np.linalg.norm(diff)

                        Ra = _vdw_radius(sym_a[i])
                        Rb = _vdw_radius(sym_b[j])

                        # strict 모드에서는 min_scale = 1.0으로 고정
                        scale = self.min_scale if self.mode == "loose" else 1.0
                        allowed = scale * (Ra + Rb)
                        gap = d - allowed

                        if gap < 0.0:
                            n_clash += 1
                        if gap < min_gap:
                            min_gap = gap

        if min_gap is float("inf"):
            # pair가 하나도 없는 경우, 그냥 큰 양수로
            min_gap = 1e9

        return n_clash, min_gap


# ------------------------------------------------------------
#  (옵션) Lennard-Jones 기반 에너지 계산
# ------------------------------------------------------------
def lj_energy(atoms, epsilon=0.1, sigma=1.0, cell=None, pbc=None, use_mic=True):
    """
    매우 단순한 Lennard-Jones 합 에너지 계산 (테스트용/비정밀).
    """
    positions = atoms.get_positions()
    n = len(atoms)
    total = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            diff = positions[j] - positions[i]
            if use_mic and (cell is not None) and (pbc is not None):
                diff, _ = find_mic(diff, cell, pbc)
            r = np.linalg.norm(diff)
            if r <= 1e-8:
                continue
            t = sigma / r
            total += 4 * epsilon * (t**12 - t**6)

    return total


# ------------------------------------------------------------
#  회전 각도 스캔 및 최적 회전 선택
# ------------------------------------------------------------
class RotationEvalResult:
    """
    하나의 edge에 대해, 여러 회전각을 스캔한 결과를 담는 컨테이너.

    각 angle_deg 마다
        - n_clash
        - min_gap
        - energy (optional)
    를 기록하고, best_angle / best_score 등을 쉽게 꺼낼 수 있게 한다.
    """

    def __init__(self, edge_index, angles):
        self.edge_index = edge_index
        self.angles = list(angles)
        self.n_clash = {a: None for a in self.angles}
        self.min_gap = {a: None for a in self.angles}
        self.energy = {a: None for a in self.angles}

    def set_result(self, angle, n_clash, min_gap, energy=None):
        self.n_clash[angle] = int(n_clash)
        self.min_gap[angle] = float(min_gap)
        if energy is not None:
            self.energy[angle] = float(energy)

    def best_by_clash_then_gap(self):
        """
        (n_clash, -min_gap) 기준으로 가장 좋은 angle 선택.
        """
        best_angle = None
        best_score = None

        for a in self.angles:
            nc = self.n_clash[a]
            mg = self.min_gap[a]
            if nc is None or mg is None:
                continue
            score = (nc, -mg)
            if (best_score is None) or (score < best_score):
                best_score = score
                best_angle = a

        return best_angle, best_score

    def best_by_energy(self):
        """
        energy 기준으로 최소값 angle 선택 (energy 가 모두 None 이면 None).
        """
        best_angle = None
        best_e = None
        for a in self.angles:
            e = self.energy.get(a, None)
            if e is None:
                continue
            if (best_e is None) or (e < best_e):
                best_e = e
                best_angle = a
        return best_angle, best_e


class FindBestRotation:
    """
    한 edge(혹은 여러 edge)에 대해, 주어진 angle 후보들 중
    clash / min_gap / energy 기준으로 최적 회전을 찾는 유틸 클래스.

    사용 예시(의도):

        finder = FindBestRotation(
            mode="strict",   # 'strict' or 'loose'
            use_energy=True,
            angles=list(range(0, 360, 30)),
        )

        # context_atoms: 이미 배치된 노드/엣지들을 (Atoms, tag) 리스트로 넣기
        best_angle, eval_result = finder.find_best_for_edge(
            edge_bb, context_atoms, cell=cell, pbc=pbc
        )

        # Builder.build 호출 전에 rotating_angle_list[e_index] = best_angle 로 채우기
    """

    def __init__(self, mode="loose", min_scale=0.95, use_energy=False, angles=None):
        self.collision_checker = CollisionChecker(mode=mode, min_scale=min_scale)
        self.use_energy = bool(use_energy)
        if angles is None:
            angles = list(range(0, 360, 30))
        self.angles = list(angles)

    def find_best_for_edge(self, edge_bb, context_atoms, cell=None, pbc=None, edge_index=0):
        """
        edge_bb   : 회전시킬 Edge BuildingBlock
        context_atoms : [(Atoms, tag), ...], edge_bb를 제외한 주변 환경
        """
        res = RotationEvalResult(edge_index=edge_index, angles=self.angles)

        for ang in self.angles:
            rotated = rotate_edge(edge_bb, ang, inplace=False)
            atoms_list = list(context_atoms) + [(rotated, f"edge:{edge_index}@{ang}")]
            n_clash, min_gap = self.collision_checker.evaluate(
                atoms_list, cell=cell, pbc=pbc
            )

            if self.use_energy:
                # edge만의 내부 에너지 정도만 대략 보는 용도라면 rotated만 넘겨도 됨.
                e = lj_energy(rotated, cell=cell, pbc=pbc, use_mic=True)
            else:
                e = None

            res.set_result(ang, n_clash, min_gap, e)

        # 기본은 clash → min_gap 기준으로 우선 선택
        best_ang, score = res.best_by_clash_then_gap()
        return best_ang, res
