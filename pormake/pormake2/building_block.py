import numpy as np
import copy
import os
import ase
import ase.visualize
from ase.utils import natural_cutoffs
from .local_structure import LocalStructure
from .log import logger
from .utils import read_budiling_block_xyz, write_molecule_cif


class BuildingBlock:
    def __init__(self, bb_file, local_structure_func=None):
        self.atoms = read_budiling_block_xyz(bb_file)
        self.name = self.atoms.info["name"]
        self.connection_point_indices = np.array(self.atoms.info["cpi"])
        self._bonds = self.atoms.info["bonds"]
        self._bond_types = self.atoms.info["bond_types"]
        self.local_structure_func = local_structure_func

        self.check_bonds()
        # metal 판별: 파일명이 'M'로 시작하면 metal로 간주
        filename = os.path.basename(bb_file) if isinstance(bb_file, str) else ""
        self.is_metal = filename.upper().startswith("M")
        # 빠른 충돌검사용 대략 반경(원자 위치의 중심에서 최대 거리 + 마진)
        self.bounding_radius = self._estimate_bounding_radius()
        # 현재 변환(4x4): 단순히 추적용(필요시 업데이트)
        self.transform = np.eye(4)

    def copy(self):
        return copy.deepcopy(self)

    def _estimate_bounding_radius(self, margin=1.5):
        """원자 위치의 중심으로부터 최대 거리 + margin(Å) 반환"""
        pos = self.atoms.get_positions()
        center = np.mean(pos, axis=0)
        dists = np.linalg.norm(pos - center, axis=1)
        return float(np.max(dists) + margin)

    def rotate(self, axis, angle_deg, center=None):
        """
        axis: 길이 3 벡터
        angle_deg: 회전 각도(도)
        center: 회전 중심 좌표(없으면 connection points의 centroid 사용)
        """
        if center is None:
            center = self.centroid

        axis = np.asarray(axis, dtype=float)
        if np.linalg.norm(axis) == 0.0:
            raise ValueError("rotation axis must be non-zero")
        axis = axis / np.linalg.norm(axis)
        theta = np.deg2rad(angle_deg)
        ax, ay, az = axis
        K = np.array([[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]], dtype=float)
        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

        pos = self.atoms.get_positions() - center
        pos = pos @ R.T
        pos = pos + center
        self.atoms.set_positions(pos)
        # transform 추적(간단 적용)
        T = np.eye(4)
        T[:3, :3] = R
        self.transform = T @ self.transform

    def make_chiral_building_block(self):
        _bb = self.copy()
        _bb.atoms.set_positions(-_bb.atoms.get_positions())
        return _bb

    def local_structure(self):
        connection_points = self.atoms[self.connection_point_indices].positions
        return LocalStructure(
            connection_points,
            self.connection_point_indices,
            normalization_func=self.local_structure_func,
        )

    def set_centroid(self, centroid):
        """
        Set centroid of connection points.
        """
        positions = self.atoms.positions
        # Move centroid to zero.
        positions = positions - self.centroid
        # Recentroid by given value.
        positions = positions + centroid
        self.atoms.set_positions(positions)

    @property
    def centroid(self):
        centroid = np.mean(self.connection_points, axis=0)
        return centroid

    @property
    def connection_points(self):
        return self.atoms[self.connection_point_indices].positions

    @property
    def n_connection_points(self):
        return len(self.connection_point_indices)

    @property
    def lengths(self):
        dists = self.connection_points - self.centroid
        norms = np.linalg.norm(dists, axis=1)
        return norms

    @property
    def is_edge(self):
        return self.n_connection_points == 2

    @property
    def is_node(self):
        return not self.is_edge

    @property
    def bonds(self):
        if self._bonds is None:
            self.calculate_bonds()

        return self._bonds

    @property
    def bond_types(self):
        if self._bond_types is None:
            self.calculate_bonds()

        return self._bond_types

    @property
    def n_atoms(self):
        return len(self.atoms)

    def check_bonds(self):
        if self._bonds is None:
            self.calculate_bonds()

        # Check whether all atoms has bond or not.
        indices = set(np.array(self._bonds).reshape(-1))
        # X_indices = set([a.index for a in self.atoms if a.symbol == "X"])
        atom_indices = set([a.index for a in self.atoms])

        sub = list(atom_indices - indices)

        if len(sub) != 0:
            pair = [(i, self.atoms.symbols[i]) for i in sub]
            logger.warning(
                "There are atoms without bond: %s, %s.",
                self.name,
                pair,
            )
            # logger.warning("Make new bond for X.")

    def calculate_bonds(self):
        logger.debug("Start calculating bonds.")

        r = self.atoms.positions
        c = 1.2 * np.array(natural_cutoffs(self.atoms))

        diff = r[np.newaxis, :, :] - r[:, np.newaxis, :]
        norms = np.linalg.norm(diff, axis=-1)
        cutoffs = c[np.newaxis, :] + c[:, np.newaxis]

        IJ = np.argwhere(norms < cutoffs)
        I = IJ[:, 0]
        J = IJ[:, 1]

        indices = I < J

        I = I[indices]
        J = J[indices]

        self._bonds = np.stack([I, J], axis=1)
        self._bond_types = ["S" for _ in self.bonds]

    def view(self, *args, **kwargs):
        ase.visualize.view(self.atoms, *args, **kwargs)

    def __repr__(self):
        msg = "BuildingBlock: {}, # of connection points: {}".format(
            self.name, self.n_connection_points
        )
        return msg

    def write_cif(self, filename):
        write_molecule_cif(filename, self.atoms, self.bonds, self.bond_types)

    def find_furthest_atom_index(self):
        # Read the XYZ file
        edge = self
        atoms = self.atoms

        # Extract symbols and positions
        positions = atoms.get_positions()

        # Find the indices of the two atoms with the given symbol
        indices = edge.connection_point_indices
        if len(indices) != 2:
            raise ValueError("Number of edge connection point is not 2")

        # Get the coordinates of the two atoms
        coord1 = positions[indices[0]]
        coord2 = positions[indices[1]]

        # Define the axis vector
        axis_vector = coord2 - coord1
        axis_unit_vector = axis_vector / np.linalg.norm(axis_vector)

        # Calculate the projection of each atom onto the axis
        projections = np.dot(positions - coord1, axis_unit_vector)

        # Find the index of the atom with the maximum distance from the axis
        distances = np.linalg.norm(
            (positions - coord1) - np.outer(projections, axis_unit_vector),
            axis=1,
        )
        furthest_atom_index = np.argmax(distances)

        return furthest_atom_index
