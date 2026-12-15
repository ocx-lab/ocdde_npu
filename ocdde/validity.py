"""Reference-free geometry checks for sampled and user-supplied poses."""

from collections import Counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from scipy.spatial.distance import cdist, pdist

from ._geometry import _RADII, _atom_rows, _parse_ligand, _without_atom_maps
from ._validation import coordinates


def _stereo(mol):
    mol = _without_atom_maps(mol)
    atoms = {
        a.GetIdx(): a.GetChiralTag()
        for a in mol.GetAtoms()
        if a.GetChiralTag()
        in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        )
    }
    # Cis/trans flags refer to particular neighbours, which need not have
    # equal priorities. Compare E/Z by CIP priority in both RDKit modes.
    specified = [
        b.GetIdx()
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
    ]
    bonds = {}
    if specified:
        # Labelling can rewrite bond stereo tags. Leave the input graph intact.
        labelled = Chem.Mol(mol)
        Chem.AssignCIPLabels(labelled, atomsToLabel=[], bondsToLabel=specified)
        for idx in specified:
            bond = labelled.GetBondWithIdx(idx)
            bonds[idx] = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else None
    return atoms, bonds


def _matches_stereo(expected, mol):
    """Only stereocentres specified by the input constrain the pose."""
    atoms, bonds = expected
    observed_atoms, observed_bonds = _stereo(mol)
    return atoms.items() <= observed_atoms.items() and all(
        label in ("E", "Z") and observed_bonds.get(idx) == label for idx, label in bonds.items()
    )


def _planar(xyz):
    centered = xyz - xyz.mean(axis=0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    return np.max(np.abs(centered @ normal)) <= 0.25


class _Checks:
    """Cache the parent graph, distance bounds and heavy-atom radii across frames."""

    def __init__(self, parsed, protein_elements):
        if isinstance(protein_elements, str):
            raise ValueError("Supply one element per protein heavy atom")
        try:
            protein_radii = [_RADII[e.upper()] for e in protein_elements]
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Unsupported protein heavy-atom element") from exc
        if not protein_radii:
            raise ValueError("Expected protein heavy atoms")
        self.parsed = parsed
        self.protein_radii = np.asarray(protein_radii)
        self.ligand_radii = np.array([_RADII[parsed.elements[i]] for i in parsed.indices])

        fragments = Chem.GetMolFrags(Chem.MolFromSmiles(parsed.smiles), asMols=True)
        self.parent = max(fragments, key=lambda mol: mol.GetNumAtoms())
        self.stereo = _stereo(self.parent)
        self.rings = [
            list(ring)
            for ring in self.parent.GetRingInfo().AtomRings()
            if all(self.parent.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        ]
        i, j = np.triu_indices(len(parsed.indices), 1)
        graph = Chem.GetDistanceMatrix(self.parent)[i, j]
        bounds = rdDistGeom.GetMoleculeBoundsMatrix(self.parent)
        self.lower = bounds[j, i] * np.where(graph <= 2, 0.8, 0.7)
        self.upper = bounds[i, j] * 1.2
        self.bond = graph == 1
        self.angle = graph == 2

    def _stereo_matches(self, xyz):
        if not any(self.stereo):
            return True
        mol = Chem.Mol(self.parent)
        Chem.RemoveStereochemistry(mol)
        conf = Chem.Conformer(len(xyz))
        for i, point in enumerate(xyz):
            conf.SetAtomPosition(i, point.tolist())
        mol.AddConformer(conf)
        Chem.AssignStereochemistryFrom3D(mol)
        return _matches_stereo(self.stereo, mol)

    def evaluate(self, xyz, protein_xyz):
        """Return checks and contacting protein heavy-atom rows for one frame."""
        distances = pdist(xyz)
        outside = (distances < self.lower) | (distances > self.upper)
        nearest = np.empty(len(protein_xyz))
        clearance = np.inf
        block = max(1, 262144 // len(xyz))
        for start in range(0, len(protein_xyz), block):
            rows = slice(start, start + block)
            gap = cdist(xyz, protein_xyz[rows])
            nearest[rows] = gap.min(axis=0)
            gap /= self.ligand_radii[:, None] + self.protein_radii[rows]
            clearance = min(clearance, float(gap.min()))
        contacts = np.flatnonzero(nearest < 5.0)
        minimum = float(nearest.min())
        checks = {
            "bond_length": not outside[self.bond].any(),
            "angle_span": not outside[self.angle].any(),
            "internal_clash": not ((distances < self.lower) & ~(self.bond | self.angle)).any(),
            "ring_planarity": all(_planar(xyz[ring]) for ring in self.rings),
            "stereochemistry": self._stereo_matches(xyz),
            "protein_clash": clearance >= 0.7,
            "protein_contact": len(contacts) > 0,
        }
        failures = [key for key, passed in checks.items() if not passed]
        return dict(
            valid=not failures, failures=failures, min_distance=minimum, min_clearance=clearance
        ), contacts


class _SampleChecks(_Checks):
    """Map a sampler topology to the common validation inputs."""

    def __init__(self, parsed, atoms, length):
        self.protein, residues, self.ligand = _atom_rows(atoms, parsed, length)
        self.residues = residues + 1
        super().__init__(parsed, [atoms[i].element for i in self.protein])

    def frame(self, xyz):
        result, rows = self.evaluate(xyz[self.ligand], xyz[self.protein])
        return result, frozenset(self.residues[rows].tolist())


def _summary(ligand, poses):
    if not poses:
        raise ValueError("No poses retained")
    passed = sum(row["valid"] for row in poses)
    failures = Counter(name for row in poses for name in row["failures"])
    return dict(
        ligand=ligand,
        retained=len(poses),
        passed=passed,
        pass_fraction=passed / len(poses),
        failures=dict(failures),
        poses=poses,
    )


def _as_frames(xyz):
    a = np.asarray(xyz)
    return coordinates(a[None] if a.ndim == 2 else a, preserve_dtype=True)


def pose_validity(ligand, ligand_xyz, protein_xyz, protein_elements):
    """Check ligand geometry, protein clashes and contacts in supplied heavy-atom poses."""
    checks = _Checks(_parse_ligand(ligand), protein_elements)
    x, y = _as_frames(ligand_xyz), _as_frames(protein_xyz)
    if x.shape[1] != len(checks.parsed.elements) or y.shape[1] != len(checks.protein_radii):
        raise ValueError("Atom counts must match SMILES and protein elements")
    if len(y) not in (1, len(x)):
        raise ValueError("Supply one shared protein or one protein per pose")
    poses = []
    for i, xyz in enumerate(x):
        result, _ = checks.evaluate(
            np.asarray(xyz[checks.parsed.indices], dtype=float), y[0] if len(y) == 1 else y[i]
        )
        poses.append(dict(index=i, **result))
    return _summary(ligand, poses)
