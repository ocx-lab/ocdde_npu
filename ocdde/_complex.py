"""Structure export and selection of complete receptor-ligand samples."""

from copy import deepcopy
from tempfile import TemporaryFile

import numpy as np
from rdkit import Chem

from ._ensemble import _sites
from ._geometry import _ligand_rows, _parse_ligand
from .poses import _sampled_poses
from .structure import _alignment_record, _fit_frame
from .validity import _matches_stereo, _SampleChecks, _stereo


def _placed_ligand(atoms, xyz, smiles):
    """Attach the selected chain B coordinates to the input molecular graph."""
    molecule = Chem.MolFromSmiles(smiles)
    rows = _ligand_rows(atoms, tuple(a.GetSymbol().upper() for a in molecule.GetAtoms()))
    pose = Chem.Conformer(len(rows))
    pose.Set3D(True)
    for i, row in enumerate(rows):
        pose.SetAtomPosition(i, xyz[row].tolist())
    molecule.AddConformer(pose)
    return molecule


def _ligand_sdf(molecule, smiles):
    """Report what a reader will perceive from the rounded 3D record."""
    expected = _stereo(molecule)
    block = Chem.MolToMolBlock(molecule)
    match, status = None, "unspecified"
    if any(expected):
        exported = Chem.MolFromMolBlock(block)
        if exported is None:
            raise ValueError("Cannot read back the exported ligand structure")
        match = _matches_stereo(expected, exported)
        status = "match" if match else "mismatch"
        if not match:
            # Flag the record even in viewers that only display the title.
            block = "OCDDE stereochemistry mismatch\n" + block.partition("\n")[2]
    return (
        block
        + f">  <OCDDE_INPUT_SMILES>\n{smiles}\n\n"
        + f">  <OCDDE_STEREOCHEMISTRY>\n{status}\n\n$$$$\n",
        match,
    )


def _connectivity(molecule, serials, lines):
    """Encode formal charges and repeat PDB neighbours according to bond order."""
    graph = Chem.Mol(molecule)
    Chem.Kekulize(graph, clearAromaticFlags=True)
    for atom, serial in zip(graph.GetAtoms(), serials, strict=True):
        charge = atom.GetFormalCharge()
        if charge and abs(charge) <= 9:
            sign = "+" if charge > 0 else "-"
            lines[serial - 1] = lines[serial - 1][:78] + f"{abs(charge)}{sign}"
        neighbors = []
        for bond in atom.GetBonds():
            other = bond.GetOtherAtomIdx(atom.GetIdx())
            neighbors.extend([serials[other]] * int(bond.GetBondTypeAsDouble()))
        for start in range(0, len(neighbors), 4):
            lines.append(
                f"CONECT{serial:5}" + "".join(f"{n:5}" for n in neighbors[start : start + 4])
            )


def pdb(atoms, xyz, *, ligand=None):
    """Write protein A and, for docking, ligand B with its input connectivity."""
    lines, serials = [], []
    for atom, point in zip(atoms, xyz, strict=True):
        if atom.chain_id != "A" and ligand is None:
            continue
        serial = len(lines) + 1
        element = atom.element.upper()
        name = atom.atom_name
        if len(element) == 1 and len(name) < 4:
            name = " " + name
        coords = "".join(f"{v:8.3f}" for v in point)
        if (
            len(name) > 4
            or len(atom.res_name) > 3
            or serial > 99999
            or not 1 <= atom.res_id <= 9999
            or len(coords) != 24
        ):
            raise ValueError("Structure exceeds PDB field widths")
        if atom.chain_id == "B":
            serials.append(serial)
        record = "ATOM" if atom.chain_id == "A" else "HETATM"
        lines.append(
            f"{record:<6}{serial:5} {name:<4} {atom.res_name:>3} {atom.chain_id}"
            f"{atom.res_id:4}    {coords}  1.00  0.00          {element:>2}  "
        )
    if ligand is not None:
        if isinstance(ligand, str):
            ligand = _placed_ligand(atoms, xyz, ligand)
        _connectivity(ligand, serials, lines)
    return "\n".join([*lines, "END", ""])


class _ComplexStore:
    """Retain full poses on disk until the representative indices are known."""

    def __init__(self, spool, length, ligand):
        self.spool = spool
        self.length = length
        self.ligand = ligand
        self.offsets = []
        self.metadata = []
        self.checks = None

    def record(self, frames):
        for frame in frames:
            atoms, xyz, _ = frame
            if not self.offsets:
                self.atoms = atoms
                self.sites = _sites(atoms, "CA", self.length)
                self.reference = xyz[self.sites]
            self.offsets.append(self.spool.tell())
            self.metadata.append(getattr(frame, "metadata", {}))
            np.save(self.spool, xyz, allow_pickle=False)
            yield frame

    def export(self, index, *, validate=False):
        self.spool.seek(self.offsets[index])
        xyz = np.load(self.spool, allow_pickle=False)
        fitted, transform = _fit_frame(xyz, self.sites, self.reference)
        molecule = _placed_ligand(self.atoms, fitted, self.ligand)
        sdf, stereo_match = _ligand_sdf(molecule, self.ligand)
        result = dict(
            **deepcopy(self.metadata[index]),
            index=int(index),
            alignment=_alignment_record(transform),
            pdb=pdb(self.atoms, fitted, ligand=molecule),
            ligand_sdf=sdf,
            stereochemistry_match=stereo_match,
        )
        if validate:
            if self.checks is None:
                self.checks = _SampleChecks(_parse_ligand(self.ligand), self.atoms, self.length)
            result["validation"], _ = self.checks.frame(xyz)
        return result


def complexes(frames, length, ligand, count, seed, *, validate=False):
    """Cluster on aligned ligands and optionally check each exported complex."""
    if type(validate) is not bool:
        raise ValueError("validate must be a boolean")
    with TemporaryFile() as spool:
        store = _ComplexStore(spool, length, ligand)
        selected = _sampled_poses(store.record(frames), length, count, seed, _parse_ligand(ligand))
        structures = [store.export(i, validate=validate) for i in selected["indices"]]
    return dict(ligand=ligand, retained=len(store.offsets), complexes=structures)
