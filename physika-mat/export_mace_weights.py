"""Converts the released MACE-MPA-0 medium model for mace.phyk. Needed once:

    python export_mace_weights.py

The model is taken from $MACE_MODEL, else from ~/.cache/mace, where it is downloaded from the
MACE GitHub releases if missing (79 MB). The mace package is not needed. The result goes to
~/.cache/mace/mace-mpa-0-medium-physika.pt (42 MB), where mace.phyk reads it.
"""

import hashlib
import io
import os
import pickle
import socket
import types
from pathlib import Path

import torch

URL = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
SHA256 = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"
K, S = 128, 89  # channels, elements


class Stub:
    """Stands in for every mace and e3nn class, so only their data is read."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("torch", "collections", "numpy"):
            return super().find_class(module, name)
        if (module, name) in (("builtins", "set"), ("builtins", "slice"), ("_codecs", "encode")):
            return super().find_class(module, name)
        return Stub


def read_model():
    path = Path(os.environ.get("MACE_MODEL", Path.home() / ".cache/mace/mace-mpa-0-medium.model"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        socket.setdefaulttimeout(30)  # fail on a stalled connection instead of hanging
        torch.hub.download_url_to_file(URL, str(path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the released MACE-MPA-0 medium model")
    reader = types.SimpleNamespace(Unpickler=Unpickler, load=pickle.load, __name__="pickle")
    state = {}

    def walk(module, prefix):
        d = module.__dict__
        for part in ("_parameters", "_buffers"):
            state.update({prefix + k: v for k, v in d.get(part, {}).items() if v is not None})
        for k, code in d.get("__codegen__", {}).items():
            for name, v in torch.jit.load(io.BytesIO(code)).named_buffers():
                state[f"{prefix}{k}.{name}"] = v
        for k, sub in d.get("_modules", {}).items():
            if sub is not None:
                walk(sub, f"{prefix}{k}.")

    walk(torch.load(path, map_location="cpu", pickle_module=reader, weights_only=False), "")
    return state


def weights():
    """The tensors mace.phyk asks for, output index first, e3nn's constant factors included."""
    m = read_model()
    w = {"radii": m["pair_repulsion_fn.covalent_radii"],
         "E0": m["atomic_energies_fn.atomic_energies"].flatten(),
         "embed": m["node_embedding.linear.weight"].reshape(S, K).T / S**0.5,
         "scale_shift": torch.stack([m["scale_shift.scale"], m["scale_shift.shift"]]).flatten(),
         "read0": m["readouts.0.linear.weight"] / K**0.5,
         "read1": m["readouts.1.linear_1.weight"].reshape(K, 16).T / K**0.5,
         "read2": m["readouts.1.linear_2.weight"] / 4,
         "ell": torch.tensor([0] + 3 * [1] + 5 * [2] + 7 * [3])}
    w["row"] = torch.zeros(119)
    w["row"][m["atomic_numbers"]] = torch.arange(S, dtype=torch.float)
    for i, paths in ((0, 4), (1, 10)):
        p, q = f"interactions.{i}.", f"products.{i}."
        for j, size in enumerate((10, 64, 64, 64)):
            w[f"radial{i}{j}"] = m[f"{p}conv_tp_weights.layer{j}.weight"] / size**0.5
        w[f"density{i}"] = m[p + "density_fn.layer0.weight"] / 10**0.5
        fan = [1] * 4 if i == 0 else [2, 2, 3, 3, 3, 3, 3, 3, 2, 2]
        w[f"linear{i}"] = (m[p + "linear.weight"].reshape(paths, K, K).transpose(1, 2)
                           / (K * torch.tensor(fan)).sqrt()[:, None, None])
        w[f"up{i}"] = m[p + "linear_up.weight"].reshape(-1, K, K).transpose(1, 2) / K**0.5
        w[f"skip{i}"] = (m[p + "skip_tp.weight"].reshape(-1, K, S, K).permute(0, 2, 3, 1)
                         / (K * S) ** 0.5)
        w[f"mix{i}"] = m[q + "linear.weight"].reshape(-1, K, K).transpose(1, 2) / K**0.5
        # Coupling tables U and their weights P for products of 1, 2 and 3 components. Layer 0
        # makes a scalar and a vector: 1 + 3 blocks of rows.
        for order, name in ((1, "weights.1"), (2, "weights.0"), (3, "weights_max")):
            c = [f"{q}symmetric_contractions.contractions.{j}." for j in range(2 - i)]
            u = [m[f"{x}U_matrix_{order}"] for x in c]
            w[f"U{i}{order}"] = torch.block_diag(*(x.reshape(-1, x.shape[-1]) for x in u))
            w[f"P{i}{order}"] = torch.cat([m[x + name] for x in c], 1)
    # Which feature (0: scalar, 1-3: vector) times which spherical harmonic gives which
    # component of a message: couple[feature, component, harmonic].
    w["out0"], w["path0"], w["couple0"] = torch.arange(16), w["ell"], torch.eye(16)[None]
    cg = "interactions.1.conv_tp._compiled_main_left_right._w3j_"
    span = {0: slice(0, 1), 1: slice(1, 4), 2: slice(4, 9), 3: slice(9, 16)}
    couple, out, path = [], [], []
    for n, (feat, y, l) in enumerate(((0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 2, 1),
                                      (0, 2, 2), (1, 1, 2), (1, 3, 2), (0, 3, 3), (1, 2, 3))):
        c = torch.zeros(4, 2 * l + 1, 16)
        eye = torch.eye(2 * l + 1)
        if feat == 0:
            c[0, :, span[y]] = eye
        elif l == 0:
            c[1:, 0, span[1]] = torch.eye(3) / 3**0.5
        elif y == 0:
            c[1:, :, 0] = eye
        else:
            c[1:, :, span[y]] = (m[f"{cg}1_{y}_{l}"] * (2 * l + 1) ** 0.5).transpose(1, 2).float()
        couple.append(c)
        out += range(span[l].start, span[l].stop)
        path += [n] * (2 * l + 1)
    w["couple1"], w["out1"], w["path1"] = torch.cat(couple, 1), torch.tensor(out), torch.tensor(path)
    return {k: v.detach().float().contiguous() for k, v in w.items()}


if __name__ == "__main__":
    out = Path.home() / ".cache/mace/mace-mpa-0-medium-physika.pt"
    tensors = weights()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, out)
    print(f"{out}: {len(tensors)} tensors")
