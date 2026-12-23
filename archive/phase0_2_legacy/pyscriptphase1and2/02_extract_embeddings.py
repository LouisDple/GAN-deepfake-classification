"""
02_extract_embeddings.py : PHASE 1b, extraire les "embeddings" avec un modèle fondation GELÉ.

Un embedding = le vecteur de nombres par lequel le modèle "résume" une image.
On ne ré-entraîne rien : on lit simplement ce que le modèle calcule.

Ce qu'on sauvegarde (pour permettre le probing couche par couche en phase 2)
  Pour chaque image et chaque couche choisie (ex. 4, 6, 8, 10, 12) :
    - le token CLS          : résumé global de l'image
    - la moyenne des tokens de patchs : résumé des détails locaux (souvent plus utile pour
                                        les traces de falsification)
  Tableau final : shape (N_images, N_couches, 2, dimension), en float16 (économie de place).

Adapté à 8 Go de RAM :
  - petits lots (batch 16), aucun gradient (torch.no_grad), poids en float32 (~350 Mo pour CLIP B/16)
  - écriture directe sur disque (np.memmap) : le tableau complet n'est jamais en RAM
  - REPRISE : si vous arrêtez le script (Ctrl+C) et le relancez, il continue où il s'est arrêté.

Modèles disponibles (--model) :
  clip    : CLIP ViT-B/16 (openai/clip-vit-base-patch16)   dimension 768
  dino-s  : DINOv2 small (facebook/dinov2-small)           dimension 384
  dino-b  : DINOv2 base  (facebook/dinov2-base)            dimension 768

Usage :
  python 02_extract_embeddings.py --model clip --limit 64     # test de vitesse (rien n'est sauvegardé)
  python 02_extract_embeddings.py --model clip                # extraction complète
  python 02_extract_embeddings.py --model dino-s
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import config

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

MODELS = {
    "clip":   dict(hf="openai/clip-vit-base-patch16", kind="clip", mean=CLIP_MEAN, std=CLIP_STD),
    "dino-s": dict(hf="facebook/dinov2-small",        kind="dino", mean=IN_MEAN, std=IN_STD),
    "dino-b": dict(hf="facebook/dinov2-base",         kind="dino", mean=IN_MEAN, std=IN_STD),
}


class ImageDataset(Dataset):
    """
    Charge une image et applique EXACTEMENT le même prétraitement à toutes les images :
    redimensionnement bicubique (sans effet si déjà 224x224) + normalisation du modèle.
    Une image illisible renvoie une image noire et est signalée (le script ne plante pas).
    """

    def __init__(self, paths, mean, std):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.Resize(config.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                x = self.tf(im.convert("RGB"))
            return x, i, True
        except Exception as e:                                  # noqa: BLE001
            print(f"\n[ERREUR] image illisible : {self.paths[i]} ({e})")
            return torch.zeros(3, config.IMG_SIZE, config.IMG_SIZE), i, False


def get_device():
    """Utilise le GPU CUDA (ex. Google Colab T4) s'il est disponible, sinon le CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(spec, device=None):
    from transformers import AutoModel, CLIPVisionModel
    device = device or get_device()
    if spec["kind"] == "clip":
        model = CLIPVisionModel.from_pretrained(spec["hf"])
    else:
        model = AutoModel.from_pretrained(spec["hf"])
    return model.to(device).eval()            # eval() : désactive dropout etc.


@torch.no_grad()                              # pas de gradient : économise mémoire et temps
def extract_batch(model, x, layers):
    """
    hidden_states = tuple de (nb_couches + 1) tenseurs de forme (B, 1 + nb_patchs, D).
    Indice 0 = sortie de l'embedding, indice k = sortie du bloc k. Token 0 = CLS.
    Retourne (B, nb_couches_choisies, 2, D) : [CLS, moyenne des patchs] par couche.
    """
    device = next(model.parameters()).device
    x = x.to(device, non_blocking=(device.type == "cuda"))
    hs = model(pixel_values=x, output_hidden_states=True).hidden_states
    out = []
    for l in layers:
        h = hs[l]
        out.append(torch.stack([h[:, 0], h[:, 1:].mean(dim=1)], dim=1))   # (B, 2, D)
    return torch.stack(out, dim=1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="clip")
    ap.add_argument("--layers", default="4,6,8,10,12", help="couches à sauvegarder (1 = premier bloc)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2, help="processus de chargement d'images (0 si problème sous Windows)")
    ap.add_argument("--limit", type=int, default=0, help="test de vitesse sur N images, sans sauvegarde")
    args = ap.parse_args()

    spec = MODELS[args.model]
    layers = [int(x) for x in args.layers.split(",")]

    man = pd.read_csv(config.MANIFEST)
    if args.limit:
        man = man.iloc[:args.limit]
    paths = man.path.tolist()
    N = len(paths)

    device = get_device()
    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Modèle : {spec['hf']}  |  {N} images  |  couches {layers}  |  device : {device}  |  threads CPU : {torch.get_num_threads()}")
    model = load_model(spec, device=device)
    nb_layers = model.config.num_hidden_layers
    assert max(layers) <= nb_layers, f"Ce modèle n'a que {nb_layers} couches"
    D = model.config.hidden_size

    loader_kw = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # ---------------- mode test de vitesse ----------------
    if args.limit:
        dl = DataLoader(ImageDataset(paths, spec["mean"], spec["std"]), **loader_kw)
        t0 = time.time()
        for x, _, _ in dl:
            extract_batch(model, x, layers)
        dt = time.time() - t0
        per_img = dt / N
        total = len(pd.read_csv(config.MANIFEST))
        print(f"\n{per_img:.3f} s/image  ->  extraction complète estimée : {per_img * total / 60:.1f} min "
              f"pour {total} images")
        return

    # ---------------- extraction complète avec reprise ----------------
    out_path = config.CACHE_DIR / f"{args.model}_feats.npy"
    prog_path = config.CACHE_DIR / f"{args.model}_progress.json"
    sig = hashlib.md5((open(config.MANIFEST, "rb").read() + str(layers).encode())).hexdigest()

    start, failed = 0, []
    if out_path.exists() and prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog.get("sig") == sig:
            start, failed = prog["done"], prog.get("failed", [])
            print(f"Reprise à l'image {start}/{N}")
        else:
            print("Le manifeste ou les couches ont changé : on repart de zéro.")
    if start == 0:
        feats = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                          shape=(N, len(layers), 2, D))
    else:
        feats = np.load(out_path, mmap_mode="r+")

    if start >= N:
        print("Déjà terminé.")
        return

    ds = ImageDataset(paths[start:], spec["mean"], spec["std"])
    dl = DataLoader(ds, **loader_kw)
    pos = start
    for bi, (x, idx, ok) in enumerate(tqdm(dl, desc=args.model, unit="lot")):
        f = extract_batch(model, x, layers)
        feats[pos:pos + len(x)] = f.astype(np.float16)
        failed += [int(start + i) for i, o in zip(idx.tolist(), ok.tolist()) if not o]
        pos += len(x)
        if (bi + 1) % 10 == 0 or pos >= N:                       # sauvegarde de la progression
            feats.flush()
            prog_path.write_text(json.dumps(dict(sig=sig, done=pos, failed=failed)))
    feats.flush()
    prog_path.write_text(json.dumps(dict(sig=sig, done=N, failed=failed)))
    print(f"\nTerminé : {out_path}  shape={feats.shape}  images en échec : {len(failed)}")


if __name__ == "__main__":
    main()
