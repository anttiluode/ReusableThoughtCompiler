"""Talk to the patched model.

    python try.py runs/<time>/library.npz
    python try.py runs/<time>/library.npz --closed      the closed-form patch instead of the refined one

Type a word and a cue ("hot zorp", "Finland blick", "duke vurn", "swim tesk", "owl plim", "harp drask"), or any
text to continue. It shows what the model says without the patch and with it. The patch is removed afterwards.
"""
import argparse
import sys

import numpy as np
import torch

import data as Dt
import lm as L


@torch.no_grad()
def say(lm, text, n=6):
    x = torch.tensor([lm.enc(text)], device=lm.dev)
    out = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False,
                            pad_token_id=getattr(lm.tok, "eos_token_id", 0) or 0)
    return lm.tok.decode(out[0, x.shape[1]:].tolist(), skip_special_tokens=True).split("\n")[0].strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library")
    ap.add_argument("--closed", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    lib = np.load(a.library)
    U = lib["U"] if a.closed or "U_refined" not in lib else lib["U_refined"]
    dW, layer = U @ lib["V"].T, int(lib["layer"])
    lm = L.tiny() if a.tiny else L.load(str(lib["model"]))
    cues = list(lib["cues"])
    print(f"patch on block {layer}'s W_up, rank {U.shape[1]}. Cues: " +
          ", ".join(f"{c} ({r})" for c, r in zip(cues, lib["relations"])))
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("> "), "quit"):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        text = Dt.zero(" ".join(parts[:-1]), parts[-1]) if len(parts) >= 2 and parts[-1] in cues else line
        before = say(lm, text)
        with lm.patched(layer, dW):
            after = say(lm, text)
        print(f"  {text!r}\n  without: {before}\n  with:    {after}")


if __name__ == "__main__":
    main()
