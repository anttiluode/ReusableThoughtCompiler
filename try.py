"""Talk to the patched model.

    python try.py runs/<time>/library.npz
    python try.py runs/<time>/library.npz --which closed   the closed-form patches (or --which lora)

Type a word and a cue ("hot zorp", "Finland blick", "duke vurn", "swim tesk", "owl plim", "harp drask"), or any
text to continue. It shows what the model says without the patch and with it. The patch is removed afterwards.
"""
import argparse
import sys

import numpy as np
import torch

import compiler as C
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
    ap.add_argument("--which", default="compiled", choices=("compiled", "closed", "lora"))
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    lib, info = C.load_library(a.library, a.which)
    lm = L.tiny() if a.tiny else L.load(info["model"])
    cues = info["cues"]
    print(f"{a.which} patches on blocks {sorted(lib)}. Cues: " +
          ", ".join(f"{c} ({r}, block {b})" for c, r, b in zip(cues, info["relations"], info["rel_block"])))
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("> "), "quit"):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        text = Dt.zero(" ".join(parts[:-1]), parts[-1]) if len(parts) >= 2 and parts[-1] in cues else line
        before = say(lm, text)
        with lm.library(lib):
            after = say(lm, text)
        print(f"  {text!r}\n  without: {before}\n  with:    {after}")


if __name__ == "__main__":
    main()
