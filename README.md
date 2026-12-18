# ReusableThoughtCompiler

**Status: written and tested only on a random tiny model (the plumbing, and the algebra of the patch). It has not
run on Qwen yet. There are no results here yet.**

```
python3.13 -m pip install -r requirements.txt
python3.13 compiler.py
```

One command, Qwen3-1.7B (the pinned checkpoint the other repos use), float32 on a 12 GB card. It writes
`runs/<time>/`: `report.txt`, `results.json`, `compiler.png`, and `library.npz` (the compiled patch). Then:

```
python3.13 try.py runs/<time>/library.npz
> hot zorp
> Finland blick
```

## Where three repos meet

* **Moon** wrote weights from known physics (radiative transfer), no training: understanding compiled into a network.
* **WSP** (Aroori & Sapong, arXiv 2612.22773) edits existing weights in closed form, for example a rank-1 change of
  W_up that reads one pattern and writes one direction. Their open problem, in their words: the tools compute *how*
  to edit, not *where*.
* **MemoryOfMemoryIndex** found this morning that a walk's history is a real, predictable part of the state: the
  whole walk explains about twice the answer variance that the current vector does.

So: let the model's own episodes say what to compile, and compile it the WSP way. The physics is not known in
advance, as it was for Moon. It is measured from the model.

## The episode, and the operation

`Word: hot\nzorp:` means nothing to Qwen, because zorp is a made-up word. Shown five examples first (`Word:
big\nzorp: small` ...), it works out that zorp means the opposite and answers cold. That in-context journey is the
episode. At the answer position, after block L:

    Delta(x) = state after the journey  -  state of the bare frame

Six operations, six made-up words:

| cue | operation | held-out test families (whole groups never used for fitting) |
| --- | --- | --- |
| zorp | opposite | e.g. feelings, time words |
| blick | capital | e.g. other continents |
| vurn | female form | e.g. animals, titles |
| tesk | past tense | e.g. -ght verbs, regular verbs |
| plim | young animal | e.g. wild, water and air animals |
| drask | kind of thing | other categories: the answer word itself was never seen |

The split is by family, not by word, so "it learned the six answers" cannot pass. `--split random` holds out single
words instead.

**From outside first.** Added to the bare frame's state after block L, scored on the held-out families:

| arm | what is added |
| --- | --- |
| none | nothing |
| random | a random direction as long as the mean Delta |
| mean | the mean Delta: one fixed steering vector per operation (the function-vector baseline) |
| nearest | the Delta of the most similar training episode: memory-of-memories retrieval |
| learned | a low-rank linear map from the bare state to Delta (state-dependent) |
| oracle | the word's own Delta: the journey itself written in at one block. The ceiling. |

The block is chosen on a validation part of the training families. The test families never pick anything.

**Then compiled, one patch for all six.** On W_up of that block:

1. **Detectors.** Reduced-rank ridge from the MLP's input x to the wanted change: Delta on cued bare frames, and
   zero on the background. The background is the plain `Result:` frame, the few-shot frames themselves, and every
   position of ordinary sentences. So wanted(x) = Q (Vᵀ x), and V reads the cue and stays silent elsewhere.
2. **Actuators.** Qwen's MLP is W_down (g ⊙ W_up x), with g = silu(W_gate x). With W_up → W_up + U Vᵀ, the output
   changes by exactly W_down diag(g) U (Vᵀ x). That is linear in U, with no approximation in the up path (a test
   checks this identity). The closed form puts in the mean gate and solves W_down diag(ḡ) U = Q for the smallest U.
3. **Refined** (default 300 steps, `--refine 0` turns it off). U is fitted to the exact per-state gates, on the same
   targets: wanted change on cued states, zero on the background. Only the patch's 24 columns are fitted; Qwen is
   not trained. Both the closed form and the refined patch are reported.
4. dW_up = U Vᵀ, rank 4 per operation. It is added in place and removed exactly; the run checks bit-for-bit
   restoration.

**What else it touched.** For the patched model it reports:
- the few-shot frames (does in-context use still work?)
- the plain frame
- the wrong cue (does blick on a zorp word give the opposite?)
- KL per token on ordinary sentences
- a random patch of the same size, as a control
- patch fidelity: does the block's output change the way it was meant to?

## How to read it

* **The oracle sets the ceiling** for writing at one block and one position. If the oracle is low everywhere, the
  operation does not live in one position's state, and nothing here can compile it.
* **learned vs mean:** does the operation depend on the word, or is one push enough?
* **nearest vs learned:** retrieval of a remembered episode against a learned map. On held-out families, retrieval
  has to borrow from a different family.
* **compiled vs learned from outside:** what the compile loses.
* **compiled, wrong cue, few-shot, KL:** whether it is a new word in the model or damage that happens to help.
* **drask on held-out categories** is the hardest row: the answer words never appeared in fitting.

## Related work, so nothing is claimed twice

Function vectors and in-context task vectors (Todd et al. 2023; Hendel et al. 2023) are the "mean" arm. ROME, MEMIT
and AlphaEdit are closed-form edits of stored facts. WSP's rank1-steer is the closed-form W_up edit (they linearise
the gate; here the up path is exact and only the gate is averaged). What is tried here is the combination: a
protected, state-dependent, multi-operation patch fitted from the model's own in-context episodes and named by new
words, scored on held-out families against retrieval and random controls, with its side effects measured.

## Files

`compiler.py` the study, `lm.py` read / add / patch on a frozen Qwen, `data.py` the six relations with their
families and cues, `try.py` the patched model to talk to, `test_compiler.py` plumbing tests (`python -m unittest
test_compiler`).

Options: `--relations opposite,capital`, `--split random`, `--rank 4`, `--protect 1.0` (weight of the background),
`--refine 300`, `--quick`, `--tiny`, `--model Qwen/Qwen3-4B --revision none`.

MIT licence. Qwen3 is Apache 2.0.
