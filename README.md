# ReusableThoughtCompiler

**Version 2 (this code) has not run on Qwen yet; it is tested on a random tiny model. The results below are from
version 1.** Run both parts, one after the other:

```
python3.13 -m pip install -r requirements.txt
python3.13 compiler.py                              compile the six operations; writes runs/<time>/
python3.13 algebra.py runs/<time>/library.npz       ThoughtAlgebra: do they combine?
python3.13 try.py runs/<time>/library.npz           talk to the patched model: "hot zorp", "Finland blick"
```

## What changed in version 2

Each change answers something version 1 got wrong:

* **Each operation gets its own block,** chosen on validation families. The blocks searched are denser where things
  happen (about 11 to 24 of 28). Past tense needed block 20; v1 forced everything onto 17.
* **Three splits, by family:** fit, validation, test. Validation chooses the block and when to stop refining. The
  closed form (step 0) is a candidate too, so refining can no longer make things worse on validation. In v1 it
  overfitted capital into "Berlin".
* **One patch per block.** Each patch is also protected against the *other* operations' cues.
* **Wider check of side effects,** all on text the compiler never saw:
  * 16 hand-written texts (code, Finnish, Q&A, a sentence that uses the cue words)
  * the model's own continuations of 8 prompts
  * KL per token and how often the top token is unchanged
  * 30 facts in ordinary phrasing ("The capital of Japan is", "The past tense of go is", "Two plus two equals")
  * a full wrong-cue matrix with every patch on at once
* **A conventional control:** LoRA on the same W_up, at the same rank, on the same data. It is trained by gradient
  descent through the model with a KL penalty on the same background, and stopped on the same validation families.

## ThoughtAlgebra (`algebra.py`)

Do the compiled operations behave like functions? Every answer is fixed by meaning and checked automatically:

| composition | example | should give |
| --- | --- | --- |
| opposite twice | zorp(zorp(hot)) | hot |
| young of female | plim(vurn(bull)) | calf |
| past of opposite | tesk(zorp(buy)) | sold |
| opposite of past | zorp(tesk(buy)) | sold: the same meaning, the other order |
| kind of capital | drask(blick(France)) | city |

Five ways of doing each:

* **prompting, step by step:** five examples per step, with the first answer fed back as text
* **patches, step by step:** bare frames with the patches on, the first answer fed back as text
* **patches, one pass:** both cues in one frame (`Word: bull\nvurn:\nplim:`), with no intermediate word anywhere
* **prompting, one pass:** five examples of the whole composition
* **distilled:** a successful two-step computation compiled into one new made-up word (skrell = young of female,
  mivo = past of opposite). It is scored on held-out items, against a fixed steering vector made from the same
  episodes.

Also measured: stability (zorp 1 to 4 times in a row: hot, cold, hot, cold) and order (do the two orders of past and
opposite end on the same word?).

The step-by-step chains compose through a generated word. "Patches, one pass" and "distilled" do not: if those work,
the composition happens inside the residual stream. That is the more interesting result, and it is kept apart.
Composition through the word is useful but not new.

## Version 1 results (Dec 18 2026, `runs/20261218-073600`, 3.1 minutes on an RTX 3060)

Qwen3-1.7B, float32. Hit = the right answer is the model's top token, on held-out families only. Block 17 of 28 was
chosen on validation from the training families.

| operation (cue) | journey | none | random | mean | nearest | learned | oracle | **compiled** | closed form | wrong cue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opposite (zorp) | 0.90 | 0 | 0 | 0.82 | 0.94 | 0.88 | 0.94 | **0.88** | 0.47 | 0.06 |
| capital (blick) | 0.97 | 0 | 0 | 0.86 | 0.86 | 0.95 | 0.95 | **0.62** | 0.86 | 0.00 |
| female (vurn) | 0.88 | 0 | 0 | 0.93 | 0.86 | 0.93 | 0.93 | **0.71** | 0.86 | 0.10 |
| past (tesk) | 1.00 | 0 | 0 | 0 | 0 | 0 | 0 | **0.13** | 0.03 | 0.00 |
| young (plim) | 0.57 | 0 | 0 | 0.67 | 0.67 | 0.67 | 0.72 | **0.44** | 0.50 | 0.06 |
| kind (drask) | 0.98 | 0 | 0 | 0.57 | 0.50 | 0.57 | 1.00 | **0.64** | 0.36 | 0.00 |

What it did:

* **One patch made six made-up words work.** Before it, every cue scored 0. Examples on held-out families: hot zorp →
  cold, wet zorp → dry, brother vurn → sister, husband vurn → wife, cow plim → calf, sheep plim → lamb.
* **It generalises to answers it never saw.** onion drask → vegetable and carrot drask → vegetable, although no
  vegetable, and the word "vegetable", was in the fitting. Held-out categories: 0.64.
* **It is silent elsewhere.** KL per token on ordinary sentences: 6.5·10⁻⁴ (max 1.4·10⁻³). A random patch of the
  same size gives 1.26, about 2,000 times more. The plain `Result:` frame is unchanged. A wrong cue gives the
  operation's answer 0–10% of the time. Removing the patch restores the model bit for bit. The patch is large: its
  Frobenius norm is 3.4 times W_up's own. It stays quiet because its detectors read only the cue.
* **The patch does what it was fitted to do.** Cosine 0.95–0.98 between the change it makes at block 17 and the wanted
  change.

What did not:

* **Past tense lives later.** At block 17 even the oracle scores 0; at block 20 the oracle scores 1.00. One block
  for all six was the wrong choice for this one.
* **Operations only appear from block 17.** At blocks 5–14 even the oracle is about 0. Writing the journey's state at
  one position is not enough before then, because later blocks still look back for the examples.
* **Refining can overfit.** It fitted the actuators to the exact gates and lifted opposite (0.47 → 0.88) and kind
  (0.36 → 0.64). But it lowered capital (0.86 → 0.62): it answers "Berlin" for Japan and China, an answer from the
  training continent. It needs early stopping on validation.
* **Few-shot use dipped for two operations:** female 0.88 → 0.76, kind 0.98 → 0.86.
* **Preservation was measured on 8 sentences only.** A wider, held-out set of text is needed before calling it safe.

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

The split is by family, not by word, so "it learned the six answers" cannot pass.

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

`compiler.py` the study, `algebra.py` ThoughtAlgebra, `lm.py` read / add / patch on a frozen Qwen, `data.py` the six relations with their
families and cues, `try.py` the patched model to talk to, `test_compiler.py` plumbing tests (`python -m unittest
test_compiler`).

Options: `--relations opposite,capital`, `--rank 4`, `--lora-steps 200`, `--protect 1.0` (weight of the background),
`--refine 300`, `--quick`, `--tiny`, `--model Qwen/Qwen3-4B --revision none`.

MIT licence. Qwen3 is Apache 2.0.
