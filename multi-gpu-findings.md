# Running one model across two RTX 3060 Ti cards

First look, 2026-12-21. No software was installed. Three models were downloaded: `qwen3.5:9b-q8_0` (10.5 GB, removed after test 2 was done), `gpt-oss:20b` (13.8 GB) and `gpt-oss:120b` (65.4 GB).

## Short answer

- **A 65 GB model runs on this PC.** `gpt-oss:120b` writes real answers at about 11 tokens/s, with most of it in normal memory. It got all 60 reasoning and coding answers right, where the 20b version got 53 to 56.
- **Feeding the cards only the parts they need works, if the cards can hold most of those parts.** An expert cache more than doubled the 20b model's speed when its experts were kept in normal memory. A cache that was too small made the 120b about 14 times slower.
- **For models too big for one card, the second card made generation 2 to 6 times faster.** The gain depends on the model and the split mode.
- **A 14 GB model fits on the two cards, but it is close to the limit.** `gpt-oss:20b` ran at 117 tokens/s in the fastest mode with about 2 GB left across both cards.
- **It works on native Windows with the software already installed.** Ollama splits a model across both cards by itself when it decides the model won't fit on one.
- **Splitting by layers gives you more memory, not more speed.** If a model already fits on one card, a layer split generates at about the same rate.
- **Sharing every layer ("tensor" mode in llama.cpp) also adds speed**: 33% faster than one card on the small model, and 40 to 54% faster than the layer split on the bigger ones. The price is prompt reading at a third to a half of the speed.
- **No quality loss was found in `tensor` mode.** On `gpt-oss:20b`, Ollama, `layer` and `tensor` scored 125, 126 and 122 out of 132, a gap small enough to be chance, and a closer check found the model behaving the same way.
- **vLLM does not run on native Windows.** It needs WSL or an unofficial build.

## Test 1: a model that fits on one card

Model: `qwen3.5:9b` (Q4_K_M, 6.6 GB), 16,384-token context, one request at a time.

| Setup | Layers on GPU | Prompt speed (tokens/s) | Generation speed (tokens/s) | Load time (s) | Peak memory, card 0 / card 1 (MiB) |
|---|---|---|---|---|---|
| Ollama, card 0 only | 30 of 33 | 2,194 | 41.9 | 3.3 | 6,970 / idle |
| Ollama, card 1 only | 30 of 33 | 907 | 41.6 | 6.3 | idle / 6,665 |
| **Ollama, both cards, its own choice** | **33 of 33** | 2,347 | 61.6 | 4.2 | 4,954 / 3,779 |
| Ollama, both cards, `OLLAMA_SCHED_SPREAD=1` | 33 of 33 | 2,374 | 62.1 | 4.2 | 4,897 / 3,779 |
| llama.cpp, card 0 only | 33 of 33 | 2,483 | 67.0 | 4.6* | 6,315 / idle |
| llama.cpp, card 1 only | 33 of 33 | 2,139 | 64.5 | 6.3* | idle / 5,941 |
| llama.cpp, both cards, `layer` split | 33 of 33 | 2,909 | 64.4 | 5.7* | 3,479 / 3,591 |
| **llama.cpp, both cards, `tensor` split** | 33 of 33 | 1,032 | **89.2** | 5.4* | 3,681 / 3,307 |

\* llama.cpp times include starting the server. Ollama times are its own reported load time, so don't compare the two groups.

Memory is the whole card, including what Windows and open apps already used: about 600 to 740 MiB on card 0 and 290 MiB on card 1.

### What test 1 says

1. **Ollama's gain (42 to 62) comes from getting the last 3 layers off the CPU**, not from two cards working at once. Ollama kept those layers back on one card because it reserves memory for the model's image reader plus a safety margin. llama.cpp was run without the image reader, and the model fitted on one card.
2. **`layer` split takes turns.** Card 0 runs its layers, then hands over to card 1. Very little data crosses the slow link, so it costs almost nothing.
3. **`tensor` split makes both cards work on every layer together.** That made generation 33% faster than the best single card. It also means constant traffic between cards, and prompt reading dropped to about a third of the `layer` speed.
4. **Which mode wins depends on the job.** By these speeds, `tensor` finishes sooner when the answer is longer than roughly one seventh of the prompt. Chat and writing suit `tensor`. Long documents with short answers suit `layer`.
5. **The slow link hurts most when layers spill to the CPU.** With 3 layers on the CPU, card 1 read prompts at 907 tokens/s against card 0's 2,194. Fully on the GPU, the gap was small (2,139 against 2,483). This matters for the later "stream a giant model" idea.

## Test 2: a model too big for one card

Model: `qwen3.5:9b-q8_0`, the same model at higher precision (10.5 GB). Same context and prompts.

| Setup | Layers on GPU | Prompt speed (tokens/s) | Generation speed (tokens/s) | Load time (s) | Peak memory, card 0 / card 1 (MiB) |
|---|---|---|---|---|---|
| Ollama, card 0 only | 17 of 33 | 1,270 | 8.9 | 4.3 | 7,105 / idle |
| Ollama, card 1 only | 17 of 33 | 180 | 8.7 | 7.6 | idle / 6,640 |
| llama.cpp, card 0 only | 21 of 33 | 1,105 | 11.2 | 8.0* | 6,927 / idle |
| **Ollama, both cards, its own choice** | **33 of 33** | 2,909 | 41.0 | 6.5 | 7,115 / 4,580 |
| llama.cpp, both cards, `layer` split | 33 of 33 | 3,045 | 42.1 | 9.6* | 5,259 / 5,304 |
| **llama.cpp, both cards, `tensor` split** | 33 of 33 | 1,050 | **64.9** | 9.4* | 5,473 / 5,006 |

Windows and open apps were using about 840 MiB on card 0 and 380 MiB on card 1.

### What test 2 says

1. **This is where the second card pays off.** On one card, about half the model runs on the CPU and generation drops to 9 to 11 tokens/s. With both cards nothing is left on the CPU.
2. **`tensor` mode's lead grew.** It now finishes sooner when the answer is longer than about one thirteenth of the prompt.
3. **Card 1 alone is a poor place for a model that doesn't fit.** It read prompts at 180 tokens/s, seven times slower than card 0, because of its slow link.
4. **There was room to spare.** Each card peaked at about 5.3 GB in llama.cpp, which led to test 3.

## Test 3: finding the size limit

Model: `gpt-oss:20b` (13.8 GB), same context. This is a "mixture of experts" model: it only uses a few of its expert parts for each word, so it runs faster than its size suggests.

| Setup | Model data left in normal memory (MiB) | Prompt speed (tokens/s) | Generation speed (tokens/s) | Load time (s) | Peak memory, card 0 / card 1 (MiB) |
|---|---|---|---|---|---|
| Ollama, card 0 only | 7,711 | 1,308 | 34.7 | 6.1 | 7,070 / idle |
| Ollama, card 1 only | 7,711 | 143 | 33.2 | 8.8 | idle / 6,612 |
| llama.cpp, card 0 only | More than half | 818 | 34.3 | 10.0* | 7,071 / idle |
| **Ollama, both cards, its own choice** | 1,779 | 1,898 | 71.6 | 10.2 | 7,052 / 6,560 |
| llama.cpp, both cards, `layer` split | 1,105 | 3,362 | 83.6 | 12.5* | 7,347 / 7,028 |
| **llama.cpp, both cards, `tensor` split** | 1,105 | 1,706 | **116.8** | 13.5* | 7,403 / 6,944 |

### What test 3 says

1. **It fits, just.** About 0.8 GB was free on card 0 and 1.2 GB on card 1 at the peak. A longer context, a bigger model or WoW running would push part of it back to the CPU.
2. **The layer count is misleading here.** Every run reported 25 of 25 layers on the GPU, even on one card, because the expert parts are counted separately. This table shows what stayed in normal memory instead. The 1,105 MiB in the llama.cpp rows stays there in every setup, so nothing more could be moved.
3. **Ollama is a bit cautious.** It kept about 0.7 GB more in normal memory than llama.cpp did, which probably explains 72 against 84 tokens/s.
4. **Spilling hurts this type of model less.** One card still managed 34 tokens/s, against 9 to 11 for the smaller model in test 2. That is good news for the giant-model goal.
5. **Card 1's slow link shows up again.** Alone, it read prompts nine times slower than card 0.

## Test 4: does the split mode change answer quality?

Model: `gpt-oss:20b` on both cards. Three tests for each of the three setups, scored by code, not by opinion.

- **Reasoning:** 20 maths and logic questions with known answers.
- **Coding:** 10 Python functions, each run against hidden checks. One failed check fails the function.
- **Read and write:** two 60-day station diaries, each turned into a video script. Each script is checked for 12 facts and 6 writing rules.

Every test ran twice with different random seeds.

| Quality score | Reasoning (of 40) | Coding (of 20) | Read and write (of 72) | Total (of 132) |
|---|---|---|---|---|
| Ollama, both cards | 38 | 18 | 69 | 125 (95%) |
| llama.cpp, `layer` split | 38 | 18 | 70 | 126 (95%) |
| llama.cpp, `tensor` split | 37 | 16 | 69 | 122 (92%) |

| Speed | Generation (tokens/s) | Reasoning (s) | Coding (s) | Read and write (s) | Total time (s) |
|---|---|---|---|---|---|
| Ollama, both cards | 60 | 327 | 123 | 60 | 510 |
| llama.cpp, `layer` split | 77 | 263 | 96 | 49 | 408 |
| **llama.cpp, `tensor` split** | **112** | 177 | 66 | 34 | **278** |

### What test 4 says

1. **The quality scores are too close to call.** `tensor` failed two more coding tasks than the others, out of 20. A gap that size would often turn up by chance.
2. **A closer check found no loss in `tensor` mode.** At 150 fixed points in the same text, `tensor` and `layer` picked the same most likely next word every time, with the same average confidence (76%). On average 1.2% of the probability moved to other words. Changing only the batch size in `layer` mode, which should be harmless, moved 0.8%.
3. **`tensor` finished the whole set in about half of Ollama's time.** Part of that is `tensor` writing shorter scripts, but its speed per token was also 87% higher.
4. **No setup missed a fact in the scripts.** Every point lost there was for a writing rule, such as length or number of bullets.
5. **Reading the scripts without knowing the setup** put Ollama's first, `tensor`'s second and `layer`'s third for both diaries. That is one reader and six scripts. Ollama and `layer` split the model the same way, so this most likely shows normal variation between answers.

### Limits of test 4

- It covers one model, with short reasoning. It would show a large quality problem, not a tiny one.
- The next-word check covers reading text, not long stretches of writing. The scored tests cover answers up to about 1,300 tokens.
- All setups got the exact prompt text Ollama builds, the same settings and the model's own randomness (temperature 1). Generation is slower than in test 3 for all three, probably because of that setting.
- A first trial with no randomness was dropped: `layer` got stuck repeating itself, and the setups were getting different prompt text.
- The scoring was corrected once after the run, because it rejected two right answers for writing "Answer:" instead of "ANSWER:" and one function for an unused import. All answers were rescored the same way. Before that, the totals were 123, 126 and 121.

## Test 5: a giant model, `gpt-oss:120b`

The model is 65.4 GB (61 GiB). The two cards hold about 14 GiB of it at most, so the rest sits in normal memory and the processor does that part of the work. Nearly all other apps were closed, leaving about 56 GiB of memory free.

### Speed, using the same essay prompt as tests 1 to 3

| Setup | Prompt speed (tokens/s) | Generation speed (tokens/s) | Lowest free memory (GiB) |
|---|---|---|---|
| **Ollama, no tuning** | 204 | 15.9 | 5.0 |
| llama.cpp, all automatic | 63 to 133 | 9.9 to 14.7, still rising | 1.3 |
| llama.cpp, plain loading, fuller cards | 199 | 16.5 | 5.9 |
| **llama.cpp, same plus medium batches** | **285** | 16.7 | 6.2 |
| llama.cpp, `tensor` split | 49 | 18.6 | 6.4 |
| llama.cpp, 1 GB expert cache | 186 | 1.2 (one run) | Not recorded |

**These generation speeds are a best case.** Real questions ran at 10 to 13 tokens/s in the same setup, and the quality tests averaged 10.6. The essay text is repetitive, which probably lets the processor reuse the same experts. Comparing the rows is still fair, because they all used the same prompt.

The medium-batch settings were: `-fitt 300 -b 1024 -ub 1024 --load-mode none`.

### Quality, using the same tests as test 4

| Model (llama.cpp, layer split) | Reasoning (of 40) | Coding (of 20) | Read and write (of 72) | Total (of 132) | Generation (tokens/s) | Total time |
|---|---|---|---|---|---|---|
| `gpt-oss:20b` | 38 | 18 | 70 | 126 | 77 | 7 min |
| **`gpt-oss:120b`** | **40** | **20** | 69 | **129** | 10.6 | 54 min |

### The "feed only what is needed" idea

llama.cpp can keep experts in normal memory and hold recently used ones on the cards (`--moe-cache-mib`). This was tested on `gpt-oss:20b` with all its experts in normal memory:

| `gpt-oss:20b` | Prompt speed (tokens/s) | Generation speed (tokens/s) |
|---|---|---|
| No cache | 642 | 23.9 |
| 8 GB cache on the cards | 921 | 52.4, rising to 55.9 |
| For comparison, everything on the cards (test 3) | 3,362 | 83.6 |

### What test 5 says

1. **The bigger model is better at reasoning and coding.** It made no mistakes in 60 answers. The three 20b runs made 4, 4 and 7. That is probably a real difference, though the test is small and now too easy for the 120b.
2. **It was not better at following the writing rules.** Both models got every fact right and lost points only for rules such as length. In a blind read of two script pairs, the 120b's was preferred both times, mainly because the 20b's contained mistakes the scoring did not look for.
3. **The price is speed.** The same work took about eight times longer than on the 20b.
4. **Ollama copes well by itself.** It was close to the tuned settings without any setup.
5. **The cache needs to be big.** On the 20b it held about 80% of the experts and helped a lot. On the 120b, 1 GB held about 2%, so the cards kept swapping experts, and card 1's slow link makes that worse. A 3 GB cache did not fit in memory.
6. **Normal memory is now the limit, not the cards.** There were about 6 GiB to spare, so this is about the largest model this PC can run at a usable speed.

### Problems along the way

- Letting llama.cpp map the whole file into memory nearly ran the PC out. A guard in the test script stopped those runs. Plain loading (`--load-mode none`) fixed it.
- Windows also limits how much memory it will promise to programs. The page file grew by itself to allow for that, and went back afterwards.
- A run with larger batches (2048) ended without a result, and the reason was not recorded. An Ollama run with fuller cards was stopped by the memory guard.

## Test 6: filling the cards' idle time

Two ideas, tested with the llama.cpp that ships with Ollama. Nothing was downloaded.

### Token guessing from repeated text

The engine looks for text that already appeared in the conversation, guesses that the next tokens will repeat it, and has the model check all the guesses in one pass (`--spec-type ngram-simple`, up to 48 guesses). Two code-edit tasks, each run twice, in tokens/s:

| Setup | Edit A, normal | Edit A, guessing (55 to 63% right) | Edit B, normal | Edit B, guessing (93 to 97% right) |
|---|---|---|---|---|
| `qwen3.5:9b`, card 0 | 67 | 230 | 67 | 435 |
| `qwen3.5:9b`, tensor | 91 | 171 | 91 | 296 |
| `gpt-oss:20b`, layer | 83 | 131 | 84 | 211 |
| `gpt-oss:20b`, tensor | 121 | 182 | 120 | 288 |

- With temperature 0, every edit came out word for word the same with and without guessing.
- Card energy per token on the edits fell by about 30 to 85%. These runs last 1 to 5 seconds, so treat the energy figures as rough.
- **New writing did not gain:** 67 to 68 tokens/s on the 9b and 82 to 84 on the 20b, with or without guessing.
- Shorter guesses (3-token match, 4 guesses) gave smaller gains on Edit B (148 on the 9b, 139 on the 20b) and still nothing on new writing.
- The 9b cannot undo part of a wrong guess. The engine goes back to a saved copy and repeats the step.

### Several chats at once

Total tokens/s for all chats, with card energy in joules per token (second run of each):

| Setup | 1 chat | 2 chats | 4 chats |
|---|---|---|---|
| `qwen3.5:9b`, card 0 only | 68 (3.2 J) | 126 (1.8 J) | 193 (1.2 J) |
| `qwen3.5:9b`, layer | 66 (4.7 J) | 117 (2.7 J) | 183 (1.9 J) |
| `qwen3.5:9b`, tensor | 91 (4.3 J) | 158 (2.5 J) | 236 (1.7 J) |
| `gpt-oss:20b`, layer | 83 (2.7 J) | 129 (1.8 J) | 180 (1.6 J) |
| `gpt-oss:20b`, tensor | 121 (2.9 J) | 188 (1.8 J) | 264 (1.4 J) |

Each chat gets slower: with 4 chats, 45 to 66 tokens/s each. This gain comes from batching (one read of the weights serves several chats), not from the two cards overlapping.

To force real overlap, two copies of the 9b ran at once:

| Setup | Total tokens/s |
|---|---|
| One copy, layer split over both cards | 66 |
| Two copies, both layer split over the same two cards | 95 to 102 |
| Two copies, one card each | 134 |

### What test 6 says

1. **The waiting in layer split is real.** With one chat, the driver reported card 0 busy about 40% of the time and card 1 about 55%. Overlapping two copies recovered about half of the possible gain.
2. **Guessing pays when the output repeats the input,** such as code edits. New writing needs a scout model, tested in test 8.
3. **For a model that fits on one card, one card uses the least energy per token.** Two cards were faster only with tensor split, and used about a third more energy per token.

### Limits of test 6

- Only two edit tasks and two writing tasks. Energy covers the two cards only, not the CPU or the rest of the PC.
- The first 20b writing runs were thrown out: at temperature 0 the model got stuck repeating itself, which made guessing look three times faster. They were rerun at temperature 1.
- One edit on the 9b stalled once for about 5 seconds in a trial run. It did not happen again and the cause was not found.
- At temperature 0, some looping 20b texts, and a few outputs with short guesses, differed from the normal output.

## Test 7: where the time goes, and two free fixes

![Active and waiting time on two cards](two-card-timeline.svg)

NVIDIA's profiler library (CUPTI) recorded the start and end of every piece of work on both cards while Ollama's own copy of llama.cpp ran. Tracing slowed writing by about 2 to 6%.

### Writing one token, `gpt-oss:20b`, average of 100 tokens

| Mode | Time per token | Card 0 on math | Card 1 on math | Neither card doing anything |
|---|---|---|---|---|
| Ollama, default placement | 14.0 ms | 31% | 45% | 2.6 ms |
| Layer split | 12.1 ms | 36% | 53% | 0.8 ms |
| Tensor split | 8.7 ms | 70% | 69% | 0.6 ms |

- In layer split the two cards never worked at the same moment while writing.
- In tensor split the cards combine their answers 49 times per token (twice per layer, plus once). That takes 1.1 to 1.3 ms, about 13 to 15% of the token. Part of it is one card waiting for the other.
- `qwen3.5:9b` on one card alone was doing math 94% of the time.

### Reading a 1,630-token prompt, `gpt-oss:20b`

| Mode | Total | Card 0 on math | Card 1 on math | Card 1 copying |
|---|---|---|---|---|
| Ollama, default placement | 907 ms | 299 ms | 240 ms | 26 ms |
| Layer split | 486 ms | 303 ms | 241 ms | 8 ms |
| Tensor split | 958 ms | 305 ms | 308 ms | **555 ms** |

- Tensor split reads slowly because of card 1's x1 slot: 0.9 GB went each way at about 1.6 GB/s. On the 9b, copying took 1,326 of 1,879 ms.
- In layer split the cards overlapped for about 20% of the reading time. With Ollama's default placement they did not overlap at all.

### Two wastes that settings can remove

1. **Safety margin.** Ollama keeps 1 GB free per card, which pushed parts of the 20b into normal memory although it fits. `LLAMA_ARG_FIT_TARGET=300` lowers the margin to 300 MB.
2. **Score transfer.** After every token in layer split, card 1 sends the scores for every possible token (0.8 to 1 MB) over the slow slot, which takes 0.5 to 0.6 ms. `LLAMA_ARG_BACKEND_SAMPLING=1` picks the token on the card instead. llama.cpp marks this option as experimental.

`gpt-oss:20b` in Ollama on both cards, average of 3 runs, tokens/s:

| Settings | Reading | Writing |
|---|---|---|
| Default | 1,910 | 71.4 |
| Margin 300 MB | 3,453 | 83.9 |
| Token picked on the card | 1,908 | 74.6 |
| **Both** | **3,371** | **87.9** |

The text was word for word the same in all four. In llama.cpp layer split, picking the token on the card gave 4% on the 9b and 6% on the 20b. It gave nothing in tensor split.

**Do not set the 300 MB margin for everything.** With the 120b, that margin in Ollama was stopped by the memory guard in test 5. It can also fail if another program, such as WoW, needs card memory.

### Scouts

- **A guesser that remembers earlier answers** (`ngram-cache`, `qwen3.5:9b`, ten scripts in a row) went from 5.0% of tokens guessed in the first five to 9.4% in the last five. Only 13% of its later guesses were right, and writing was slower: 63 against 68 tokens/s.
- **`ggml-org/Qwen3.5-0.8B-GGUF` Q8 and `magnitudedev/Qwen3.5-9B-DFlash-GGUF` Q8 would not load.** Both downloads matched their published checksums, but the files use a newer format than the llama.cpp inside Ollama 0.40.16 can read. Both were deleted.
- Test 8 has a scout that loads.

## Test 8: a scout model that loads

`qwen3.5:0.8b` from Ollama's library (1.3 GB with its extras) loaded and guessed for `qwen3.5:9b`. The same four tasks as test 6, one run each, temperature 0, in tokens/s:

| Setup | Edit A | Edit B | Script | Story |
|---|---|---|---|---|
| 9b alone on card 0 | 67 | 67 | 67 | 67 |
| Scout on card 0, up to 8 guesses, only when at least 80% sure | 113 to 118 | 121 | 45 to 47 | 42 |
| Scout on card 0, up to 16 guesses, at least 90% sure | **143** | **152** | 44 | 41 |
| Scout on card 1, up to 8 guesses, at least 80% sure | 77 | not run | 24 | not run |

- **Edits were about 1.7 to 2.3 times faster, and new writing was about 30 to 40% slower.** Test 6's free text-matching guesser was faster still on edits (230 and 435).
- The edits came out word for word the same. The script changed partway through with the scout, and the story changed in one of two runs.
- With 16 guesses, card energy fell by about 60% on the edits and rose by about 45% on the script. These are rough figures from short runs.
- The scout took about 0.9 GB more on card 0.

### Why a scout that guesses well still lost

Time per round for the script, with up to 4 guesses, from the engine's own log. A round gave 3.3 tokens on average:

| Step | Scout on card 0 | Scout on card 1 |
|---|---|---|
| Scout guesses | 19 ms | 36 ms |
| Save an undo copy (89 MB) | 6 ms | 18 ms |
| Check that finds a wrong guess, happened in 83% of rounds | 27 ms | 31 ms |
| Check that is accepted | 30 ms | 42 ms |

- **The 9b cannot undo part of a guess,** so one wrong guess means going back to the saved copy and checking again. The repeated checks took 4.5 of 15.5 seconds.
- Estimate: without undo copies and repeats, the script would run at about 67 tokens/s, the same as no scout. The scout's own guessing time also has to shrink.
- The 9b waits while the scout guesses, so putting the scout on card 1 did not make the cards overlap. It was slower on every step.

### Built-in scouts

Some models come with a small guessing part trained with them (MTP). The 0.8b has one, and it worked in this engine: 265 to 393 tokens/s on Edit A and 269 to 285 on the script, one run each.

`qwen3.5:9b-mtp-q4_K_M` in Ollama's library is the same 9b file already on this PC plus a 2.4 GB guessing part. It has not been downloaded or tested. It may not fit on one card next to the 9b.

## How the numbers were taken

These notes cover tests 1 to 3.

- Each setup had its own private server on port 11999, stopped afterwards. The normal Ollama was not running. WoW and the Video-Creator jobs were not running either.
- Each row is the median of 3 runs: a prompt of about 1,950 tokens (different opening words each time, so nothing was reused from cache), then 200 generated tokens. Prompts in test 3 came to about 1,640 to 1,710 tokens. The one-card rows in tests 2 and 3 used 100 generated tokens and 2 or 3 runs, because they are slow.
- In test 1, generation varied by under 3% within each row, and the first llama.cpp prompt run was up to 10% slower than the others. The `tensor` test was repeated and matched.
- **The first batch of test 2, taken right after the download, ran slower and was replaced.** It gave 38 for both layer-split rows, 50 to 55 for `tensor` and 10.6 for llama.cpp on one card. Every row in the table comes from later repeats, and `tensor` gave 64.9 twice. The cause was not found. In test 3 the first Ollama run after the download was also slow, so all but Ollama's one-card rows were repeated.
- The model files were already in Windows' memory cache, so a first load after a reboot will be slower.
- Cards in use were confirmed from the server logs (card ID and layer counts) and from `nvidia-smi` memory and activity during the runs.
- `tensor` answers were compared with normal ones for four short prompts on the two `qwen3.5` models. Two were identical, and the other two matched for the first 670 or so characters of about 700. With `gpt-oss:20b` the two modes drifted apart after 520 to 780 characters. That is a basic check, not a quality test.
- The llama.cpp tests sent plain text without the model's chat format. With `gpt-oss:20b`, answers became repetitive in both split modes, probably for that reason. It doesn't change the speeds, but these answers say nothing about quality. Test 4 covers that properly.
- llama.cpp here means the `llama-server.exe` that ships inside Ollama 0.40.16, run without the model's image reader.

## The options

| Option | How it splits | Native Windows? | Effect of card 1's slow link | Setup | Good for |
|---|---|---|---|---|---|
| **Ollama** | By layers. Uses one card if the model fits, otherwise all of them. `OLLAMA_SCHED_SPREAD=1` forces all | Yes, tested | Small | None | Everyday use with no tuning |
| **llama.cpp, `layer`** | Each card holds a run of layers | Yes, tested (CUDA) | Small | None using Ollama's copy. A separate CUDA build is about 0.7 GB | Bigger models, long prompts |
| **llama.cpp, `tensor`** | Every layer is shared by both cards. Marked experimental, and not available for every model type | Yes, tested (CUDA) | Large for prompts, yet generation still gained | Same as above | Fastest answers |
| llama.cpp, `row` | Older way of sharing layers | Not tested | Not measured | Same | Skip: its docs call it deprecated and replaced by `tensor` |
| llama.cpp with Vulkan | Same modes. The docs only expect good `tensor` speed from NVIDIA with CUDA | Builds exist, not tested | Not measured | About 31 MB | Mixed card brands. No clear reason to use it here |
| **vLLM, tensor parallel** | Every layer is shared | **No.** Docs list Linux only, and suggest WSL or a community build | Docs warn it can be expensive without NVLink, which these cards lack | High: WSL plus a large Python install | Serving many users at once |
| **vLLM, pipeline parallel** | By layers | **No**, same as above | Should be smaller. Docs say to compare both | High | Many requests at once, with a slow link |
| **Hugging Face Accelerate, `device_map`** | By layers, placed automatically or by hand. Can overflow to RAM or disk | Should work: PyTorch already sees both cards. Not tested | Small when split across cards, large when weights overflow to RAM | Medium: a new Python environment | Learning and custom experiments. Its docs call the split "naive", with one GPU working at a time |
| ExLlamaV3 (extra) | Shares layers across cards, aimed at home GPUs | Ready-made Windows builds exist. Whether two-card sharing works on Windows was not confirmed | Not measured | Medium: a new Python environment and models in its own format | A possible rival to llama.cpp `tensor` later |

## About the slow slot

Card 1 is slow because of where it is plugged in, not because of the card. The ASUS specs list the second long slot as x1 only, fed by the B650 chipset. The "x8/x4 mode" on the same page describes the top slot when a Ryzen 8000 chip is fitted, not this one. The PC reports x1 for card 1, and the measured speed agrees. The specs show no faster long slot to move it to.

For a model that fits on the two cards, this is tolerable: in test 2, both split modes easily beat one card. For feeding a giant model piece by piece, it is a real limit: at the measured 1.6 GB/s, sending 7 GB to card 1 takes over 4 seconds, against about 0.3 seconds for card 0.

## Recommendation

**For everyday use, let Ollama split big models by itself.** It needs no settings and gave 41 to 72 tokens/s on the two bigger models.

**For the fastest answers, use llama.cpp's `tensor` mode.** Test 4 found no quality reason to avoid it, though llama.cpp still marks it experimental. Use `layer` when prompts are long and answers short.

**Keep models to about 14 GB** if you want them fully on the cards, and about 3 GB less while WoW is running.

**When the answer matters more than the wait, use `gpt-oss:120b` in Ollama.** Close other big apps first. For everything else, `gpt-oss:20b` is far quicker and nearly as good.

**To go further with giant models, more normal memory would help most**, more than a faster slot for card 1. It would allow larger models and leave room for a useful expert cache.

Leave vLLM until you want to serve many requests at once. That is its strength, and it is the only option here that needs WSL.

## Still unknown

- How much context fits alongside a 14 GB model, or alongside the 120b.
- How a model larger than normal memory and the cards together behaves when read from the SSD.
- How the 120b compares on harder questions, since it got full marks on these.
- Whether `tensor` mode stays reliable over very long outputs, or with other models.
- Speeds with long contexts or WoW running, and the 9b with its own built-in scout.
- Vulkan, vLLM, Accelerate and ExLlamaV3 speeds on this PC. Those rows come from documentation only.
- Whether a separate, newer llama.cpp build is faster than the copy inside Ollama.

## Sources

- Ollama: [multiple GPUs](https://github.com/ollama/ollama/blob/main/docs/faq.mdx), [GPU and Vulkan settings](https://github.com/ollama/ollama/blob/main/docs/gpu.mdx)
- llama.cpp: [multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), [releases](https://github.com/ggml-org/llama.cpp/releases)
- vLLM: [GPU requirements](https://github.com/vllm-project/vllm/blob/main/docs/getting_started/installation/gpu.md), [parallelism](https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md)
- Accelerate: [big model inference](https://github.com/huggingface/accelerate/blob/main/docs/source/concept_guides/big_model_inference.md)
- ExLlamaV3: [readme](https://github.com/turboderp-org/exllamav3), [releases](https://github.com/turboderp-org/exllamav3/releases)
- Motherboard: [ASUS specs](https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b650-e-wifi/techspec)
