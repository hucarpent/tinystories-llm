# tinystories-llm

A 34.6-million-parameter language model that writes short children's stories. The transformer, the tokenizer
and the training loop are written from scratch in PyTorch, and it was trained on an 8 GB M2 MacBook in about
8 hours.

[Download the weights](https://huggingface.co/hucarpent/tinystories-llm)

<img src="docs/demo.png" width="640" alt="The demo page: an opening sentence, a temperature slider and the story the model wrote">

It reliably writes simple, grammatical English in the style of its training stories. It is much less reliable
at keeping a plot together: see [Samples](#samples) and [Limitations](#limitations).

## Use

```sh
git clone https://github.com/hucarpent/tinystories-llm.git && cd tinystories-llm
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt      # Python 3.10 or later
.venv/bin/hf download hucarpent/tinystories-llm --local-dir weights     # 139 MB
.venv/bin/python generate.py --prompt "Write a story starting with: Once there was a beautiful fairy."
```

It runs on Apple silicon, an NVIDIA GPU or a plain CPU. Keep the `Write a story starting with:` form, because
it is the only instruction the model was trained on.

The page in the screenshot runs on your own computer. It adds that instruction for you, so you only type the
opening sentence:

```sh
.venv/bin/pip install gradio
.venv/bin/python app.py      # then open http://127.0.0.1:7860
```

## Results

Average loss per token on 5,000 random stories from the TinyStories validation split, which was not used for
training, and on 5,000 random stories that were:

| | Training stories | Held-out stories | Held-out perplexity |
|---|---|---|---|
| After pretraining, whole story | 1.198 | 1.554 | 4.73 |
| **After fine-tuning, story given its opening sentence** | 1.157 | **1.545** | **4.69** |

- The gap between the two columns is overfitting. Pretraining went over the same 12 million tokens about ten
  times.
- The second row leaves out the opening sentence, which the model only has to copy from the prompt. The two
  rows score different tokens, so they do not show whether fine-tuning helped.
- Perplexity depends on the tokenizer. With a vocabulary of only 2,048, these figures cannot be compared with
  those of models that use another one.
- Given 500 held-out prompts, the model began with exactly the requested sentence 73% of the time
  (temperature 0.8, top-k 40).

The training logs were not kept. These figures were measured afterwards on the final checkpoints, with each
story cut at 256 tokens and exact copies of training stories left out. To repeat the second row, run
`.venv/bin/python evaluate.py`.

## Samples

Twelve stories were generated from random held-out opening sentences, one try each, with temperature 0.8 and
top-k 40. These four were picked from the twelve by hand and are unedited.

**The best of the twelve.** *Write a story starting with: Once upon a time, there was a little girl named Lily.*

> Once upon a time, there was a little girl named Lily. She loved to play outside, especially when the sun was shining. One day, while she was playing, she saw a little bird with a hurt wing.
>
> Lily said,"Hello little bird, can you help me?"
>
> The bird replied,"No, I hurt my wing. It's very cold and I can't fly."
>
> Lily felt sad for the bird and said,"Don't worry, I will help you. Let's make a warm place for you!"
>
> Lily was happy to help the bird, so she gently picked it up and held it in her hand. The bird felt much better and flew away, licking its wing.
>
> Lily smiled and said,"Thank you, bird. You make me happy." The bird replied,"No problem, I'm glad I could help you. You are very kind."
>
> Lily felt happy too because she helped the bird. She said,"You're welcome, little bird. I'm glad I could help." The bird smiled and flew away. From that day on, Lily and the bird became good friends and went on many more adventures together.

**Typical: the plot slips.** *Write a story starting with: Once upon a time there was a clever little girl who
loved to build things.*

> Once upon a time there was a clever little girl who loved to build things. She liked to build towers and bridges with them. One day, she was playing in her backyard when she saw a big, scary wolf. The wolf growled at her, and Lily was frightened. She quickly ran away, but the wolf chased her."Come back!" Lily shouted."You can't be so clever!"
>
> But the wolf was too fast and ran away. Lily was very sad. She had worked so hard to build the wolf, but it was too late. The wolf had destroyed her building and she was very upset.
>
> The end.

**Typical: grammatical but aimless.** *Write a story starting with: One day, a little boy named Tim went to the
park with his mom.*

> One day, a little boy named Tim went to the park with his mom. They saw a big tree and wanted to discuss it. Tim's mom said,"Be careful, Tim!" Tim and his mom sat down and looked at the tree. Tim saw a small bird on the tree branch. He said,"Hello, bird! Can you please talk to me?" The bird nodded and said,"Yes, I can talk to you."
>
> Tim and his mom talked about the big tree soon. They talked about the bird and the big tree. Tim's mom said,"It is good to talk to animals, like the big tree." Tim and his mom talked about the big tree and the birds. They listened to the big tree and enjoyed their time together.

**One of the weakest: loses track of who is who.** *Write a story starting with: Once upon a time, there was a
sign in the sky.*

> Once upon a time, there was a sign in the sky. It was a beautiful song because it was making everyone happy. One day, the song started to ring. It was loud and unfamiliar, and all the birds were chirping as it flew.
>
> The other birds were scared. They did not know what to do. They flew away and hid in a tree. But then, something amazing happened. A little mouse flew into the tree and saw the sign.
>
> The mouse was so happy. It jumped up and down, jumping up and down. Then, it flew down and picked up the little mouse in its beak. The mouse was so happy and the song was so loud!
>
> From that day on, the little mouse was not scared. It knew it could trust the little mouse with its big eyes. And the little mouse was never scared of the loud song again.

## Limitations

- **Stories drift.** Characters swap roles, objects change and endings may not follow from what came before.
- **No factual knowledge.** Asked *What is the capital of France?*, it answered "The captain of Frank. Frank was
  at the beach with his dad and I'd always take him to the beach."
- **One kind of instruction.** Other requests mostly produce a story anyway. Asked for a poem about the sea, it
  wrote a story about a fish named Timmy.
- **Simple vocabulary.** It knows the words of stories for small children. An unusual opening sentence is often
  replaced or misread.
- **256-token context**, about 200 words. Most stories fit, but in a longer one the model no longer sees the
  beginning.
- **Little data.** It saw about 50,000 of the 2.1 million TinyStories, and it overfits them.
- **Lossy tokenizer.** Spaces before punctuation are dropped, which is why quotes look like `said,"Hello`.

Nothing filters the output, so read a story before giving it to a child.

## Model

A decoder-only transformer in the style of Llama:

| | |
|---|---|
| Parameters | 34,628,096 |
| Layers | 8 |
| Attention heads | 8 |
| Embedding size | 512 |
| Feed-forward size | 2,048 (SwiGLU) |
| Context | 256 tokens |
| Vocabulary | 2,048 (BPE, trained on the same stories) |
| Positions | Rotary (RoPE) |
| Normalization | RMSNorm, before each block |
| Output layer | Shares the embedding weights |

Attention uses PyTorch's `scaled_dot_product_attention`, and generation uses a KV cache.

## Training

**Data.** The first 50,000 documents of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
short stories written by GPT-3.5 and GPT-4 in words a small child would know. Dropping those under 150
characters leaves 49,976 stories, or 12.0 million tokens.

**Instruction data.** No instructions were written by hand or by another model. `make_stories.py` makes one pair
from each of the same stories: the instruction is `Write a story starting with:` followed by the story's first
sentence, and the response is the whole story. Only the response counts towards the loss.

| | Pretraining | Fine-tuning |
|---|---|---|
| Steps | 15,000 | 3,000 |
| Batch per step | 32 windows of 256 tokens | 32 windows of 256 tokens |
| Passes over the data | about 10 | about 2 |
| Peak learning rate | 4e-4 | 5e-5 |
| Time on an M2 MacBook with 8 GB | about 6 hours | under 2 hours |

Both use AdamW with a warmup of 1,000 steps and cosine decay. The windows are cut from one long run of tokens, so
no memory goes to padding.

To run the whole pipeline (download, tokenizer, pretraining, fine-tuning):

```sh
source .venv/bin/activate
./train_stories.sh
python export_weights.py      # writes weights/ from the final checkpoint, without the optimizer state
```

## Files

| | |
|---|---|
| `model.py` | The transformer and its sampling loop |
| `tokenizer.py`, `train_tokenizer.py` | The BPE tokenizer and its training |
| `make_stories.py` | Downloads TinyStories and makes the instruction pairs |
| `pretrain.py`, `finetune.py` | The two training stages |
| `evaluate.py` | Measures the figures under [Results](#results) |
| `export_weights.py` | Turns a training checkpoint into safetensors |
| `generate.py` | Writes a story from a prompt |
| `app.py` | The local web page |

## License

The code and the weights are under the [MIT License](LICENSE). TinyStories is not included in this repository
and keeps its own license, [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
