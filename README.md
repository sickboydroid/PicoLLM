# PicoLLM

![C++17](https://img.shields.io/badge/C%2B%2B-17-3569a7) ![Models](https://img.shields.io/badge/models-n--gram-597b4a) ![Build](https://github.com/sickboydroid/PicoLLM/actions/workflows/build.yml/badge.svg)

**Learn the mechanics of text generation by building small language models from scratch in C++.**

PicoLLM is an experimental collection of statistical language models. It starts with character and word transitions to explore tokenization, context windows, frequency distributions, and sampling. The project also includes a compact matrix class for future neural-network experiments.

## How it works

```mermaid
flowchart LR
    A[Training text] --> B[Characters or words]
    B --> C[Sliding context window]
    C --> D[Transition counts]
    D --> E[Sample next token]
    E --> F[Generated text]
    E --> C
```

| Model | Implementation | Context |
| --- | --- | --- |
| Character Markov | `src/markov.cpp` | Configurable 1–13 ASCII characters, packed into a 64-bit key |
| Word model | `src/token.cpp` | Two words, integer vocabulary IDs |
| Character baseline | `src/back.cpp` | Four-character context, explicit probability normalization |
| Matrix utilities | `src/matrix.hpp` | Addition, multiplication, transpose, exponentiation |

## Quick start

Requirements are a C++17 compiler and Make. The three executables use the C++ standard library.

```sh
git clone https://github.com/sickboydroid/PicoLLM.git
cd PicoLLM
make
./build/word-markov examples/sample.txt
```

Enter `the moon` at the prompt to generate a continuation. Try the character model with the same corpus.

```sh
./build/char-markov examples/sample.txt
# Context length: 4
# Seed: type "the" followed by a space
```

Type `exit` to finish. Output is sampled from learned transitions and may stop when the model encounters an unseen context.

## Use a larger training corpus

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) from Ronen Eldan and Yuanzhi Li is suitable for experiments with simple English narratives. Download the optional GPT-4 training and validation text files with:

```sh
./scripts/fetch_data.sh
./build/word-markov data/TinyStories/TinyStoriesV2-GPT4-train.txt
```

The training file is about 2.23 GB. Large corpora may require substantial RAM to hold the transition tables, especially with longer contexts. The upstream dataset is released under CDLA-Sharing 1.0; see its [dataset card](https://huggingface.co/datasets/roneneldan/TinyStories) and [research paper](https://arxiv.org/abs/2305.07759). The repository includes a small original demonstration corpus for fast, offline runs.

## Development

```sh
make test
```

The smoke tests compile and run each model on the sample text. These experiments are statistical n-gram models that explore foundations of language modelling and provide a starting point for future architectures.
