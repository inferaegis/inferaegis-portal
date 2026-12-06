---
draft: true
date: 2026-12-13
categories:
  - Basics
---

# What "hosting a model" means

"We host the model ourselves" sounds like one thing. It is really four
things stacked on top of each other: the **weights**, a **runtime** that
runs them, a **GPU** that does the maths, and an **API** that other programs
talk to. When something breaks, it almost always breaks at one of these
layers, or at the seam between two of them. This post walks through each
layer, so the rest of this series has a shared map.

<!-- more -->

## Weights: the model itself

A trained language model is, physically, a set of files full of numbers.
Those numbers are the **weights** (also called parameters). Training is the
expensive process that sets them; once training is done, they are fixed.

When people say a model has "7 billion parameters", they mean those files
hold about 7 billion numbers. How much disk and memory that takes depends on
how each number is stored:

| Stored as | Bytes per number | 7 billion numbers |
|---|---|---|
| 16-bit (FP16 / BF16) | 2 | about 14 GB |
| 8-bit | 1 | about 7 GB |
| 4-bit | 0.5 | about 3.5 GB |

That table is just multiplication, and it is the first reason hosting is
hard: the weights alone often do not fit on the GPU you have. Storing
numbers with fewer bits (quantization) is one way out, with trade-offs that
get their own post later in this series.

Weights on their own do nothing. They are like a recipe book with no
kitchen.

## The runtime: the program that uses the weights

The **runtime** (also called the inference engine or serving engine) is the
software that loads the weights into memory, takes your text, turns it into
tokens, runs the maths, and turns the result back into text.

You could write this yourself in a few lines with a general library, and it
would work for one user at a time. Serving engines such as **vLLM** exist
because doing it *fast*, for *many users at once*, without running out of
memory, is a hard engineering problem: they manage GPU memory carefully and
batch many requests together.

The runtime is also where most version trouble lives. It depends on a deep
stack of other software (PyTorch, CUDA libraries, compiled GPU code), and
each piece has to match the others and the GPU underneath. A later post is
entirely about why those versions must line up.

## The GPU: where the maths happens

Generating text is mostly a huge number of multiplications, repeated for
every token. A GPU does thousands of these at once, which is why serving a
model on a CPU is usually painfully slow.

Two GPU facts matter most when hosting:

- **Memory (VRAM).** The weights have to fit, plus working space for every
  conversation in flight. "Will this model fit on my GPU?" is a question
  with real arithmetic behind it, and it gets its own post.
- **Generation (architecture).** Each GPU generation needs code compiled for
  it. If the software you installed was not built for your GPU's
  generation, it can fail even though the GPU is perfectly healthy. Newer
  GPUs often hit this first, before the software catches up.

The GPU also needs a **driver**, the piece of the operating system that lets
programs use it. The driver is one more layer whose version has to be new
enough for the software above it.

## The API: how everything else talks to the model

Once the runtime has the model loaded on the GPU, other programs need a way
to send it text and get answers back. That is the **API**: usually a small
web server listening on a port, accepting requests over HTTP.

Many serving engines, vLLM included, offer an API that copies the shape of
OpenAI's. That is a practical choice: any tool or library written to talk to
OpenAI can be pointed at your own server just by changing its address. A
later post in this series sets one up step by step and sends it a first
request.

## Putting it together

When someone says "we host the model", they mean:

1. **Weights**: files they downloaded or trained.
2. **Runtime**: a serving engine that loads them.
3. **GPU**: hardware with enough memory, of a generation the runtime was
   built for, with a recent enough driver.
4. **API**: a server that other programs call.

When hosting goes wrong, a useful first question is: *which layer is
complaining?* An out-of-memory error points at the GPU's memory. A
"not built for this device" error points at the runtime and the GPU
generation not matching. A connection error points at the API layer. The
rest of this series goes layer by layer, with real commands and real
errors.

## Tested on

This post explains concepts only; it has no commands to run, so there is no
test setup. Later posts in the series list the exact GPU, driver, CUDA,
PyTorch and vLLM versions they were run on.
