---
date: 2026-12-06
categories:
  - Basics
---

# Beyond the Model: What It Takes to Run an LLM

*The weights, inference runtime, GPU software stack and API behind a working LLM deployment.*

"We host the model ourselves" sounds like one thing. In practice, it
describes several components working together: the **model weights**, an
**inference runtime** that executes them, a **GPU** that performs much of
the computation, and an **API** that other programs use to send requests.
The software stack connecting the runtime to the GPU matters too.

Understanding these pieces gives you a useful way to plan a deployment and
to narrow down where a failure is occurring.

<!-- more -->

## The model: weights and architecture

A trained language model consists of parameters (often called **weights**)
and an architecture that defines how those parameters are used. The weights
are stored as files. During inference, the runtime loads and uses them to
generate output from input tokens.

A model's parameter count gives a first approximation of the storage
required for its weights. For a model with 7 billion parameters:

| Weight representation | Nominal bytes per parameter | Approximate weight storage |
|---|---:|---:|
| FP16 / BF16 | 2 | 14 GB |
| 8-bit | 1 | 7 GB |
| 4-bit | 0.5 | 3.5 GB |

These are decimal-GB arithmetic estimates (parameter count multiplied by
nominal bytes per parameter). They are not a promise about the size of a
downloaded model or its runtime memory footprint. Actual files can include
metadata, scales, zero points, unquantized tensors and other model-specific
data. Quantized formats also have packing and format overhead.

Quantization stores many weights with fewer bits. It can reduce memory
requirements, but the trade-offs depend on the quantization method, model,
runtime and hardware. Lower bit width does not automatically mean a
proportional increase in inference speed.

Most importantly, **model file size is not the same as total GPU memory
required for inference**. The runtime needs memory for more than weights.

## The runtime: the program that executes the model

The **inference runtime** (also called an inference or serving engine) loads
the model, prepares input, runs the computations and produces output
tokens.

Common options include vLLM, Hugging Face Transformers, TensorRT-LLM and
llama.cpp. They have different hardware support, execution strategies,
features and deployment trade-offs.

A simplified request flow is:

1. A tokenizer converts the input text into tokens.
2. The runtime prepares the model inputs and executes the model.
3. The model generates output tokens.
4. The tokenizer converts the output tokens back into text.

Serving engines such as **vLLM** are designed to serve requests efficiently,
including managing GPU memory and scheduling or batching multiple
requests. The details vary by runtime and configuration.

The runtime also depends on a software environment. Depending on the
deployment, that can include Python, PyTorch, CUDA libraries, compiled
GPU kernels and other native dependencies. A model and GPU can both be
valid while the runtime still fails because one of these dependencies is
missing or incompatible.

Examples include:

- The installed PyTorch build does not provide the CUDA support required
  by the application.
- A required shared library cannot be found or the wrong library is loaded.
- The runtime does not support the model architecture or selected
  configuration.
- A required GPU kernel is unavailable for the installed GPU architecture.

This is why checking only whether the model files exist is not enough.

## The GPU: memory and architecture both matter

LLM inference involves large numbers of numerical operations. GPUs are
widely used because they can perform many of these operations in parallel.

Two GPU properties are particularly important when hosting a model.

### GPU memory (VRAM)

The model weights need memory, but they are only one part of the workload.
The runtime may also need GPU memory for:

- **KV cache:** attention keys and values retained so the model does not
  need to recompute them for every generated token.
- **Activations and temporary buffers:** intermediate values and working
  memory used during execution.
- **Runtime and framework allocations:** memory reserved by the serving
  engine, framework and supporting libraries.

A useful mental model is:

**Total GPU memory use = weights + KV cache + execution buffers and
activations + runtime/framework allocations.**

This is a conceptual breakdown, not an exact sizing formula. Actual
allocations depend on the model architecture, precision, runtime,
configuration and workload.

The KV cache is especially important for serving. Its size is influenced
by the model's attention design, number of layers, number of KV heads,
head dimension, cache data type, retained token count and number of
concurrent sequences. Longer contexts and more concurrent requests can
therefore increase memory use even though the model weights have not
changed.

For that reason, a model whose weights appear to fit in available VRAM
may still fail to load with the chosen runtime settings, or may load but
have insufficient memory for the intended context length and concurrency.

The practical question is not simply "How large are the model files?" It
is "How much memory does this model and serving workload require under
this runtime configuration?" A later post in this series works through
GPU memory estimation in more detail.

### GPU architecture

GPU generations have different hardware capabilities. Software runtimes
often rely on compiled kernels and libraries that must support the target
GPU architecture.

A GPU can be visible to the operating system while a particular runtime
operation still fails because the installed software does not support that
architecture or instruction path. This is not necessarily a faulty GPU.

Compatibility depends on the GPU, driver, CUDA components, framework build,
runtime version and the kernels used by the workload. Avoid treating a
single version number as proof that the complete stack is compatible.

### The NVIDIA driver and CUDA software

For NVIDIA deployments, the driver and CUDA software are related, but
they are not the same component.

- **NVIDIA driver:** allows the operating system and applications to
  communicate with the GPU. Its version must support the CUDA features
  required by the application.
- **CUDA runtime and libraries:** provide software components used by
  applications to execute work on NVIDIA GPUs. These may be installed on
  the host, included in a container image, or supplied through the
  framework environment.
- **Framework and runtime builds:** PyTorch and serving engines may be
  built or packaged against particular CUDA versions and may include
  compiled GPU code.

In particular, the `CUDA Version` shown by `nvidia-smi` describes the
CUDA level supported by the installed driver; it does not identify the
CUDA runtime libraries that a Python process has loaded. A container may
use CUDA runtime libraries supplied by its image or framework environment.
Inspect the environment in which the inference process actually runs.

## The API: how applications reach the model

Once the runtime has loaded the model and is ready to serve requests, an
API server exposes it to other programs. Commonly, this is an HTTP service
that accepts requests and returns generated responses.

vLLM, for example, can expose an OpenAI-compatible API. This makes it
easier to integrate with applications and libraries that already send
requests using OpenAI-style endpoints and payloads.

"OpenAI-compatible" describes an API shape; it does not guarantee that
every endpoint, parameter or feature behaves identically across
implementations. Check the serving engine's documentation for the
specific capabilities you need.

The API layer has its own failure modes, including incorrect endpoint
configuration, authentication, networking, request validation and timeouts.
A model can be loaded and healthy while an application is still unable to
reach it.

## A practical way to locate a failure

Start by identifying the layer reporting the first useful error. The
symptom is a clue, not proof of root cause; failures can cross layer
boundaries.

| Layer | Example symptom | First areas to inspect |
|---|---|---|
| Model | Model configuration cannot be parsed or files cannot be loaded | Model files, configuration, architecture and weight format |
| Runtime | Import or initialization failure | Python environment, PyTorch, vLLM and native dependencies |
| GPU and software stack | CUDA initialization, unsupported-kernel or out-of-memory error | GPU visibility, driver, CUDA libraries, GPU architecture and memory workload |
| API | Requests fail although the runtime is serving | Endpoint, authentication, networking, request format and server logs |

For example, an out-of-memory error points towards GPU memory pressure, but
the investigation should include context length, concurrency and runtime
memory settings—not just model weight size. A "not supported on this
device" error calls for checking the GPU architecture and the software
kernels in use. A connection failure calls for checking the API path and
networking, while also confirming that the inference process is healthy.

Collect evidence before changing versions or configuration. Record the
environment, relevant logs and the exact error. This makes troubleshooting
more repeatable and reduces the risk of changing a component that was not
the cause.

## Putting it together

When someone says "we host the model", they are operating a stack:

1. **Model:** weights and architecture.
2. **Runtime:** software that loads and executes the model.
3. **GPU:** hardware that performs the computation and provides finite
   memory.
4. **Driver and CUDA software:** components that connect the runtime to
   the GPU.
5. **API:** the interface applications use to submit requests and receive
   responses.

These components must work together. A model can be valid but unsupported
by the runtime. A runtime can start but lack memory for the intended
workload. A GPU can be detected while a required kernel is unavailable.
And a healthy inference process can still be unreachable through the API.

The useful first troubleshooting question is: **which layer is failing,
and what evidence supports that diagnosis?** The rest of this series
examines each layer in more detail, using concrete configurations, commands
and observed errors.

## What comes next

The next posts will go deeper into the topics introduced here:

1. **How Much GPU Memory Does an LLM Actually Need?** — weights, KV cache,
   context length and concurrency.
2. **Understanding CUDA, NVIDIA Drivers and PyTorch Compatibility** — how
   the GPU software stack fits together.
3. **What Happens When vLLM Starts Loading a Model?** — model loading,
   initialization and memory allocation.
4. **Understanding KV Cache and Context Length** — why workload settings
   change memory requirements.
5. **Why a Model Fails on a Newer GPU Architecture** — hardware support,
   kernels and software compatibility.

## Tested on

This post explains concepts only; it has no commands to run, so there is no
test setup. Later posts that document implementation or troubleshooting
will list the exact GPU, driver, CUDA, PyTorch and vLLM versions used, along
with relevant observed output. Conceptual explanations here should not be
read as a claim that a particular version combination has been tested.
