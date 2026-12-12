---
date: 2026-12-13
draft: false
categories:
  - Basics
---

# Training vs Inference: Teaching a Model and Putting It to Work

*Training changes a model's parameters. Inference uses the trained parameters to produce an answer.*

The words **training** and **inference** appear in almost every discussion about machine learning. They are related, but they describe two different stages of a model's life.

Training is how a model learns patterns from data by adjusting its parameters. Inference is what happens when we give a trained model new input and ask it to produce an output.

If you use a chatbot, generate an image, classify a document or ask a model to summarize a report, you are using inference. The model was trained earlier; your request normally does not train it again.

Understanding this distinction helps explain why training and inference have different hardware needs, software stacks and operating costs.

<!-- more -->

## Start with the model's parameters

A neural network contains numerical parameters, commonly called **weights**. During training, the model processes examples and its parameters are adjusted so that its outputs become more useful according to a chosen objective.

For a language model, the training data may contain large collections of text and code. The model learns statistical patterns in that data. It does not store every example as a simple lookup table; its parameters are adjusted to represent patterns that help it predict the next token.

After a training run, the resulting parameters can be saved as a model checkpoint. That checkpoint is what an inference system later loads.

A useful distinction is:

- **Training:** calculate how the model performed, determine how its parameters should change, and update them.
- **Inference:** use the current parameters to calculate an output for new input, without updating those parameters.

The model architecture may be the same in both stages. What changes is the work being performed.

## Training: changing the model

A simplified training step looks like this:

1. A batch of examples is prepared and converted into model inputs.
2. The model processes the inputs and produces predictions.
3. A loss function measures how far those predictions are from the training targets.
4. Backpropagation calculates gradients: how the loss changes with respect to the model's parameters.
5. An optimizer uses those gradients to update the parameters.

The process repeats over many batches and often across multiple passes through the training data. The model's parameters change as training progresses.

```mermaid
flowchart LR
    A[Training examples] --> B[Forward pass]
    B --> C[Predictions and loss]
    C --> D[Backpropagation]
    D --> E[Optimizer updates weights]
    E -->|next batch| B
```

Training is not limited to creating a model from random initial weights. There are several common stages:

- **Pretraining** builds a general-purpose model from a large dataset.
- **Continued pretraining** continues training an existing model on additional data.
- **Fine-tuning** continues training a pretrained model on a smaller, more specific dataset.
- **Post-training** is a broad term for later stages that shape a model's behavior, which can include supervised fine-tuning and preference-based methods.

Fine-tuning is still training: the model's parameters are updated. It starts from an existing checkpoint rather than from random initial values.

Training generally needs more than the model weights. It also needs memory for intermediate activations, gradients and optimizer state. The exact requirements depend on the model, precision, batch size, sequence length, training method and whether techniques such as gradient checkpointing or parameter-efficient fine-tuning are used.

That is one reason training large models often requires substantial GPU capacity and careful distributed-computing choices.

## Inference: using the model

Inference starts with a trained model checkpoint. The runtime loads the model and processes new input to produce an output.

For a text-generation model, the simplified flow is:

1. The input text is converted into tokens.
2. The runtime processes those tokens using the model's existing weights.
3. The model predicts a distribution over possible next tokens.
4. A decoding strategy selects the next token.
5. The process repeats until generation stops or a configured limit is reached.
6. The output tokens are converted back into text.

```mermaid
flowchart LR
    A[New prompt] --> B[Tokenization]
    B --> C[Model forward pass]
    C --> D[Select next token]
    D --> E{Stop?}
    E -->|No| F[Append token to context]
    F --> C
    E -->|Yes| G[Detokenize]
    G --> H[Generated response]
```

The key point: **ordinary inference does not update the model's weights**. The model uses what it learned during training to respond to the new input.

While generating a response, the runtime keeps the attention keys and values for tokens it has already processed in a **KV cache**, so it does not recompute them for every new token. Some engines, including vLLM, can also reuse cached blocks for a later request that starts with the same text (prefix caching). Either way, the cache is temporary inference state; it does not change the model's learned weights.

A user's feedback also does not automatically retrain a model. Updating model behavior through fine-tuning or another training process is a separate workflow that requires data preparation, a training run and a new or updated model checkpoint.

## Training and inference compared

| Area | Training | Inference |
|---|---|---|
| Main purpose | Learn or adapt model parameters | Produce outputs from new inputs |
| Parameters | Updated during training | Normally fixed during a request |
| Typical work | Forward pass, loss calculation, backpropagation and optimizer step | Forward computation and output generation |
| Memory needs | Weights, activations, gradients and optimizer state | Weights, KV cache, activations and runtime buffers |
| Workload pattern | Training jobs over datasets and batches | Individual or batched requests, often continuously |
| Main performance concerns | Training time, throughput, convergence and stability | Time to first token, generation speed, latency and throughput |
| Typical output | Checkpoints and training metrics | Predictions, generated tokens or other model outputs |

These are general patterns, not strict rules. Some systems combine training and inference workflows, and specialised methods can change the resource profile. But the distinction between updating parameters and using fixed parameters remains useful.

## Why inference has its own engineering challenges

It is tempting to think inference is simply the easy part after training. It is different, not trivial.

A production inference service must load the model, manage finite GPU memory and respond to requests with acceptable latency. It may need to serve many users at once while handling different prompt lengths and output lengths.

For large language models, memory use is not just the model weights. The runtime also needs space for the KV cache, temporary execution buffers and other allocations. Longer contexts and more concurrent requests can increase the KV-cache requirement.

Serving engines such as **vLLM** focus on this problem. They schedule requests and manage memory so that GPUs can be used efficiently across concurrent workloads. They can also expose an HTTP API so applications can send prompts and receive generated responses.

That means inference has its own optimization questions:

- How long does the first generated token take?
- How quickly are subsequent tokens produced?
- How many requests can be served concurrently?
- How much GPU memory does the model and its KV cache require?
- What happens when requests have very different context lengths?
- Do the driver, CUDA environment, framework build and runtime support the target GPU?

These are serving and deployment questions. They are not answered by knowing only how the model was trained.

## Why the distinction matters when choosing hardware

Training and inference can use the same class of GPU, but their memory and compute requirements differ.

During training, the system needs memory for gradients and optimizer state in addition to the weights and activations. During inference, those training-only states are normally absent, but the service still needs memory for weights, context and concurrent requests.

For inference, a model may fit on a GPU for a short prompt but fail to serve the intended context length or concurrency. A deployment that works for one test request may not meet production throughput or latency requirements.

So the right question depends on the job:

- **For training:** can the hardware support the model, training method, batch size and sequence length efficiently?
- **For inference:** can the hardware load the model and serve the expected context lengths, request volume and concurrency within the latency target?

A GPU choice that is sensible for one stage is not automatically the right choice for the other.

## Putting it together

Training creates or adapts the model by updating its parameters. Inference uses those parameters to generate predictions or responses for new inputs.

The distinction is simple:

**Training changes the model. Inference uses the model.**

The next time you send a prompt to a self-hosted language model, the GPU is not normally training the model on your message. It is running inference: processing your input and generating tokens with the model that was trained earlier.

That is the work a serving stack such as vLLM is designed to handle.

## Further reading

- [NVIDIA: What's the Difference Between Deep Learning Training and Inference?](https://blogs.nvidia.com/blog/difference-deep-learning-training-inference-ai/)
- [Hugging Face Transformers: Fine-tuning](https://huggingface.co/docs/transformers/training)
- [vLLM: Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/)

## Tested on

This post explains concepts only; it has no commands to run, so there is no test setup. It does not claim that a particular GPU, driver, CUDA, PyTorch or vLLM version was tested.
