---
date: 2026-12-20
draft: false
categories:
  - Basics
---

# What's Inside an AI Model Folder? A Guide to Hugging Face Model Files

*A model repository is more than a large weights file. Its configuration, tokenizer and supporting files tell the runtime how to interpret and use those weights.*

When you download an AI model from the Hugging Face Hub, you may see a folder containing files such as:

- `config.json`
- `model.safetensors` or several numbered weight files
- `model.safetensors.index.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `chat_template.jinja` (in some repositories)
- `generation_config.json`
- `README.md`

If you are new to model deployment, it is not always obvious which files contain the model itself, which files describe it, and which files are needed to turn text into model input.

This matters when you deploy a model with a serving engine such as vLLM. The runtime needs more than a path to a large file: it needs to identify the architecture, load the right weights, and prepare inputs in the format the model expects.

This guide explains the common files and how to inspect a model repository before deploying it.

<!-- more -->

## First, understand the three groups of files

Most text-generation model repositories contain files that serve three broad purposes:

1. **Model definition and weights:** describe the model architecture and store its learned parameters.
2. **Tokenizer and input preparation:** convert text into the token IDs and special structures the model expects.
3. **Generation and repository metadata:** provide default generation settings, documentation and licensing information.

Not every repository has every file. Names and layouts vary by model family, framework, format and whether the repository contains a full model, an adapter or a multimodal model.

Here is an illustrative directory layout:

```text
my-model/
├── README.md
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

A larger checkpoint may use multiple weight shards and an index file instead of one `model.safetensors` file.

## 1. config.json: the model blueprint

The `config.json` file describes the model architecture and configuration. It is usually one of the first files a deployment runtime needs to inspect.

Depending on the model family, it may contain fields such as:

- `model_type`: identifies the model family.
- `architectures`: names the model architecture class.
- `hidden_size`: describes the width of the model's hidden representations.
- `num_hidden_layers`: gives the number of transformer layers.
- `num_attention_heads`: gives the number of attention heads.
- `vocab_size`: describes the model's token-embedding / output vocabulary dimension; it can be larger than the tokenizer's actual vocabulary.
- Context-related settings, whose names and interpretation vary by architecture.

A simplified example might look like this:

```json
{
  "model_type": "example_model",
  "architectures": ["ExampleForCausalLM"],
  "hidden_size": 4096,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "vocab_size": 32000
}
```

This is an illustrative example, not the configuration of a real model. Actual field names and values differ between architectures.

**Why it matters:** the configuration helps the runtime determine which model implementation to instantiate and how to interpret the checkpoint tensors. vLLM uses the architecture information when selecting a model implementation. Its documentation recommends checking the `architectures` field when assessing native architecture support.

Do not treat `config.json` as proof that a model will run on a particular setup. Successful deployment also depends on the serving-engine version, supported model features, weight format, hardware and software environment.

## 2. model.safetensors: the learned weights

The weights are the numerical parameters learned during training. They are the data that gives the model its learned behaviour.

A common format is **Safetensors**:

```text
model.safetensors
```

Safetensors is designed to store tensors without using Python pickle serialization. It is widely used for distributing model weights and is generally preferable to loading an unfamiliar pickle-based checkpoint such as a `.bin` file.

You may also encounter files such as:

- `pytorch_model.bin`
- `model.pt`
- `*.pth`

The exact naming depends on the framework and export process. Do not assume every file with a familiar extension is interchangeable: the serving runtime must support the checkpoint format and its model architecture.

A useful distinction:

- `config.json` describes the model structure.
- `model.safetensors` contains the learned tensor values for that structure.

The configuration is not the model's learned knowledge by itself, and the weights are not useful without a compatible architecture and loading implementation.

Safetensors reduces risks associated with pickle-based weight loading, but it does not make an entire model repository automatically trustworthy. Review the repository, its source and its license before using it. Be especially careful when enabling `trust_remote_code` (or the `--trust-remote-code` option for `vllm serve`): this allows custom code from the model repository to execute in your environment. Only enable it when you have reviewed and trust that code.

## 3. Why are there multiple model weight files?

Large models are often split into smaller checkpoint files called **shards**.

Instead of one file, you might see:

```text
model-00001-of-00004.safetensors
model-00002-of-00004.safetensors
model-00003-of-00004.safetensors
model-00004-of-00004.safetensors
model.safetensors.index.json
```

The index file maps parameter names to the shard that contains each parameter. It commonly includes:

- `metadata`, which can include the total checkpoint size.
- `weight_map`, which maps each tensor name to its shard filename.

For example, a simplified index might contain:

```json
{
  "metadata": {
    "total_size": 16000000000
  },
  "weight_map": {
    "model.embed_tokens.weight": "model-00001-of-00004.safetensors",
    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00004.safetensors",
    "lm_head.weight": "model-00004-of-00004.safetensors"
  }
}
```

This is an illustrative fragment. A real index contains many more tensor entries.

Sharding is a packaging and loading mechanism. It does **not** mean that each shard is a separate model, and it does not automatically mean the model will be distributed across multiple GPUs. The runtime decides how to load and place the weights.

When inspecting a sharded repository, check that all shard files referenced by the index are present. A missing shard can prevent the checkpoint from loading.

## 4. tokenizer.json and tokenizer_config.json: preparing the input

A language model does not receive ordinary text directly. Text is converted into token IDs before it is processed by the model.

The tokenizer files describe how that conversion works.

### tokenizer.json

This file commonly contains the tokenizer's vocabulary, tokenization model and related processing information. It allows the tokenizer implementation to convert text into token IDs and decode token IDs back into text.

### tokenizer_config.json

This file contains tokenizer settings and metadata. Depending on the model, it may include:

- The tokenizer class.
- Special-token definitions.
- Model input-length metadata.
- A chat template used to format conversational messages. In some newer repositories, this is stored separately as `chat_template.jinja` rather than inside `tokenizer_config.json`.

The chat template is particularly important for instruction-tuned models. It defines how messages, roles and control tokens are arranged before the prompt is sent to the model.

### special_tokens_map.json

Some repositories include a separate mapping for special tokens, such as beginning-of-sequence, end-of-sequence, unknown or padding tokens.

The exact set depends on the model. Some tokenizers keep this information in other files, so the separate map is not guaranteed to exist.

**Why it matters:** using an incompatible tokenizer or chat template can produce incorrect tokenization or prompt formatting, even when the model weights load successfully.

## 5. generation_config.json: default generation behaviour

A repository may contain:

```text
generation_config.json
```

This file stores default generation settings. Depending on the model, it can include values related to sampling, token limits and special tokens used to start or stop generation.

Examples of settings you may encounter include:

- `temperature`
- `top_p`
- `top_k`
- `do_sample`
- `eos_token_id`

These settings influence how output is generated; they do not change the learned weights.

The serving application or runtime may supply its own generation parameters. Therefore, the file's presence does not mean every deployment will use those defaults. In current vLLM documentation, `--generation-config` defaults to `auto`, which loads the model repository's generation configuration as default sampling parameters unless the request overrides them. Older vLLM releases documented different defaults, so check the documentation for the exact vLLM version you deploy and the value of this flag.

## 6. README.md: the model card and usage notes

The `README.md` file on the Hugging Face Hub is commonly the model card.

It may explain:

- What the model is intended to do.
- Which base model or training approach it uses.
- Supported languages and tasks.
- Known limitations and evaluation results.
- Intended use and restrictions.
- License information.
- Example usage and recommended settings.

Read the model card before downloading or deploying a model. In particular, check the license and usage restrictions. A model being publicly downloadable does not automatically mean it is approved for every commercial or production use.

The model card is documentation, not a substitute for the configuration or weight files.

## 7. Multimodal models and other repository layouts

The examples so far focus on text-generation models. Vision, audio and other multimodal models can include additional files.

For example, you may see:

- `preprocessor_config.json`
- Image processor or feature extractor settings.
- Processor configuration and chat-template metadata.
- Additional vocabulary or merge files.
- Separate vision, audio or other component weights.

A multimodal model may need a processor that prepares more than text. For example, an image input may need resizing, normalization and conversion into the representation expected by the model.

Some repositories also contain **adapter-only** checkpoints, such as LoRA adapters. These are not complete standalone model weights. They are intended to be used with a compatible base model and may include files such as `adapter_config.json` and `adapter_model.safetensors`.

Do not assume that every repository containing a `config.json` and a weights file is a complete, standalone model.

## 8. What should you check before deploying with vLLM?

Before starting a deployment, inspect the repository and answer these questions:

| Check | What to look for | Why it matters |
|---|---|---|
| Model architecture | `model_type` and `architectures` in `config.json` | Helps establish which implementation is required |
| Weight files | Safetensors or another supported checkpoint format | The runtime must be able to load the weights |
| Sharded checkpoint | All shard files referenced by the index are present | Missing shards can break loading |
| Tokenizer | Tokenizer files and special-token settings | Input must be prepared correctly |
| Chat template | Template metadata, if the model is conversational | Messages must be formatted as expected |
| Model type | Text-only, vision, audio or multimodal | Additional processor support may be required |
| Adapter status | Full checkpoint or adapter-only repository | An adapter may require a separate base model |
| License and model card | License, restrictions and intended use | Download access is not the same as usage permission |
| Runtime support | Architecture and features supported by your vLLM version | A valid model repository may still be incompatible with the runtime |

vLLM generally loads models from the Hugging Face Hub or a local model path. Its supported-model documentation explains the architectures and backends it can use. A model that is not natively supported may still be usable through vLLM's Transformers modeling backend, provided its implementation and required features are compatible. However, a model's architecture appearing in a support list—or being usable through a fallback backend—is only one part of deployment readiness. Confirm support for the specific vLLM release and model features you intend to use.

Also keep model revisions reproducible. A repository's `main` branch can change over time. For repeatable deployments, record the exact model revision or commit used, along with the serving-engine and environment versions.

## Putting it together

Think of a model folder as a package of related components:

- **Configuration** tells the runtime what architecture it is dealing with.
- **Weights** contain the learned parameters.
- **Tokenizer and processor files** prepare inputs and decode outputs.
- **Generation settings** provide optional defaults for producing responses.
- **Model-card and license information** explain how the model should be understood and used.

When a deployment fails, the error may not be caused by the weights alone. The architecture may not be supported by the selected runtime, a tokenizer asset may be missing, the checkpoint may be incomplete, or the repository may require an additional processor or base model.

Understanding the files gives you a better starting point for investigating those failures. It also helps you distinguish a model packaging problem from a GPU, driver, CUDA, framework or serving-runtime problem.

The next step in this series is to understand how much GPU memory a model needs—and why the size of the weight files is only part of that calculation.

## Further reading

- [Hugging Face: Transformers model repositories and their files](https://huggingface.co/docs/hub/transformers)
- [Hugging Face: Loading models and sharded checkpoints](https://huggingface.co/docs/transformers/models)
- [Hugging Face: Safetensors](https://huggingface.co/docs/safetensors/index)
- [vLLM: Supported models](https://docs.vllm.ai/en/latest/models/supported_models/)
- [vLLM: Hugging Face integration](https://docs.vllm.ai/en/latest/design/huggingface_integration/)

## Tested on

This is a concept and file-format guide. It contains illustrative directory and JSON examples, not commands to run. No GPU, driver, CUDA, PyTorch or vLLM version was tested for this post.
