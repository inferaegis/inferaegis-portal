---
date: 2026-12-27
draft: false
categories:
  - Basics
---

# How to Choose the Right LLM: Selecting a Model for Your Requirements

*The best model is not necessarily the biggest, newest or highest-ranked one. It is the model that meets your quality, workload, deployment and operating constraints.*

There is no single best large language model for every application.

A model that performs well on coding benchmarks may be a poor fit for a multilingual customer-support assistant. A model with a very large context window may be unnecessary for short classification tasks. A powerful model may produce excellent answers but miss your latency or infrastructure budget.

Model selection is therefore an engineering decision, not a popularity contest.

This guide gives you a practical way to narrow the field, understand the different model variants, and test candidates against the requirements of the application you actually intend to build.

<!-- more -->

## Start with the job, not the model

Before comparing model names or parameter counts, write down what the application must do.

Be specific. "We need an AI assistant" is not a useful requirement. "We need an internal assistant that answers questions from 2,000 engineering documents, cites the source passages, and serves 30 concurrent employees" is much better.

Start by answering these questions:

| Requirement | Questions to answer |
|---|---|
| Task | Is the model generating answers, writing code, summarising, extracting fields, classifying, translating or reasoning through multi-step problems? |
| Users and language | Who will use it? Which languages, terminology and writing styles must it handle? |
| Input | Will it receive plain text, long documents, code, images, audio or structured data? |
| Output | Does it need free-form text, strict JSON, tool calls, citations or a fixed schema? |
| Quality | What does a correct answer look like? Which mistakes are unacceptable? |
| Workload | How many requests arrive, how long are prompts and responses, and how much concurrency is expected? |
| Deployment | Must it run on-premises, in a private cloud, on a specific GPU, or can it use a hosted API? |
| Constraints | What are the latency, cost, privacy, licensing and operational limits? |

These answers become your selection criteria. Without them, model comparisons are mostly guesswork.

## Understand what kind of model you are selecting

Model repositories often contain several variants derived from the same model family. The labels matter because they describe different training stages and intended behaviour.

### Base or pretrained models

A base model is the checkpoint produced by pretraining. It learns patterns in data and predicts continuations. It is useful as a starting point for further training, fine-tuning and some specialised workflows.

A base model is not automatically the best choice for a chat application. It may continue a prompt rather than reliably follow instructions or maintain a conversational format.

### Instruction-tuned or chat models

An instruction-tuned model has received additional training to follow instructions. Chat variants are generally the more appropriate starting point for assistants, question answering and conversational applications.

For most application teams building an assistant, start by evaluating an instruction-tuned checkpoint rather than assuming the raw pretrained base checkpoint will behave like a chat assistant.

### Reasoning-oriented models

Some models are trained or configured to spend more computation on multi-step problem solving. They may help with tasks that require complex reasoning, planning or code analysis.

That does not make them automatically better for every workload. Reasoning models may generate additional reasoning tokens before the final answer, increasing output length and therefore latency and serving cost. In vLLM, a supported reasoning model may require an appropriate `--reasoning-parser` to expose reasoning separately from the final answer. Some model families also use their chat template to control whether a thinking mode is enabled; check the model card and the serving documentation for the exact model and runtime. Test whether the improvement in task quality is worth the additional cost.

### Domain-specialised and fine-tuned models

A model may be adapted for a particular domain, language, format or task. A smaller specialised model can outperform a much larger general-purpose model on a narrow task.

Check what the model was trained to do, what data or methods are documented, and whether its evaluation resembles your workload. A domain label alone is not proof of domain accuracy.

### Quantized variants

Quantization stores model weights—and, depending on the method, activations or KV-cache values—using lower-precision representations to reduce memory requirements and sometimes improve serving efficiency. It is a deployment variant, not a different task category.

The trade-offs depend on the quantization method, model, runtime and hardware. Do not assume that every 4-bit or 8-bit version has identical quality or performance to the original checkpoint. Evaluate the exact quantized artifact you plan to deploy.

### A note on the word "base"

In everyday discussion, people sometimes use "base model" to mean the main model they plan to deploy. Technically, a pretrained base model and an instruction-tuned model are different variants. In the rest of this guide, "candidate model" means the exact checkpoint—base, instruct, reasoning, specialised or quantized—that you intend to evaluate.

## Match the model type to the task

Not every AI workload needs a general-purpose generative LLM.

| Your requirement | Model type to evaluate | What to validate |
|---|---|---|
| Conversational assistant | Instruction-tuned chat LLM | Instruction following, answer quality, turn handling and refusal behaviour |
| Code generation or review | Code-capable instruct model | Correctness on your languages, frameworks, repository patterns and tests |
| Document summarisation | Instruction-tuned LLM with suitable context | Coverage, factual consistency, omissions and summary length |
| Structured extraction | Instruct model plus serving-runtime support for structured output (constrained decoding), or a task-specific model | Schema validity, field-level precision and handling of missing values |
| Classification | A classifier or compact instruction model | Precision, recall, class imbalance and consistency |
| RAG answer generation | Instruction-tuned LLM plus a retrieval system | Grounded answers, citation accuracy and behaviour when evidence is missing |
| Semantic search | Embedding model | Retrieval quality on your queries and documents |
| Search result refinement | Reranker | Whether relevant passages move into the top results |
| Image-and-text understanding | Vision-language model | Accuracy on your actual image types and visual tasks |
| Speech workloads | Speech recognition, speech generation or audio-language model | Transcription quality, language coverage and end-to-end latency |

For structured extraction, constrained decoding can help enforce the output format, but valid JSON is not necessarily correct JSON: validate the extracted values, required fields and treatment of missing information separately.

A useful distinction for Retrieval-Augmented Generation (RAG): the generative LLM is only one component. An embedding model converts queries and documents into vectors for retrieval; a reranker can then score and reorder the retrieved candidates. Selecting a larger chat model will not fix poor retrieval. vLLM supports both generative models and pooling models used for tasks such as embeddings and scoring; check the supported-models documentation for the exact model, task and vLLM release rather than assuming every embedding or reranking checkpoint is supported.

## Shortlist model families, then inspect the exact checkpoint

Families such as Llama, Qwen, Gemma and Mistral provide multiple model sizes and variants. Treat the family name as a way to discover candidates, not as a recommendation by itself.

Within one family, checkpoints can differ in:

- Parameter count and architecture.
- Base, instruct, reasoning or task-specific training.
- Supported languages and modalities.
- Context length and tokenizer.
- Weight format and quantization.
- License and usage restrictions.
- Supported inference runtimes and hardware.

Inspect the exact model repository and model card. Look for the intended use, limitations, evaluation details, training or fine-tuning information, license, and the declared base model where applicable.

Do not assume that all checkpoints from one family share the same license or usage conditions. Read the license attached to the exact artifact you plan to use, including any additional acceptable-use policy or terms referenced by the publisher. Public download access is not the same as permission for every commercial use.

## Choose model size against quality and deployment constraints

Parameter count is a useful first filter, but it is not a quality score.

A larger model may perform better on some tasks, but size alone does not tell you whether it will be more accurate on your data. Architecture, training data, post-training, tokenizer, quantization and task fit all matter.

Use model size to build an initial shortlist:

- Start with smaller candidates when the task is narrow, latency-sensitive or high-volume.
- Include a medium-sized candidate when the task needs broader language or reasoning capability.
- Test a larger candidate when the smaller models fail important quality requirements and the infrastructure can support it.

Then calculate whether the exact checkpoint can be served on your target hardware. Consider more than the download size:

- Weight memory at the selected precision or quantization.
- KV cache memory for the context lengths and concurrent requests.
- Runtime allocations and temporary execution buffers.
- GPU memory available after other processes and system reservations.
- Whether multiple GPUs or distributed serving are required.

A model that loads successfully may still be unsuitable if it leaves too little memory for the intended context length or concurrency. We will cover the memory calculation separately; for model selection, the key point is to treat hardware fit as a constraint to verify, not something to infer from the parameter count alone.

## Treat context length as a workload requirement

A model's advertised context length is not a reason to choose it by default.

Ask how much input your application really needs. A short customer query, a few retrieved passages and a document containing hundreds of pages are very different workloads.

Validate:

1. The model's documented context limit.
2. Whether the model configuration (including any required RoPE-scaling settings) supports the intended length, and whether the serving runtime is configured for it. In vLLM, check `--max-model-len` and confirm that enough KV-cache memory is available for the target workload.
3. The quality of answers when relevant information appears near the beginning, middle and end of long inputs.
4. The latency and memory impact at your target prompt lengths.
5. Whether retrieval and smaller, relevant chunks would work better than sending the entire document.

Long context can be useful, but it does not guarantee that the model will attend equally well to every part of a long prompt. Test the actual information-retrieval behaviour you need.

## Do not select from benchmark rankings alone

Public benchmarks are useful for discovering candidates and understanding broad capabilities. They are not a substitute for testing your application.

A benchmark score is meaningful only in the context of its task, dataset, prompt format, evaluation method and model version. Two scores are not necessarily comparable if the evaluation setup differs.

Common mistakes include:

- Choosing a model because it leads a general leaderboard, even though your workload is specialised.
- Comparing results produced with different prompts, few-shot examples or decoding settings.
- Ignoring language, domain or input-format differences between the benchmark and production.
- Treating a single aggregate score as proof of reliability.
- Overlooking benchmark contamination or data overlap.
- Assuming a model card's reported score will reproduce in your environment.

Use benchmarks to reduce the candidate list. Use your own evaluation set to make the decision.

## Build a small evaluation set from real work

This is the most important step in the selection process.

Collect representative examples from the application. Include normal requests, difficult cases, ambiguous inputs and examples where the correct response is to say that the available information is insufficient.

For an internal engineering assistant, for example, your evaluation set might include:

- Questions whose answers are stated clearly in documentation.
- Questions requiring information from more than one document.
- Questions containing product names, version numbers and error messages.
- Questions for which the documentation contains no answer.
- Questions where a plausible but unsupported answer would be harmful.

Define what a good result means before running the models. Depending on the task, measure:

| Dimension | Example evaluation |
|---|---|
| Correctness | Is the answer factually correct against a reference answer? |
| Grounding | Are claims supported by the supplied documents? |
| Completeness | Did it include all required fields or important points? |
| Instruction following | Did it obey the requested format and constraints? |
| Consistency | Does it produce acceptable results across repeated or varied inputs? |
| Safety | Does it avoid disallowed or unsupported responses? |
| Latency | How long until the first token and until the response is complete? |
| Throughput | How many requests or output tokens can it serve under the target load? |
| Resource use | What GPU memory and compute does the workload consume? |

Use the same test cases, prompt and serving conditions for each candidate. Explicitly set and record the generation parameters you intend to compare—do not rely on checkpoint defaults, which a serving runtime may load from `generation_config.json` (for example, when vLLM is configured with `--generation-config auto`). Record the exact model ID and revision, quantization, runtime version, hardware, and evaluation configuration. Otherwise, the comparison will be difficult to reproduce.

For tasks where automated scoring is insufficient, have a reviewer compare outputs using a consistent rubric. Do not rely on a single subjective impression from a few prompts.

## A practical model-selection workflow

You can reduce the process to seven steps:

1. **Define the workload.** Document task, users, language, inputs, outputs, quality requirements and expected traffic.
2. **Choose the model category.** Decide whether you need a chat LLM, code model, reasoning model, embedding model, reranker or multimodal model.
3. **Create a shortlist.** Select a small number of candidates with different sizes or training approaches.
4. **Check repository and license.** Inspect the model card, exact checkpoint, license, limitations, architecture and supported formats.
5. **Check runtime compatibility.** Verify that your inference engine supports the architecture and features you need. For vLLM, consult its supported-model documentation for the exact release you plan to deploy.
6. **Run the same evaluation.** Compare task quality, latency, throughput, memory use and operational behaviour on representative inputs.
7. **Choose the smallest candidate that meets the requirements.** Keep a larger fallback only when the measured quality gain justifies its additional cost and complexity.

For vLLM deployments, do not stop after checking whether the architecture appears in a support list. Confirm the model's required features, quantization format, multimodal support if applicable, and compatibility with your selected vLLM version. Where possible, run a real load and inference test using the exact model revision and serving configuration.

## Example: selecting a model for an internal knowledge assistant

Imagine a company wants an assistant that answers employee questions using internal engineering documentation.

The initial requirements are:

- English-language questions, with product terminology and version-specific details.
- Answers must be grounded in internal documents and include source references.
- The system should say when the documents do not contain the answer.
- It must run in the company's private environment.
- It needs to serve multiple employees concurrently.

A sensible selection process would look like this:

**First, choose the architecture of the solution.** This is a RAG workload, so the system needs a retrieval component and a generative chat model. Evaluate embedding and reranking separately from the LLM.

**Second, shortlist instruction-tuned models.** Start with several candidates that can follow instructions and produce grounded answers. Include different model sizes rather than selecting only the largest available checkpoint.

**Third, check the exact repositories.** Verify model cards, licenses, context limits, tokenizer, model architecture, quantization options and vLLM compatibility.

**Fourth, build a test set.** Use real questions from employees, including version-specific questions, multi-document questions and questions with no answer in the source material.

**Finally, compare the complete system.** Measure answer correctness, citation support, unsupported-answer rate, retrieval quality, latency, throughput and GPU memory at expected concurrency.

The winner is not necessarily the model with the highest general benchmark score. It is the candidate that meets the required answer quality and operational targets in this specific system.

## A decision matrix to take into your project

Use this as a starting point when reviewing candidate models:

| Decision area | Must-have requirement | Evidence to collect |
|---|---|---|
| Task fit | Model variant matches the workload | Model card, task evaluation and sample outputs |
| Quality | Meets the application's accuracy threshold | Results on your own evaluation set |
| Language and domain | Handles required languages and terminology | Representative domain-specific tests |
| Context | Supports the real input length | Long-input tests and runtime configuration |
| License | Permitted for the intended use | Exact checkpoint license and referenced terms |
| Runtime | Works with the selected serving engine | Compatibility documentation and a successful load/inference test |
| Hardware | Fits the target GPU configuration | Measured memory use under realistic workload |
| Performance | Meets latency and throughput targets | Load-test results at expected concurrency |
| Operations | Can be versioned, monitored and reproduced | Pinned revision, deployment configuration and evaluation record |

A model should not be marked production-ready simply because it passed a basic prompt test. Selection is complete only when the model and its serving configuration have been evaluated against the workload.

## Common model-selection mistakes

- **Choosing by parameter count:** More parameters do not guarantee better results for your task.
- **Choosing by leaderboard position:** General benchmarks may not represent your domain or users.
- **Using a base checkpoint for a chat workflow without testing:** Pretrained and instruction-tuned models are not interchangeable.
- **Ignoring the license:** A public repository is not automatically approved for commercial deployment.
- **Treating context length as a quality metric:** A larger context window does not guarantee better use of the information inside it.
- **Testing only one or two prompts:** A small, curated test can hide important failure cases.
- **Ignoring serving performance:** A model can be accurate but too slow or expensive at the required concurrency.
- **Changing several variables at once:** If model, quantization, prompt and runtime all change together, you cannot tell what caused the result.

## Final takeaway

Selecting an LLM is a process of narrowing candidates and validating them against real requirements.

Start with the task. Choose the appropriate model type. Inspect the exact checkpoint and its license. Check context, runtime and hardware constraints. Then compare candidates using the same representative evaluation set and realistic serving conditions.

The right model is the one that meets your quality target within your operational constraints—not simply the one with the largest parameter count or the highest public benchmark score.

## Further reading

- [Hugging Face: Chat basics and chat models](https://huggingface.co/docs/transformers/en/conversations)
- [Hugging Face Hub: Model Cards](https://huggingface.co/docs/hub/model-cards)
- [Hugging Face Hub: Model release checklist](https://huggingface.co/docs/hub/en/model-release-checklist)
- [vLLM: Supported models](https://docs.vllm.ai/en/stable/models/supported_models/)
- [vLLM: Parallelism and scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
- [vLLM: Reasoning outputs](https://docs.vllm.ai/en/stable/features/reasoning_outputs/)
- [vLLM: Structured outputs](https://docs.vllm.ai/en/stable/features/structured_outputs/)
- [EleutherAI: LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

## Tested on

This is a model-selection guide, not a comparative benchmark report. No model was loaded or benchmarked for this post. The examples describe a selection methodology; they do not claim that a particular model family or checkpoint is best. Before publishing any model-specific recommendation, validate its current model card, license, runtime support and measured performance.
