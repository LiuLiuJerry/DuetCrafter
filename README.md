<h1 align="center"><img src="src/duetcrafter-mark.svg" width="36" height="36" align="top" alt=""> DuetCrafter</h1>

<h2 align="center"><strong>Agentic Hybrid 3D Modeling with Geometric Tools for High-Fidelity Mesh Generation</strong></h2>

<p align="center">
  Jiarui Liu · Weiyu Li · Xiao Chen · Zihao Wang · Jiazheng Liu · Ping Tan<sup>†</sup><br>
  <em>† Corresponding author</em>
</p>

<p align="center">
  <a href="https://liuliujerry.github.io/DuetCrafter-project/">Project Page</a> ·
  <a href="https://liuliujerry.github.io/DuetCrafter-project/assets/papers/Duetcrafter_arxiv_camera_ready.pdf">Paper</a> ·
  <a href="https://youtu.be/HslldzJWxtU">Video</a>
</p>

![DuetCrafter overview showing assembly from a reference image and examples of the generated 3D assets](src/teaser.png)

DuetCrafter turns a single reference image into a high-fidelity 3D mesh with explicit parts. An agent uses native 3D generation for intricate free-form geometry and procedural modeling for regular structures. The assembled parts remain available for local editing and rigging.

## Update

> [!NOTE]
> In our paper, we showed that DuetCrafter substantially improved the 3D modeling capabilities of our base model, **GPT-6.1 Sol**.
>
> We now also support **GPT-6.3 Astra** with a [pipeline](configs/lightweight.yaml) tailored to its strengths in 3D modeling. With GPT-6.3 as its base model, DuetCrafter produces more elaborate 3D models than either the original GPT-6.1-based version or GPT-6.3 on its own.

![Astra 6.3 direct Blender modeling compared with DuetCrafter: reference images, RGB renders and clay renders for Jinchai and Character 10](src/astra63-comparison.png)

## Method

![DuetCrafter pipeline showing multi-view part planning, neural and procedural modeling, and geometric assembly](src/method.png)

1. **Whole-to-part planning.** Shared views of the full object guide multi-view part completion and keep independently generated parts spatially consistent.
2. **Hybrid part modeling.** The agent chooses native 3D generation or procedural modeling for each part.
3. **Geometry-aware assembly.** The agent uses rendered feedback to assemble the parts. Contact-region alignment estimates rigid placements, and as-rigid-as-possible (ARAP) deformation adjusts local surface mismatches and interpenetration.

## Installation

This setup has been tested on an NVIDIA GeForce RTX 5090 with CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate duetcrafter
TORCH_CUDA_ARCH_LIST=12.0 bash scripts/install_cuda.sh
python -m pip install --no-build-isolation -e .
curl -fL https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz | tar -xJf - -C "$CONDA_PREFIX"
ln -s "$CONDA_PREFIX/blender-4.2.3-linux-x64/blender" "$CONDA_PREFIX/bin/blender"
```

## Checkpoints

We fine-tuned the original Step1X-3D into a multi-view model and then distilled it for geometry generation. The implementation can be found in `src/duetcrafter/backends/step1x_pipeline.py`.

Download and configure the [geometry checkpoints](https://huggingface.co/JerryJerryLiu/Duetcrafter) and third-party weights:

```bash
python scripts/download.py
```

## Generate from a reference image

### Choose a pipeline

Choose the appropriate pipeline based on task complexity and model capabilities.

| Object or base model | Recommended mode | Why |
| --- | --- | --- |
| Simple objects or GPT-6.3 Astra (`gpt-6.3-astra`) | [`lightweight`](#try-lightweight-with-gpt-63-astra) | The agent builds and refines the whole scene in one Python script. Resident models and cached meshes speed up iteration. |
| Complex objects or GPT-6.1 Sol (`gpt-6.1-sol`) | [`classic`](#try-classic-with-gpt-61-sol) | The agent places parts in dependency order and checks each fit. This helps with layered clothing, held objects and other precise connections. |

Use `--pipeline classic` or `--pipeline lightweight` on `duetcrafter new` to select the mode explicitly.

With `pipeline: auto` or no pipeline specified, GPT-6.3 models default to `lightweight`. Earlier, unknown or unspecified models default to `classic`. Configure the actual model in your agent host and pass its name with `--agent-model`.

### Try Lightweight with GPT-6.3 Astra

```bash
duetcrafter new --run runs/train_script --image examples/reference_images/train.png \
  --agent-model gpt-6.3-astra --config-dir configs --config configs/lightweight.yaml
duetcrafter session runs/train_script
```

Keep the session open for image generation, neural modeling, ARAP and refinement. If the two models need separate GPUs, specify `--gpu` and `--texture-gpu` on `session`.

### Try Classic with GPT-6.1 Sol

Classic is the implementation used in the paper.

```bash
duetcrafter new --run runs/jinchai --image examples/reference_images/jinchai_variant.png \
  --agent-model gpt-6.1-sol --config-dir configs --config configs/classic.yaml
duetcrafter mcp runs/jinchai
```

Connect a vision-capable agent and an image-generation tool to the stdio MCP server.

## Edit a part

Edit a completed Classic result by specifying `part_id` and `instruction` in `edit.json`. Other parts retain their geometry and placement.

```bash
# Create a new edit run from the completed result.
duetcrafter edit runs/jinchai --run runs/jinchai_edited --spec edit.json --config-dir configs

# Start the MCP server for your agent to regenerate and fit the selected part.
duetcrafter mcp runs/jinchai_edited
```

## Qualitative Comparisons

### Agentic 3D modeling

The following agentic modeling comparison uses Astra 6.2 as the base model.

![Qualitative comparison of DuetCrafter with agentic 3D modeling methods using Astra 6.2 as the base model](src/agentic-comparison.png)

### Part-based 3D generation

![Qualitative comparison of DuetCrafter with part-based 3D generation methods on the same reference images](src/part-generation-comparison.png)

## Acknowledgments

DuetCrafter adapts code from [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) for neural geometry generation and uses [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM), as implemented in [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), for accelerated volume decoding. We used the [SMD](https://github.com/zjwfufu/SMD) implementation as a reference when distilling our multi-view geometry generation model. We reuse the texture generation component of [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) with its official pretrained weights. [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3) encode geometry and texture reference images, respectively. Background removal uses [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0), built on the [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) architecture; its pretrained weights retain BRIA's separate terms.

We drew on [Procedura](https://github.com/SpatiaOS/Procedura/blob/main/docs/mcp.md)'s open-source MCP session bridge when designing how DuetCrafter sends modeling tasks to the active coding agent and receives its responses.

We thank the Step1X-3D, SMD, FlashVDM, Hunyuan3D 2.1, Procedura, TRELLIS.2, DINOv2, DINOv3, BRIA, BiRefNet, Swin Transformer, PVT, and Hugging Face Diffusers teams for making their implementations available, and OpenAI and other large language model teams for developing the powerful foundation models that support our agentic workflow.

## License

Original DuetCrafter code is licensed under [Apache 2.0](LICENSE). Third-party portions retain their corresponding source-file notices and licenses; see [NOTICE](NOTICE) and [third-party license texts](THIRD_PARTY_LICENSES.md). Model weights retain their separate applicable terms.

## Citation

If you use DuetCrafter in your research, please cite our paper.

```bibtex
@misc{liu2026duetcrafter,
  title  = {{DuetCrafter}: Agentic Hybrid {3D} Modeling with Geometric Tools for High-Fidelity Mesh Generation},
  author = {Liu, Jiarui and Li, Weiyu and Chen, Xiao and Wang, Zihao and Liu, Jiazheng and Tan, Ping},
  year   = {2026},
  url    = {https://liuliujerry.github.io/DuetCrafter-project/}
}
```
