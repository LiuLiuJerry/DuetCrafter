<h1 align="center">DuetCrafter</h1>

<h1 align="center"><strong>Agentic Hybrid 3D Modeling with Geometric Tools for High-Fidelity Mesh Generation</strong></h1>

<p align="center">
  Jiarui Liu · Weiyu Li · Xiao Chen · Zihao Wang · Jiazheng Liu · Ping Tan<sup>†</sup><br>
  <em>† Corresponding author</em>
</p>

<p align="center">
  <a href="https://liuliujerry.github.io/DuetCrafter-project/">Project Page</a> ·
  <a href="https://liuliujerry.github.io/DuetCrafter-project/assets/papers/Duetcrafter_arxiv_camera_ready.pdf">Paper</a> ·
  <a href="https://youtu.be/HslldzJWxtU">Video</a>
</p>

**The official code is coming soon.**

![DuetCrafter overview showing assembly from a reference image and examples of the generated 3D assets](src/teaser.png)

DuetCrafter turns a single reference image into a high-fidelity 3D mesh with explicit parts. An agent uses native 3D generation for intricate free-form geometry and procedural modeling for regular structures. The assembled parts remain available for local editing and rigging.

## Method

![DuetCrafter pipeline showing multi-view part planning, neural and procedural modeling, and geometric assembly](src/method.png)

1. **Whole-to-part planning.** Shared views of the full object guide multi-view part completion and keep independently generated parts spatially consistent.
2. **Hybrid part modeling.** The agent chooses native 3D generation or procedural modeling for each part.
3. **Geometry-aware assembly.** The agent uses rendered feedback to assemble the parts. Contact-region alignment estimates rigid placements, and as-rigid-as-possible (ARAP) deformation adjusts local surface mismatches and interpenetration.

## Qualitative Comparisons

Each color identifies a part. White faces with colored wireframes denote DuetCrafter's procedural components.

### Agentic 3D modeling

![Qualitative comparison of DuetCrafter with agentic 3D modeling methods on the same reference images](src/agentic-comparison.png)

### Part-based 3D generation

![Qualitative comparison of DuetCrafter with part-based 3D generation methods on the same reference images](src/part-generation-comparison.png)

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
