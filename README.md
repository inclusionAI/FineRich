# FineRich: Towards Holistic Fine-grained Text-rich Image Understanding via Versatile HTML-based Synthesis

**Beibei Zhang¹², Zongyi Li¹\*, Jun Lan¹\*, Zhiheng Li³, Huijia Zhu¹, Weiqiang Wang¹**  
¹ Ant Group · ² Nanjing University · ³ Institute of Automation, Chinese Academy of Sciences  
\*Corresponding authors.

<p>
  <a href="https://arxiv.org/html/2612.11339v1"><img src="https://img.shields.io/badge/arXiv-2612.11339-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="FineRich paper on arXiv"></a>
  <a href="https://huggingface.co/datasets/inclusionAI/finerich"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Dataset"></a>
  <a href="https://huggingface.co/inclusionAI/finerich_4B"><img src="https://img.shields.io/badge/Hugging%20Face-FineRich--4B-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face FineRich-4B"></a>
  <a href="https://huggingface.co/inclusionAI/finerich_8B"><img src="https://img.shields.io/badge/Hugging%20Face-FineRich--8B-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face FineRich-8B"></a>
  <a href="https://huggingface.co/inclusionAI/finerich_27B"><img src="https://img.shields.io/badge/Hugging%20Face-FineRich--27B-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face FineRich-27B"></a>
</p>

<p align="center">
  <img src="assets/overview.png" alt="FRBench overview" width="100%">
</p>


In this project, we introduce FRBench, a holistic benchmark that systematically covers all 90 combinations of six image types, three granularity levels, and five task domains, enabling a thorough evaluation for fine-grained text-rich image understanding (TIU).
We also propose FineRich, a novel model for fine-grained TIU trained via prefix-guided region-to-image OPSD and multi-task GRPO.
Experiments show that FineRich achieves leading performance on FRBench while improving performance on other fine-grained TIU and general OCR benchmarks.

## 📢 News
- The [FineRich paper](https://arxiv.org/html/2612.11339v1) is available on arXiv.
- Evaluation benchmark and code: [FRBench](https://huggingface.co/datasets/inclusionAI/finerich) · [Evaluation Code](https://github.com/inclusionAI/FineRich)


## 📊 Results

<p align="center">
  <img src="assets/results.png" alt="Model evaluation results on FRBench" width="100%">
</p>

## 🚀 Quick start

Create a Conda environment with **Python 3.11** and install the dependencies:

```bash
conda create -n frbench python=3.11 -y
conda activate frbench
pip install -r requirements.txt
```

For tables predicted to be in LaTeX format, the [latexml](https://math.nist.gov/~BMiller/LaTeXML/) tool will be used to convert LaTeX to HTML before evaluation. The evaluation code will automatically perform format conversion, and users need to preinstall [latexml](https://math.nist.gov/~BMiller/LaTeXML/).

Save predictions as a JSON dictionary mapping each ground-truth sample ID to its **original model response**:

```json
{
  "sample_id": "your_response"
}
```

Use the IDs from the same ground-truth release as your predictions. Each task row has its own ID. Grounding responses use `<box>x0, y0, x1, y1</box>` with coordinates normalized to 0–1000; repeat the tag for multiple regions.

Run:

```bash
python eval.py \
  --prediction /path/to/predictions.json \
  --gt /path/to/data/test.parquet \
  --save_dir /path/to/save/evaluation_metric
```

`--save_dir` is an output directory. Only `metrics.json` is saved, reporting the overall performance as well as the performance across task_types, image_types, granularity_levels, and their combinations.

## 🙏 Acknowledgements

We thank [OmniDocBench](https://github.com/opendatalab/OmniDocBench) and [OCRBench v2](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2) for their open-source evaluation code. Our parsing evaluator builds on OmniDocBench's document preprocessing, matching, and evaluation utilities, and follows OCRBench v2's chart dictionary representation and evaluation convention.

## 📖 Citation

If you use FRBench, please cite:

```bibtex
@misc{zhang2026finerich,
  title={FineRich: Towards Holistic Fine-grained Text-rich Image Understanding via Versatile HTML-based Synthesis},
  author={Beibei Zhang and Zongyi Li and Jun Lan and Zhiheng Li and Huijia Zhu and Weiqiang Wang},
  year={2026},
  eprint={2612.11339},
  archivePrefix={arXiv},
  url={https://arxiv.org/html/2612.11339v1}
}
```
