# AMD AI Project — Inference & Development on AMD Instinct GPUs

A research and development project for deploying AI models on AMD Instinct MI300X GPUs using PyTorch, vLLM, and the ROCm software stack.

## 🎯 Objectives

- **Model Inference**: Deploy and benchmark LLMs on AMD Instinct MI300X using vLLM and SGLang
- **Fine-tuning**: Explore QLoRA and full fine-tuning workflows on AMD hardware
- **Performance Benchmarking**: Compare AMD MI300X vs NVIDIA H100 for inference throughput and latency
- **Open Source Contribution**: Share optimizations and benchmarks for the AMD developer community

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **GPU** | AMD Instinct MI300X (192GB HBM3) |
| **Framework** | PyTorch 2.x + ROCm 6.x |
| **Inference** | vLLM, SGLang |
| **Models** | LLaMA 3, Mistral, DeepSeek, Qwen |
| **Cloud** | AMD Developer Cloud |

## 📊 Benchmarks

Benchmarking results for various models on MI300X:

| Model | Parameters | Throughput (tok/s) | Latency (ms/tok) |
|-------|-----------|-------------------|------------------|
| *Coming soon* | | | |

## 🚀 Getting Started

### Prerequisites
- AMD Instinct MI300X GPU access (AMD Developer Cloud)
- ROCm 6.x installed
- Python 3.10+

### Installation
```bash
pip install vllm sglang torch --index-url https://download.pytorch.org/whl/rocm6.2
```

### Run Inference
```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Meta-Llama-3-8B-Instruct")
params = SamplingParams(temperature=0.7, max_tokens=512)
outputs = llm.generate(["Hello, how are you?"], params)
print(outputs[0].outputs[0].text)
```

## 📁 Project Structure

```
amd-ai-project/
├── README.md
├── benchmarks/        # Performance benchmarks
├── configs/           # Model configs and launch scripts
├── scripts/           # Inference and fine-tuning scripts
└── notebooks/         # Jupyter notebooks for exploration
```

## 🤝 Contributing

This project is part of the AMD AI Developer Program. Contributions welcome!

## 📄 License

MIT License

---

Built with ❤️ on AMD Instinct GPUs
