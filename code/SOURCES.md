# Source records
- Llama 3.1 model card and license: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
- Qwen 2.5 7B: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- SmolLM3 model card: https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- TyDiQA-GoldP protocol and download: https://github.com/google-research-datasets/tydiqa and https://github.com/google-research-datasets/tydiqa/tree/master/gold_passage_baseline
- XQuAD evaluation: https://github.com/google-deepmind/xquad
- SQuAD 1.1 evaluator: https://github.com/allenai/bi-att-flow/blob/master/squad/evaluate-v1.1.py
- Illustrative published rates as inspected Dec 6, 2026: https://developers.openai.com/api/docs/pricing (GPT-4.1 mini standard $0.40/$1.60 per million, GPT-6.1 Sol standard $1/$5 per million); these are scenario rates only, not current charges for these local models. Verify before publication.

- TyDiQA secondary_task Parquet alternative (pinned Google Research dataset revision): https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/da78f23f9119363459acbaf46bf89426ff26c259/secondary_task . Train -> calibration; validation -> test. Byte hashes are recorded; JSON and Parquet byte hashes are not interchangeable.
