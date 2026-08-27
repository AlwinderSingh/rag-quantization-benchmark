import time
import json
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from retrieval import HybridRetriever

def EvaluateModel(model_id="Qwen/Qwen2.5-0.5B-Instruct", dataset_path="eval_dataset.json"):
    print(f"Loading model on CPU: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map="cpu"
    )

    with open(dataset_path, "r") as f:
        data = json.load(f)

    docs = [item["context"] for item in data]
    retriever = HybridRetriever()
    retriever.index_documents(docs)

    results = []
    print("Running evaluation loop...")
    for item in data:
        query = item["query"]
        retrieved_chunks = retriever.rrf_search(query, top_k=5)
        context_str = "\n".join(retrieved_chunks)

        prompt = f"Answer strictly based on context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt")

        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=60)
        end_time = time.perf_counter()

        gen_tokens = len(outputs[0]) - len(inputs["input_ids"][0])
        total_time = end_time - start_time
        tokens_per_sec = gen_tokens / total_time if total_time > 0 else 0

        output_text = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        results.append({
            "query": query,
            "tokens_per_sec": tokens_per_sec,
            "output": output_text
        })

    df = pd.DataFrame(results)
    print("\n--- Benchmark Execution Successful ---")
    print(f"Average Generation Throughput: {df['tokens_per_sec'].mean():.2f} tokens/sec")
    return df

if __name__ == "__main__":
    EvaluateModel()
