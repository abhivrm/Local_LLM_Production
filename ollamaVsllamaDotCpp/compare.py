import time
import requests
import json
import csv

import pandas as pd
import matplotlib.pyplot as plt

# --- Configuration ---
OLLAMA_API = "http://localhost:11434/v1/chat/completions"
LLAMA_CPP_API = "http://localhost:8080/v1/chat/completions"
MODEL = "llama3.1" 
NEEDLE = "The secret code for the server room is 'LAVENDER-R&D-2026'."
QUESTION = "What is the secret code for the server room?"
OUTPUT_FILE = "llm_benchmark_results.csv"

def generate_benchmark_plots(csv_file):
    # Load data
    df = pd.read_csv(csv_file)
    
    # Set up the figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    plt.style.use('seaborn-v0_8-muted') # Clean R&D aesthetic

    # Plot 1: TTFT (Latency) - Lower is better
    for engine in df['Engine'].unique():
        subset = df[df['Engine'] == engine]
        ax1.plot(subset['Context_Size'], subset['TTFT_sec'], marker='o', label=engine, linewidth=2)
    
    ax1.set_title('Prompt Processing Latency (TTFT)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Context Size (Tokens)', fontsize=12)
    ax1.set_ylabel('Time to First Token (Seconds)', fontsize=12)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)

    # Plot 2: TPS (Throughput) - Higher is better
    for engine in df['Engine'].unique():
        subset = df[df['Engine'] == engine]
        ax2.plot(subset['Context_Size'], subset['TPS'], marker='s', label=engine, linewidth=2)
    
    ax2.set_title('Inference Throughput (TPS)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Context Size (Tokens)', fontsize=12)
    ax2.set_ylabel('Tokens Per Second', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plot_path = "benchmark_comparison.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Visualization saved to {plot_path}")

# Test across different context lengths
CONTEXT_SIZES = [2000, 4000, 8000, 16000] 

def generate_haystack(approx_tokens):
    base_text = "As an R&D engineer, performance profiling is essential for system optimization. "
    word_count = int(approx_tokens * 0.75)
    haystack_list = (base_text.split() * (word_count // len(base_text.split()) + 1))[:word_count]
    midpoint = len(haystack_list) // 2
    haystack_list.insert(midpoint, NEEDLE)
    return " ".join(haystack_list)

def benchmark_engine(url, name, context_size, prompt):
    print(f"Testing {name} at {context_size} tokens...")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True 
    }
    
    start_time = time.perf_counter()
    ttft = None
    total_tokens = 0
    full_text = ""

    try:
        # We use a longer timeout for the large prefill on llama.cpp
        response = requests.post(url, json=payload, stream=True, timeout=300)
        
        for line in response.iter_lines():
            if not line:
                continue
            
            line_str = line.decode('utf-8')
            if line_str.startswith("data: "):
                data_content = line_str[6:].strip() # Remove "data: "
                
                if data_content == "[DONE]":
                    break
                
                try:
                    chunk = json.loads(data_content)
                    delta = chunk['choices'][0].get('delta', {})
                    content = delta.get('content')

                    # THE FIX: Only append if content is a valid string
                    if content:
                        if ttft is None:
                            ttft = time.perf_counter() - start_time
                        full_text += content
                        total_tokens += 1
                except json.JSONDecodeError:
                    continue
                
        total_duration = time.perf_counter() - start_time
        tps = total_tokens / (total_duration - ttft) if ttft and total_tokens > 0 else 0
        success = 1 if "LAVENDER" in full_text.upper() else 0
        
        return {
            "Engine": name,
            "Context_Size": context_size,
            "TTFT_sec": round(ttft, 4) if ttft else 0,
            "TPS": round(tps, 2),
            "Success": success
        }
    except Exception as e:
        print(f"!! Error testing {name}: {e}")
        return None

# --- Main Execution ---
all_results = []
for size in CONTEXT_SIZES:
    prompt_text = generate_haystack(size)
    full_prompt = f"Context:\n{prompt_text}\n\nQuestion: {QUESTION}"
    
    # Run Ollama
    res_ollama = benchmark_engine(OLLAMA_API, "Ollama", size, full_prompt)
    if res_ollama: all_results.append(res_ollama)
    
    # Run llama.cpp
    res_llama_cpp = benchmark_engine(LLAMA_CPP_API, "llama.cpp", size, full_prompt)
    if res_llama_cpp: all_results.append(res_llama_cpp)

# --- Save to CSV ---
if all_results:
    keys = all_results[0].keys()
    with open(OUTPUT_FILE, 'w', newline='') as f:
        dict_writer = csv.DictWriter(f, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(all_results)
    print(f"\nBenchmarking complete! Results saved to {OUTPUT_FILE}")
    
    # Generate and save plots
    generate_benchmark_plots(OUTPUT_FILE)
else:
    print("No results to save.")