import subprocess, csv, os, json, re
import matplotlib.pyplot as plt
import sys

# --- CONFIGURATION ---
LLAMA_BENCH = "llama-bench"
LLAMA_PPL = "llama-perplexity"
MODELS_DIR = "./models"
TEST_DATA = "wiki.test.raw"
OUTPUT_CSV = "m4_llm_benchmark_report.csv"
OUTPUT_CHART = "benchmark_comparison.png"

MODELS = [
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"
]

def prepare_test_data():
    if not os.path.exists(TEST_DATA):
        print("Downloading Wikitext-2 for accuracy testing...")
        url = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
        try:
            subprocess.run(["curl", "-L", url, "-o", "wiki.zip"], check=True)
            subprocess.run(["unzip", "-o", "wiki.zip"], check=True)
            # Find the actual text file regardless of subfolder
            for root, dirs, files in os.walk("."):
                if "wiki.test.raw" in files:
                    os.rename(os.path.join(root, "wiki.test.raw"), TEST_DATA)
                    break
        except Exception as e:
            print(f"Failed to prepare test data: {e}. Perplexity will be skipped.")

def run_ppl(model_name):
    if not os.path.exists(TEST_DATA): return 0.0
    print(f"Calculating Perplexity (Accuracy) for {model_name}...")
    # Using 512 context for a faster benchmark; increase to 2048 for high precision
    #cmd = [LLAMA_PPL, "-m", os.path.join(MODELS_DIR, model_name), "-f", TEST_DATA, "-ngl", "99", "-c", "2048", "-n", "100"]
    cmd = [LLAMA_PPL, "-m", os.path.join(MODELS_DIR, model_name), "-f", TEST_DATA, "-ngl", "99", "-c", "2048", "-b", "2048", "-ub", "1024", "-t", "8", "-n", "40", "--chunks", "40", "-fa", "on"]
    
    # Use Popen to capture output in real-time
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    ppl_value = "0.0"
    for line in process.stdout:
        # Print progress lines from llama-perplexity (e.g., "[1/100]")
        if "[" in line and "]" in line:
            sys.stdout.write(f"\rProgress: {line.strip()}")
            sys.stdout.flush()
        
        # Capture final PPL score
        if "Final estimate: PPL" in line:
            ppl_value = re.search(r"Final estimate: PPL\s+=\s+([\d.]+)", line).group(1)
    
    process.wait()

    # CHECK: If process failed, print the error
    if process.returncode != 0:
        print(f"\n❌ Command failed with return code {process.returncode}. check your paths/flags.")
        return 0.0

    print(f"\n✅ Finished {model_name} | PPL: {ppl_value}")
    return float(ppl_value)

def run_ppl_with_eta(model_name):
    if not os.path.exists(TEST_DATA): return 0.0
    
    # -n 100: Process 100 chunks for a solid accuracy sample
    # -c 2048: Efficient batch size for M4 GPU
    #cmd = [LLAMA_PPL, "-m", os.path.join(MODELS_DIR, model_name), "-f", TEST_DATA, "-ngl", "99", "-c", "2048", "-b", "2048", "-ub", "1024", "-t", "8", "-n", "40", "--chunks", "40", "--flash-attrn", "on"]
    cmd = [LLAMA_PPL, "-m", os.path.join(MODELS_DIR, model_name), "-f", TEST_DATA, "-ngl", "99", "-c", "2048", "-b", "2048", "-ub", "1024", "-t", "8", "-n", "40", "--chunks", "40", "-fa", "on"]
    
    print(f"\n🚀 Evaluating Accuracy: {model_name}")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    
    ppl_value = 0.0
    start_time = None
    
    for line in process.stdout:
        # 1. Skip the tokenizer metadata that freezes the terminal
        if "tokenizer.ggml" in line or "merges arr" in line:
            continue
            
        # 2. Extract progress (e.g., "[5/100]")
        progress_match = re.search(r"\[(\d+)/(\d+)\]", line)
        if progress_match:
            current = int(progress_match.group(1))
            total = int(progress_match.group(2))
            
            if start_time is None: start_time = time.time()
            
            # Calculate ETA
            elapsed = time.time() - start_time
            if current > 0:
                seconds_per_chunk = elapsed / current
                remaining_seconds = seconds_per_chunk * (total - current)
                eta_min = int(remaining_seconds // 60)
                eta_sec = int(remaining_seconds % 60)
                
                # Render a custom progress bar
                bar_len = 20
                filled = int(bar_len * current / total)
                bar = "█" * filled + "-" * (bar_len - filled)
                sys.stdout.write(f"\r|{bar}| {current}/{total} Chunks | ETA: {eta_min}m {eta_sec}s ")
                sys.stdout.flush()

        if "Final estimate: PPL" in line:
            ppl_value = float(re.search(r"Final estimate: PPL\s+=\s+([\d.]+)", line).group(1))
            
    process.wait()
    # CHECK: If process failed, print the error
    if process.returncode != 0:
        print(f"\n❌ Command failed with return code {process.returncode}. check your paths/flags.")
        return 0.0
    print(f"\n✅ Finished {model_name} | PPL: {ppl_value}")
    return float(ppl_value)

def run_speed(model_name):
    print(f"Benchmarking speed for {model_name}...")
    # This command runs two tests: one for Prompt (512) and one for Generation (128)
    cmd = [LLAMA_BENCH, "-m", os.path.join(MODELS_DIR, model_name), "-p", "512", "-n", "128", "-ngl", "99", "-o", "json"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    try:
        data = json.loads(res.stdout)
        pp, tg = 0.0, 0.0
        for item in data:
            # Check for Prompt Processing (Read) Test: p=512, n=0
            if item.get('n_prompt') == 512 and item.get('n_gen') == 0:
                pp = item.get('avg_ts', 0.0)
            # Check for Token Generation (Write) Test: p=0, n=128
            elif item.get('n_gen') == 128 and item.get('n_prompt') == 0:
                tg = item.get('avg_ts', 0.0)
        return pp, tg
    except Exception as e:
        print(f"Error parsing speed data: {e}")
        return 0.0, 0.0

def generate_visuals(report_data):
    if not report_data: return
    labels = [d['Model_Short'] for d in report_data]
    tg_speeds = [d['Write_Speed_TPS'] for d in report_data]
    ppl_scores = [d['Perplexity_Score'] for d in report_data]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar chart for Speed (Tokens/Sec)
    color = 'tab:blue'
    ax1.set_xlabel('Model Quantization')
    ax1.set_ylabel('Generation Speed (TPS)', color=color, fontweight='bold')
    ax1.bar(labels, tg_speeds, color=color, alpha=0.6, label='Tokens/Sec')
    ax1.tick_params(axis='y', labelcolor=color)

    # Line chart for Perplexity (Lower is Better)
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Perplexity (Accuracy Score - Lower is Better)', color=color, fontweight='bold')
    ax2.plot(labels, ppl_scores, color=color, marker='o', linewidth=3, markersize=10, label='Perplexity')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f'Llama 3.1 8B Benchmark on Apple M4\n(Speed vs. Accuracy)', fontsize=14, fontweight='bold')
    fig.tight_layout()
    plt.savefig(OUTPUT_CHART)
    print(f"✅ Visual Comparison saved to: {OUTPUT_CHART}")

if __name__ == "__main__":
    prepare_test_data()
    report_data = []

    for m in MODELS:
        if not os.path.exists(os.path.join(MODELS_DIR, m)):
            print(f"Skipping {m}: File not found in {MODELS_DIR}")
            continue
            
        pp, tg = run_speed(m)
        ppl = run_ppl_with_eta(m)
        size = os.path.getsize(os.path.join(MODELS_DIR, m)) / (1024**3)
        
        report_data.append({
            "Model_Short": "Q4_K_M" if "Q4" in m else "Q8_0",
            "Size_GB": round(size, 2),
            "Read_Speed_TPS": round(pp, 2),
            "Write_Speed_TPS": round(tg, 2),
            "Perplexity_Score": ppl
        })

    if report_data:
        # Save results to CSV
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=report_data[0].keys())
            writer.writeheader()
            writer.writerows(report_data)

        generate_visuals(report_data)
        print(f"✅ Final CSV Report: {OUTPUT_CSV}")
    else:
        print("❌ No data collected. Check your model filenames and paths.")