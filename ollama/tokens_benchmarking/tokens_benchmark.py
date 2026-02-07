import ollama
import time
import platform
import psutil

def get_system_info():
    """Captures basic hardware info for the report context."""
    return {
        "OS": platform.system(),
        "Processor": platform.processor(),
        "RAM": f"{round(psutil.virtual_memory().total / (1024**3), 2)} GB"
    }

def run_benchmark_to_file(model_name, prompt, filename="stats.rpt"):
    # Hardware Context
    sys_info = get_system_info()
    
    # Run the model
    print(f"Running benchmark for {model_name}...")
    start_wall = time.perf_counter()
    response = ollama.generate(model=model_name, prompt=prompt, stream=False)
    end_wall = time.perf_counter()

    # Extract metrics
    load_dur = response.get('load_duration', 0) / 1e9
    p_eval_count = response.get('prompt_eval_count', 0)
    p_eval_dur = response.get('prompt_eval_duration', 1) / 1e9
    eval_count = response.get('eval_count', 0)
    eval_dur = response.get('eval_duration', 1) / 1e9
    response_text = response['response']
    
    prompt_tps = p_eval_count / p_eval_dur
    gen_tps = eval_count / eval_dur
    total_time = end_wall - start_wall

    # Format the Report String
    report_content = f"""
============================================================
BENCHMARK REPORT - {time.strftime("%Y-%m-%d %H:%M:%S")}
============================================================
SYSTEM CONTEXT:
  OS: {sys_info['OS']}
  CPU: {sys_info['Processor']}
  RAM: {sys_info['RAM']}

MODEL INFO:
  Model: {model_name}
  Prompt: "{prompt[:50]}..."

PERFORMANCE METRICS:
  Model Load Time:     {load_dur:.3f} s
  Prompt Eval Rate:    {prompt_tps:.2f} tokens/s ({p_eval_count} tokens)
  Generation Rate:     {gen_tps:.2f} tokens/s ({eval_count} tokens)
  Total Wall Time:     {total_time:.3f} s
============================================================
\n"""

    # Print to Console
    print(response_text)

    # Write to File (Appends to existing file)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print(f"Results successfully saved to {filename}")

if __name__ == "__main__":
    # You can change the model to Llama-3 or any HF model you've pulled
    my_prompt = "Compare C++ and Python for high-frequency trading systems."
    run_benchmark_to_file("llama3.1", my_prompt)
