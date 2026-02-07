import time
import platform
import psutil
from langchain_google_genai import ChatGoogleGenerativeAI

# Set your OpenAI API key directly here instead of relying on the environment.
# Replace the placeholder string with your actual API key.
GOOGLE_API_KEY = "AIzaSyAZKLO5TClC6eb7c02wLYDdAos51Z7jhTA"

def get_system_info():
    return {
        "OS": platform.system(),
        "Processor": platform.processor(),
        "RAM": f"{round(psutil.virtual_memory().total / (1024**3), 2)} GB"
    }

def run_google_benchmark(model_name, prompt, api_key, filename="stats_google.rpt"):
    sys_info = get_system_info()
    
    # Initialize the LangChain ChatOpenAI object
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0, api_key=api_key)

    print(f"--- Benchmarking Google Model: {model_name} ---")
    
    start_time = time.perf_counter()
    response = llm.invoke(prompt)
    end_time = time.perf_counter()

    duration = end_time - start_time
    # Gemini doesn't always return token counts in the same way as OpenAI's callback
    # We estimate based on word count (1 word ≈ 1.33 tokens)
    word_count = len(response.content.split())
    est_tokens = int(word_count * 1.33)
    tps = est_tokens / duration

    report_content = f"""
============================================================
GOOGLE GEMINI BENCHMARK REPORT - {time.strftime("%Y-%m-%d %H:%M:%S")}
============================================================
SYSTEM CONTEXT:
  OS: {sys_info['OS']} | Processor: {sys_info['Processor']} | RAM: {sys_info['RAM']}

MODEL INFO:
  Model: {model_name}
  Prompt: "{prompt[:80]}..."

PERFORMANCE METRICS:
  Total Latency:       {duration:.3f} s
  Estimated Tokens:    {est_tokens}
  Estimated Rate:      {tps:.2f} tokens/s
============================================================
\n"""

    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(response.content)

if __name__ == "__main__":
    # Test with GPT-4o or GPT-3.5-Turbo
    test_prompt = "Compare C++ and Python for high-frequency trading systems."
    run_google_benchmark("gemini-2.5-flash", test_prompt, GOOGLE_API_KEY)
