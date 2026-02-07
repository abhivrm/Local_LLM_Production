To run compare.py.

1. Run Ollama localhost
Ollama usually runs as a background daemon.
To ensure it's running: Open the Ollama app or run "ollama serve" in a terminal.
By default, Ollama runs on port 11434.
you can verify the exact port and its status using a few standard terminal commands.
    1.1. Find the Active Port
    To see exactly which port the ollama process is listening on, run:
    Bash
        lsof -iTCP -sTCP:LISTEN -P | grep ollama
    Result: You will likely see *:11434 or 127.0.0.1:11434.
    1.2. Quick Heartbeat Check
    A faster way to confirm it’s responding is a simple curl:
    Bash
        curl http://localhost:11434
    Response: If it's running, it will return: "Ollama is running".

To prepare the model: Ensure you have the model pulled.
    Bash
    ollama pull llama3.1

2. Run llama.cpp localhost
You will use the llama-server binary. This provides an OpenAI-compatible API on port 8080.
    # -m: path to model | -c: context size | -ngl: offload layers to GPU (99 = all)
    # --port: default is 8080
    cd llamaDotcpp
    llama-server -m models/llama-3.1-8B.gguf --port 8080 -c 16384 -ngl 99

3. python compare.py