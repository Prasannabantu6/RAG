from langchain_ollama import OllamaEmbeddings   # python -m pip install langchain-ollama

ollama_embeddings = OllamaEmbeddings(
    model="qwen3-embedding:4b",     # run this in powershell(2.5GB in total): 'ollama pull qwen3-embedding:4b'
    base_url="http://localhost:11434"
)

vector = ollama_embeddings.embed_query(
    "Local embeddings, no API cost"
)

print(f"Dimensions: {len(vector)}")  # 2560 for qwen3-embedding:4b