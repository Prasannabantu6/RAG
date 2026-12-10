import wikipedia    # pip install wikipedia
from langchain_community.document_loaders import WikipediaLoader

wikipedia.set_user_agent("RAG-Demo/1.0 (v.bharath39@gmail.com)")

loader = WikipediaLoader(query="LangChain", load_max_docs=2)
docs = loader.load()

print(f"Found {len(docs)} article(s)")