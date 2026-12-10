import arxiv    # pip install arxiv==1.4.8
from langchain_community.document_loaders import ArxivLoader
import pymupdf  # pip install pymupdf

arxiv.Client.query_url_format = "https://export.arxiv.org/api/query?{}"

# Load papers by Arxiv ID or search query
loader = ArxivLoader(
    query="1706.03762",  # "Attention is All You Need"
    load_max_docs=2
)

docs = loader.load()

# Access paper content and metadata
print(f"Title: {docs[0].metadata['Title']}")
print(f"Authors: {docs[0].metadata['Authors']}")
print(f"Published: {docs[0].metadata['Published']}")

print(f"\nAbstract: {docs[0].page_content[:300]}")