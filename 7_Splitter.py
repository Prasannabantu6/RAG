from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Load PDF with page-level splitting
loader = PyPDFLoader("Documents/attention.pdf")
docs = loader.load()


char_splitter = CharacterTextSplitter(
    separator="\n",          # Split at line breaks
    chunk_size=500,          # Max characters per chunk
    chunk_overlap=50,        # Small overlap
    length_function=len
)

text_chunks = char_splitter.split_documents(docs)

print(f"Chunks: {len(text_chunks)}")

for i, chunk in enumerate(text_chunks):
    print(f"Chunk {i}: {chunk.page_content}")