from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STEP 1: Load document
with open("knowledge.txt", "r", encoding="utf-8") as file:
    text = file.read()

# STEP 2: Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

chunks = splitter.create_documents([text])

# STEP 3: Initialize embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# STEP 4: Store embeddings in vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

# STEP 5: Initialize LLM
llm = ChatOllama(
    model="qwen3-vl:8b",
    temperature=0
)

# STEP 6: Ask question
question = input("Ask your question: ")

# STEP 7: Retrieve relevant documents
retrieved_docs = vectorstore.similarity_search(
    question,
    k=2
)

# STEP 8: Build context
context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

# STEP 9: Create prompt
prompt = f"""
You are a helpful AI assistant.

Answer the question using only the provided context.

If the answer is not present in the context,
say "I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

# STEP 10: Generate answer
response = llm.invoke(prompt)

print("\nAI Answer:")
print(response.content)
