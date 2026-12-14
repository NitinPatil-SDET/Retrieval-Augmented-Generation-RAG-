# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

# SSL Certificate
import truststore

# Use Windows trusted certificates
truststore.inject_into_ssl()

# YouTube Transcript
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    VideoUnavailable,
    NoTranscriptFound,
    YouTubeRequestFailed
)

# LangChain Documents
from langchain_core.documents import Document

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ollama Embedding Model
from langchain_ollama import OllamaEmbeddings

# FAISS Vector Store
from langchain_community.vectorstores import FAISS

# Retriever and Parallel Chain
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough
)

# Prompt Template
from langchain_core.prompts import ChatPromptTemplate

# Ollama LLM
from langchain_ollama import ChatOllama

# Output Parser
from langchain_core.output_parsers import StrOutputParser


# ============================================================
# 2. FETCH YOUTUBE TRANSCRIPT
# ============================================================

video_id = "p4qPp_3_f2Y"

try:
    print("Fetching YouTube transcript...")

    transcript_list = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    )

    # Convert transcript snippets into a single string
    transcript = " ".join(
        chunk.text for chunk in transcript_list
    )

    print("\nTranscript fetched successfully!")
    print(transcript)

except TranscriptsDisabled:
    print("ERROR: Captions are disabled for this video.")

except VideoUnavailable:
    print("ERROR: Video is unavailable.")

except NoTranscriptFound:
    print("ERROR: English transcript not found.")

except YouTubeRequestFailed as error:
    print("ERROR: YouTube rejected the request.")
    print(error)

except Exception as error:
    print(f"ERROR: {type(error).__name__}: {error}")
