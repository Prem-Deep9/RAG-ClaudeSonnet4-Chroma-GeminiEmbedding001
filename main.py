import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load environment variables
load_dotenv()

loader = PyPDFLoader("./the-illusion-of-thinking.pdf", mode="single")
document = loader.load()
print(len(document))
##print(document[0].page_content)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=50, add_start_index=True
)
texts = text_splitter.split_documents(document)
print(len(texts))

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

vector_store = Chroma(
    collection_name="illusion-of-thinking",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)
ids = vector_store.add_documents(documents=texts)

model = init_chat_model("claude-sonnet-4-20250514", model_provider="anthropic")

results = vector_store.similarity_search(
    "Summarize the document about illusion of thinking in Large Language Models/ Reasoning Models?",
    k=7,
)
print(results)
context = "\n\n".join([res.page_content for res in results])

messages = [
    SystemMessage("You are a helpful assistant that can answer questions based only on the context provided"),
    HumanMessage("Summarize the document about illusion of thinking in Large Language Models?" \
    "context: " + context),
]

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(messages[1].content)

response = model.invoke(messages)
print(response.content)
