from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from pypdf import PdfReader

vector_store = None


# Extract text from PDF
def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted

    return text


# Split into chunks
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_text(text)


# Create vector store
def create_vector_store(chunks):
    global vector_store

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    docs = [
        Document(page_content=chunk)
        for chunk in chunks
    ]

    vector_store = FAISS.from_documents(
        docs,
        embeddings
    )


# Ask question
def ask_pdf(question):
    global vector_store

    docs = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {question}
    """

    model = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.3
    )

    response = model.invoke(prompt)

    return response.text