import time

from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import get_settings


settings = get_settings()


_embeddings = None
_vectorstore = None


# all-MiniLM-L6-v2 generates 384-dimensional vectors.
EMBEDDING_DIMENSIONS = {
    "sentence-transformers/all-minilm-l6-v2": 384,
    "all-minilm-l6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embedding_model or "").strip()

    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower()

    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]

    if "all-minilm-l6-v2" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model '{name}'. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )


def get_embeddings():
    global _embeddings

    if _embeddings is None:

        # Load Sentence Transformers locally.
        # No OpenAI API key is required for embeddings.
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            },
        )

    return _embeddings


def ensure_index():

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()

    pc = Pinecone(
        api_key=settings.pinecone_api_key
    )

    # Get existing Pinecone index names.
    existing_indexes = pc.list_indexes().names()

    if settings.pinecone_index_name in existing_indexes:

        index_info = pc.describe_index(
            settings.pinecone_index_name
        )

        current_dimension = index_info.dimension

        # Never automatically delete an existing index.
        if current_dimension != desired_dimension:

            raise RuntimeError(
                f"Pinecone dimension mismatch! "
                f"Existing dimension: {current_dimension}, "
                f"Required dimension: {desired_dimension}. "
                f"Please create a new Pinecone index with "
                f"dimension {desired_dimension} and update "
                f"pinecone_index_name in config.py."
            )

    else:

        # Create a new index if it does not exist.
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )

        # Wait until the index is ready.
        while True:

            index_info = pc.describe_index(
                settings.pinecone_index_name
            )

            if index_info.status["ready"]:
                break

            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:

        index = ensure_index()

        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )

    return _vectorstore


def get_retriever():

    return get_vectorstore().as_retriever(
        search_kwargs={
            "k": settings.top_k
        }
    )


def add_documents(chunks):

    store = get_vectorstore()

    return store.add_documents(chunks)