
# RAG basics
Retrieval-Augmented Generation (RAG) lets a language model answer using your own documents.
Documents are split into chunks, converted to embeddings, and stored in a vector database.
At question time, the most similar chunks are retrieved and passed to the model as context.

# pgvector
pgvector is a PostgreSQL extension for vector similarity search.
It supports HNSW and IVFFlat indexes. HNSW gives better recall but uses more memory.
Cosine distance is commonly used for text embeddings.

# Deployment on GCP
Cloud Run runs containers without managing servers.
Cloud SQL for PostgreSQL can host the database, with pgvector enabled.
Secrets such as database passwords should be stored in Secret Manager.
