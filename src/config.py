import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR,"data")
DB_DIR = os.path.join(BASE_DIR,"chroma_db")


KB_DOC ="KB.md"

#Models
LLM_MODEL = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"

# Redis Configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")