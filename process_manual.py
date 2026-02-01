#!/usr/bin/env python3
"""
Script to process the microwave manual and populate the vector database.
Run this once before starting the chat application.
"""

from task._constants import API_KEY
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'port': 5433,
    'database': 'vectordb',
    'user': 'postgres',
    'password': 'postgres'
}

# Initialize clients
embeddings_client = DialEmbeddingsClient(
    deployment_name='text-embedding-3-small-1',
    api_key=API_KEY
)

text_processor = TextProcessor(
    embeddings_client=embeddings_client,
    db_config=DB_CONFIG
)

# Process the microwave manual
print("Processing microwave manual...")
print("This may take a few minutes depending on the file size...")

text_processor.process_text_file(
    file_name='task/embeddings/microwave_manual.txt',
    chunk_size=300,
    overlap=50,
    dimensions=1536,
    truncate_table=True  # Clear existing data
)

print("✓ Microwave manual processed successfully!")
print("✓ Database populated with embeddings")
print("\nYou can now run the chat application with: python -m task.app")
