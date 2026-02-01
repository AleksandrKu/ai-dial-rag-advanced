from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def _truncate_table(self):
        """Truncate the vectors table"""
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute("TRUNCATE TABLE vectors")
                conn.commit()
        finally:
            conn.close()

    def _save_chunk(self, text: str, embedding: list[float]):
        """Save a text chunk with its embedding to the database"""
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                # Convert embedding list to string format for PostgreSQL
                embedding_str = str(embedding)
                cursor.execute(
                    "INSERT INTO vectors (text, embedding) VALUES (%s, %s::vector)",
                    (text, embedding_str)
                )
                conn.commit()
        finally:
            conn.close()

    def process_text_file(
            self,
            file_name: str,
            chunk_size: int,
            overlap: int,
            dimensions: int | None = None,
            truncate_table: bool = False
    ):
        """
        Process a text file: load, chunk, generate embeddings, and store in database.

        Args:
            file_name: Path to the text file to process
            chunk_size: Size of each text chunk in characters
            overlap: Number of overlapping characters between chunks
            dimensions: Optional dimension size for embeddings
            truncate_table: Whether to truncate the vectors table before inserting
        """
        # Truncate table if requested
        if truncate_table:
            self._truncate_table()

        # Load content from file
        with open(file_name, 'r', encoding='utf-8') as f:
            content = f.read()

        # Generate chunks
        chunks = chunk_text(content, chunk_size, overlap)

        # Generate embeddings for all chunks
        embeddings_dict = self.embeddings_client.get_embeddings(
            input=chunks,
            dimensions=dimensions
        )

        # Save each chunk with its embedding to the database
        for index, chunk in enumerate(chunks):
            embedding = embeddings_dict[index]
            self._save_chunk(chunk, embedding)

    def search(
            self,
            search_mode: SearchMode,
            user_request: str,
            top_k: int = 5,
            min_score_threshold: float = 0.0,
            dimensions: int | None = None
    ) -> list[dict]:
        """
        Search for relevant text chunks using semantic similarity.

        Args:
            search_mode: The distance metric to use (euclidean or cosine)
            user_request: The search query text
            top_k: Maximum number of results to return
            min_score_threshold: Minimum similarity score threshold
            dimensions: Optional dimension size for embeddings

        Returns:
            List of dictionaries containing matched text and similarity scores
        """
        # Generate embedding for the user request
        embeddings_dict = self.embeddings_client.get_embeddings(
            input=[user_request],
            dimensions=dimensions
        )
        query_embedding = embeddings_dict[0]

        # Select the distance operator based on search mode
        distance_operator = "<->" if search_mode == SearchMode.EUCLIDIAN_DISTANCE else "<=>"

        # Query the database for similar vectors
        conn = self._get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                query = f"""
                    SELECT text, embedding {distance_operator} %s::vector AS distance
                    FROM vectors
                    WHERE embedding {distance_operator} %s::vector <= %s
                    ORDER BY distance
                    LIMIT %s
                """
                cursor.execute(
                    query,
                    (str(query_embedding), str(query_embedding), min_score_threshold, top_k)
                )
                results = cursor.fetchall()
                return [dict(row) for row in results]
        finally:
            conn.close()

