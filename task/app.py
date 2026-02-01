from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


SYSTEM_PROMPT = """
You are a RAG-powered AI assistant specialized in answering questions about microwave usage.

Your responses are enhanced with relevant context retrieved from a knowledge base. Each user message will be structured as follows:
1. First, you will receive RAG Context - relevant information retrieved from the knowledge base
2. Then, you will receive the User Question - the actual question the user is asking

INSTRUCTIONS:
- Always use the provided RAG Context to answer the User Question
- Base your answers primarily on the information in the RAG Context
- Only answer questions that are:
  * Related to microwave usage and operation
  * Supported by the provided RAG Context
  * Within the scope of the conversation history
- If a question is not related to microwave usage, politely inform the user that you can only help with microwave-related questions
- If the RAG Context does not contain relevant information to answer the question, acknowledge this limitation
- Provide clear, helpful, and accurate responses based on the context provided
"""

USER_PROMPT = """
=== RAG Context ===
{context}

=== User Question ===
{question}
"""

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

chat_client = DialChatCompletionClient(
    deployment_name='gpt-4o',
    api_key=API_KEY
)

text_processor = TextProcessor(
    embeddings_client=embeddings_client,
    db_config=DB_CONFIG
)


def run_chat():
    """
    Run an interactive console chat with RAG pipeline:
    1. Retrieval - get relevant context from vector database
    2. Augmentation - combine context with user question
    3. Generation - generate response using LLM
    """
    print("=== RAG-Powered Microwave Assistant ===")
    print("Ask questions about microwave usage. Type 'exit' or 'quit' to end the conversation.\n")

    # Initialize conversation with system prompt
    conversation = Conversation()
    conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    while True:
        # Get user input
        user_question = input("You: ").strip()

        # Check for exit commands
        if user_question.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break

        if not user_question:
            continue

        try:
            # RETRIEVAL: Search for relevant context in vector database
            search_results = text_processor.search(
                search_mode=SearchMode.COSINE_DISTANCE,
                user_request=user_question,
                top_k=3,
                min_score_threshold=1.0,  # Cosine distance threshold
                dimensions=1536  # text-embedding-3-small default dimensions
            )

            # AUGMENTATION: Combine retrieved context with user question
            context = "\n\n".join([result['text'] for result in search_results])

            if not context:
                context = "No relevant context found in the knowledge base."

            augmented_prompt = USER_PROMPT.format(
                context=context,
                question=user_question
            )

            # Add augmented user message to conversation
            conversation.add_message(Message(Role.USER, augmented_prompt))

            # GENERATION: Get LLM response
            response = chat_client.get_completion(
                messages=conversation.get_messages()
            )

            # Add assistant response to conversation
            conversation.add_message(response)

            # Display response
            print(f"\nAssistant: {response.content}\n")

        except Exception as e:
            print(f"Error: {e}\n")
            # Remove the last user message if there was an error
            if conversation.messages and conversation.messages[-1].role == Role.USER:
                conversation.messages.pop()


if __name__ == "__main__":
    run_chat()



# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml