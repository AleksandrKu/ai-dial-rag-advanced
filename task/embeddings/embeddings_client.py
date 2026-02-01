import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = DIAL_EMBEDDINGS.format(
            model=deployment_name
        )
        self._api_key = api_key

    def get_embeddings(
            self,
            input: list[str],
            dimensions: int | None = None
    ) -> dict[int, list[float]]:
        """
        Generate embeddings for a list of input strings.

        Args:
            input: List of strings to generate embeddings for
            dimensions: Optional dimension size for the embeddings

        Returns:
            Dictionary mapping input index to embedding vector
        """
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json"
        }

        request_data = {
            "input": input
        }

        if dimensions is not None:
            request_data["dimensions"] = dimensions

        response = requests.post(
            url=self._endpoint,
            headers=headers,
            json=request_data,
            timeout=60
        )

        if response.status_code == 200:
            data = response.json()
            embeddings_data = data.get("data", [])

            # Build dict with index as key and embedding vector as value
            result = {}
            for item in embeddings_data:
                index = item.get("index")
                embedding = item.get("embedding")
                if index is not None and embedding is not None:
                    result[index] = embedding

            return result
        else:
            raise Exception(f"HTTP {response.status_code}: {response.text}")


# Hint:
#  Response JSON:
#  {
#     "data": [
#         {
#             "embedding": [
#                 0.19686688482761383,
#                 ...
#             ],
#             "index": 0,
#             "object": "embedding"
#         }
#     ],
#     ...
#  }
