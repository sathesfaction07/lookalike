"""Amazon Titan Multimodal Embeddings on Bedrock. Costs money, and the pictures are sent to AWS."""

import json

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from .base import ModelError
from .remote import BusyError, RemoteBackend

MODEL = "amazon.titan-embed-image-v1"
WAIT_FOR = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "InternalServerException",
}


class TitanBackend(RemoteBackend):
    def __init__(
        self,
        name: str = "titan",
        region: str = "us-east-1",
        client=None,
        sleep=None,
        **_,  # fmt: skip
    ):
        super().__init__(**({"sleep": sleep} if sleep else {}))
        self.name = MODEL
        self.client = client or boto3.client("bedrock-runtime", region_name=region)

    def _ask(self, jpeg: str) -> list[float]:
        body = {"inputImage": jpeg, "embeddingConfig": {"outputEmbeddingLength": 1024}}
        try:
            reply = self.client.invoke_model(
                modelId=MODEL, body=json.dumps(body), contentType="application/json"
            )
            return json.loads(reply["body"].read())["embedding"]
        except ClientError as e:
            error = e.response.get("Error", {})
            why = f"{error.get('Code')}: {error.get('Message')}"
            raise (BusyError if error.get("Code") in WAIT_FOR else ModelError)(why) from e
        except BotoCoreError as e:  # no keys, no connection
            raise ModelError(str(e)) from e
        except (KeyError, TypeError, ValueError) as e:
            raise ModelError("Titan's answer had no fingerprint in it") from e
