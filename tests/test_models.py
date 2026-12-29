import io
import json
import urllib.error

import numpy as np
import pytest
import torch
from conftest import RED
from PIL import Image

from image_cluster.backends import ModelError, get_embedding_backend, local
from image_cluster.backends.base import unit_rows

PICTURE = Image.new("RGB", (3000, 10), RED)


def test_unknown_model():
    with pytest.raises(ModelError, match="resnet50"):
        get_embedding_backend("best")


def test_rows_that_can_not_be_used():
    with pytest.raises(ModelError):
        unit_rows(np.zeros((1, 3)))


@pytest.mark.parametrize(("name", "size"), [("resnet50", 2048), ("efficientnet_b0", 1280)])
def test_the_real_networks_with_random_weights(name, size, monkeypatch):
    """The trained weights are a download, so only the shape and the order are tested here."""
    build, _, last = local.MODELS[name]
    torch.manual_seed(0)
    monkeypatch.setitem(local.MODELS, name, (build, None, last))
    model = get_embedding_backend(name)
    other = Image.new("RGB", (60, 90), (0, 200, 0))
    rows = model.embed([PICTURE, other, PICTURE])
    assert rows.shape == (3, size)
    assert np.linalg.norm(rows, axis=1) == pytest.approx([1, 1, 1], abs=1e-5)
    assert rows[0] @ rows[2] == pytest.approx(1, abs=1e-4)
    assert rows[0] @ rows[1] < rows[0] @ rows[2]


def test_a_failed_download_of_the_model(monkeypatch):
    def offline(weights):
        raise urllib.error.URLError("no connection")

    monkeypatch.setitem(local.MODELS, "resnet50", (offline, None, "fc"))
    with pytest.raises(ModelError, match="could not be downloaded"):
        get_embedding_backend("resnet50")


class Reply(io.BytesIO):
    pass


class TestGemini:
    @pytest.fixture
    def gemini(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "invented")
        self.waited, self.answers, self.asked = [], [], []

        def answer(request, timeout):
            self.asked.append(request)
            a = self.answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return Reply(json.dumps(a).encode())

        monkeypatch.setattr("urllib.request.urlopen", answer)
        return get_embedding_backend("gemini", sleep=self.waited.append)

    def error(self, code, message="no"):
        body = io.BytesIO(json.dumps({"error": {"message": message}}).encode())
        return urllib.error.HTTPError("https://x.test", code, "x", {}, body)

    def test_a_small_copy_is_sent(self, gemini):
        self.answers = [{"embedding": {"values": [3.0, 4.0]}}]
        assert gemini.embed([PICTURE])[0] == pytest.approx([0.6, 0.8])
        assert len(self.asked[0].data) < 5000
        assert "invented" not in self.asked[0].full_url

    def test_it_waits_when_told_to(self, gemini):
        self.answers = [self.error(429), self.error(503), {"embedding": {"values": [1.0]}}]
        gemini.embed([PICTURE])
        assert self.waited == [5, 20]

    def test_it_gives_up_after_a_while(self, gemini):
        self.answers = [self.error(429)] * 4
        with pytest.raises(ModelError, match="What is done is kept"):
            gemini.embed([PICTURE])

    def test_a_wrong_key_is_an_error_and_not_a_bad_picture(self, gemini):
        self.answers = [self.error(400, "API key not valid")]
        with pytest.raises(ModelError, match="API key not valid"):
            gemini.embed([PICTURE])
        assert self.waited == []

    def test_an_empty_answer(self, gemini):
        self.answers = [{}]
        with pytest.raises(ModelError, match="no fingerprint"):
            gemini.embed([PICTURE])

    def test_without_a_key(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(ModelError, match="GOOGLE_API_KEY"):
            get_embedding_backend("gemini")


class TestTitan:
    def titan(self, *answers):
        from botocore.exceptions import ClientError

        queue = list(answers)

        class Client:
            def invoke_model(self, **_):
                a = queue.pop(0)
                if isinstance(a, str):
                    raise ClientError({"Error": {"Code": a, "Message": "m"}}, "InvokeModel")
                return {"body": Reply(json.dumps(a).encode())}

        self.waited = []
        return get_embedding_backend("titan", client=Client(), sleep=self.waited.append)

    def test_answer_after_waiting(self):
        titan = self.titan("ThrottlingException", {"embedding": [0.0, 2.0]})
        assert titan.embed([PICTURE])[0] == pytest.approx([0, 1])
        assert self.waited == [5]

    def test_no_access_stops_at_once(self):
        titan = self.titan("AccessDeniedException")
        with pytest.raises(ModelError, match="AccessDenied"):
            titan.embed([PICTURE])
        assert self.waited == []

    def test_an_answer_without_a_fingerprint(self):
        with pytest.raises(ModelError, match="no fingerprint"):
            self.titan({"message": "x"}).embed([PICTURE])
