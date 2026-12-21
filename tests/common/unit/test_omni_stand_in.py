"""The stand-in answers the production query encoder, and refuses a query it
was given no vector for."""

import numpy as np
import pytest

from cogniverse_core.query.encoders import EmbeddingGemma2QueryEncoder
from tests.utils.omni_stand_in import DIMENSIONS, serve_omni, sign_bits, unit_vector

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def test_the_production_encoder_gets_the_vector_its_query_was_given():
    vectors = {"a red tram": unit_vector(slice(0, 8)), "a lighthouse": unit_vector([])}

    with serve_omni(vectors.get) as url:
        encoder = EmbeddingGemma2QueryEncoder(url)
        encoded = {query: encoder.encode(query) for query in vectors}
        with pytest.raises(ValueError, match="unexpected query"):
            encoder.encode("an orchard")

    for query, vector in vectors.items():
        assert encoded[query].shape == (DIMENSIONS,)
        assert np.allclose(encoded[query], vector, atol=1e-6)


def test_sign_bits_pack_one_byte_per_eight_dimensions():
    assert sign_bits(unit_vector(slice(0, 8))) == [0] + [-1] * (DIMENSIONS // 8 - 1)
