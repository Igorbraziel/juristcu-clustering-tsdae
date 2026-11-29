"""Especificação executável das funções de embeddings.py.

Os testes dos modelos de frases usam um BERT minúsculo, criado localmente, sem download.
"""

from pathlib import Path

import numpy as np
import pytest

from juristcu import embeddings

TEXTS = [
    "o tribunal determinou a anulação do certame",
    "a licitação exige publicidade do edital",
    "o contrato administrativo admite alteração unilateral",
    "a dispensa de licitação exige justificativa do preço",
    "o gestor responde pelo dano ao erário",
    "a tomada de contas especial apura o débito",
    "o pregão eletrônico é a modalidade preferencial",
    "a aposentadoria depende do registro pelo tribunal",
    "o sobrepreço no contrato gera débito ao responsável",
    "a pensão civil exige a comprovação da dependência",
    "o edital não pode restringir a competitividade",
    "a multa decorre da omissão no dever de prestar contas",
]

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", ":"] + sorted(
    {word for text in TEXTS for word in text.split()}
)


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Cria um BERT minúsculo, com pesos aleatórios, em um diretório temporário."""
    from transformers import BertConfig, BertModel, BertTokenizerFast, set_seed

    directory = tmp_path_factory.mktemp("tiny-bert")
    vocab_file = directory / "vocab.txt"
    vocab_file.write_text("\n".join(VOCAB), encoding="utf-8")
    set_seed(0)
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    # O argumento é "vocab". Um "vocab_file" é ignorado sem erro, e toda palavra vira [UNK].
    tokenizer = BertTokenizerFast(vocab=str(vocab_file), do_lower_case=False, strip_accents=False)
    BertModel(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


def test_tiny_bert_knows_every_word(tiny_bert: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_bert)
    tokens = [token for text in TEXTS for token in tokenizer.tokenize(f"query: {text}")]
    assert "[UNK]" not in tokens


# R1: LSA


def test_encode_lsa_returns_requested_dimension() -> None:
    x = embeddings.encode_lsa(TEXTS, n_components=5, seed=0)
    assert x.shape == (len(TEXTS), 5)


def test_encode_lsa_is_deterministic_with_seed() -> None:
    first = embeddings.encode_lsa(TEXTS, n_components=5, seed=7)
    second = embeddings.encode_lsa(TEXTS, n_components=5, seed=7)
    np.testing.assert_array_equal(first, second)


# Normalização L2


def test_l2_normalize_gives_unit_rows() -> None:
    x = np.random.default_rng(0).normal(size=(20, 8))
    norms = np.linalg.norm(embeddings.l2_normalize(x), axis=1)
    np.testing.assert_allclose(norms, 1.0)


def test_l2_normalize_keeps_zero_rows() -> None:
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    normalized = embeddings.l2_normalize(x)
    np.testing.assert_allclose(normalized, [[0.6, 0.8], [0.0, 0.0]])
    assert np.isfinite(normalized).all()


def test_l2_normalize_does_not_change_input() -> None:
    x = np.array([[3.0, 4.0]])
    embeddings.l2_normalize(x)
    np.testing.assert_array_equal(x, [[3.0, 4.0]])


# Fusão R1+R3


def _blocks() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.normal(size=(12, 3)), 10 * rng.normal(size=(12, 7))


def test_fuse_concatenates_blocks_with_unit_rows() -> None:
    a, b = _blocks()
    fused = embeddings.fuse_representations([a, b])
    assert fused.shape == (12, 10)
    np.testing.assert_allclose(np.linalg.norm(fused, axis=1), 1.0)


def test_fuse_distance_is_weighted_mean_of_block_distances() -> None:
    a, b = _blocks()
    weights = (0.3, 0.7)
    fused = embeddings.fuse_representations([a, b], weights)
    na, nb = embeddings.l2_normalize(a), embeddings.l2_normalize(b)

    def squared_distance(x: np.ndarray) -> float:
        return float(np.sum((x[0] - x[1]) ** 2))

    expected = weights[0] * squared_distance(na) + weights[1] * squared_distance(nb)
    assert squared_distance(fused) == pytest.approx(expected)


def test_fuse_ignores_block_scale() -> None:
    a, b = _blocks()
    np.testing.assert_allclose(
        embeddings.fuse_representations([a, b]),
        embeddings.fuse_representations([5 * a, 0.1 * b]),
    )


def test_fuse_with_single_block_equals_l2_normalize() -> None:
    a, _ = _blocks()
    np.testing.assert_allclose(embeddings.fuse_representations([a]), embeddings.l2_normalize(a))


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ((1.0,), "pesos para"),
        ((1.5, -0.5), "negativos"),
        ((0.5, 0.6), "somar 1"),
    ],
)
def test_fuse_rejects_invalid_weights(weights: tuple[float, ...], message: str) -> None:
    a, b = _blocks()
    with pytest.raises(ValueError, match=message):
        embeddings.fuse_representations([a, b], weights)


def test_fuse_rejects_mismatched_rows() -> None:
    a, b = _blocks()
    with pytest.raises(ValueError, match="linhas"):
        embeddings.fuse_representations([a, b[:5]])


def test_fuse_rejects_empty_blocks() -> None:
    with pytest.raises(ValueError, match="vazio"):
        embeddings.fuse_representations([])


def test_center_columns_gives_zero_mean_without_changing_input() -> None:
    a, _ = _blocks()
    original = a.copy()
    centered = embeddings.center_columns(a + 3.0)
    np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_array_equal(a, original)


def test_fuse_with_center_matches_manual_steps() -> None:
    a, b = _blocks()
    weights = (0.3, 0.7)
    manual = np.hstack(
        [
            np.sqrt(weights[0]) * embeddings.l2_normalize(a - a.mean(axis=0)),
            np.sqrt(weights[1]) * embeddings.l2_normalize(b - b.mean(axis=0)),
        ]
    )
    fused = embeddings.fuse_representations([a, b], weights, center=True)
    np.testing.assert_allclose(fused, manual)


def test_fuse_with_center_ignores_common_offset() -> None:
    a, b = _blocks()
    shifted = [a + np.arange(3), b - 50.0]
    np.testing.assert_allclose(
        embeddings.fuse_representations(shifted, center=True),
        embeddings.fuse_representations([a, b], center=True),
    )


def _variance_shares(fused: np.ndarray, split: int) -> tuple[float, float]:
    left = fused[:, :split].var(axis=0).sum()
    right = fused[:, split:].var(axis=0).sum()
    return left / (left + right), right / (left + right)


def test_fuse_with_center_balances_a_concentrated_block() -> None:
    rng = np.random.default_rng(1)
    spread = rng.normal(size=(300, 5))
    # Bloco concentrado num cone: uma direção comum domina todos os vetores.
    cone = rng.normal(size=(300, 5)) + np.array([6.0, 0, 0, 0, 0])
    plain = _variance_shares(embeddings.fuse_representations([spread, cone]), 5)
    centered = _variance_shares(embeddings.fuse_representations([spread, cone], center=True), 5)
    assert plain[1] < 0.2
    assert centered[1] == pytest.approx(0.5, abs=0.05)


# Modelos de frases


def test_load_sentence_model_rejects_invalid_pooling(tiny_bert: Path) -> None:
    with pytest.raises(ValueError):
        embeddings.load_sentence_model(tiny_bert, pooling="max")


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_load_sentence_model_sets_pooling(tiny_bert: Path, pooling: str) -> None:
    model = embeddings.load_sentence_model(tiny_bert, pooling=pooling, max_seq_length=32)
    assert model[1].pooling_mode == pooling
    assert model.max_seq_length == 32


def test_cls_pooling_uses_first_token(tiny_bert: Path) -> None:
    model = embeddings.load_sentence_model(tiny_bert, pooling="cls")
    x = embeddings.encode_texts(model, TEXTS[:2])
    tokens = model.encode(TEXTS[:2], output_value="token_embeddings")
    np.testing.assert_allclose(x, np.stack([t[0].numpy() for t in tokens]), atol=1e-6)


def test_load_saved_model_keeps_saved_pooling(tiny_bert: Path, tmp_path: Path) -> None:
    # Simula R3: modelo salvo com pooling CLS, carregado com pooling=None.
    embeddings.load_sentence_model(tiny_bert, pooling="cls").save(str(tmp_path))
    model = embeddings.load_sentence_model(tmp_path, max_seq_length=20)
    assert model[1].pooling_mode == "cls"
    assert model.max_seq_length == 20


def test_encode_texts_returns_one_row_per_text(tiny_bert: Path) -> None:
    model = embeddings.load_sentence_model(tiny_bert, pooling="mean")
    x = embeddings.encode_texts(model, TEXTS, batch_size=4)
    assert isinstance(x, np.ndarray)
    assert x.shape == (len(TEXTS), 16)


def test_encode_texts_applies_prefix(tiny_bert: Path) -> None:
    model = embeddings.load_sentence_model(tiny_bert, pooling="mean")
    with_prefix = embeddings.encode_texts(model, TEXTS[:3], prefix="query: ")
    concatenated = embeddings.encode_texts(model, [f"query: {t}" for t in TEXTS[:3]])
    without_prefix = embeddings.encode_texts(model, TEXTS[:3])
    np.testing.assert_allclose(with_prefix, concatenated, atol=1e-6)
    assert not np.allclose(with_prefix, without_prefix)
