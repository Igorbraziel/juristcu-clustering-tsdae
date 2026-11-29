"""Representações R1 a R4 dos enunciados.

- R1: TF-IDF com SVD truncado (LSA).
- R2 e R2-CLS: BERTimbau sem ajuste, com pooling pela média e pelo token CLS.
- R3: BERTimbau após o TSDAE, com o pooling CLS salvo no modelo.
- R4: multilingual-e5-small com o prefixo "query: ".
- Todas as representações passam por l2_normalize antes do agrupamento.
- Fusão R1+R3 (bônus exploratório): concatenação ponderada de blocos normalizados,
  com centralização opcional de cada bloco.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from juristcu.config import ENCODE_BATCH_SIZE, ENCODE_MAX_SEQ_LENGTH, LSA_DIM, SEED

POOLING_MODES = ("mean", "cls")

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def encode_lsa(
    texts: Sequence[str],
    n_components: int = LSA_DIM,
    seed: int = SEED,
) -> np.ndarray:
    """Calcula a representação R1: TF-IDF seguido de SVD truncado.

    Usa TfidfVectorizer e TruncatedSVD(n_components, random_state=seed), do scikit-learn.

    Args:
        texts: Textos a representar (ENUNCIADO de cada documento).
        n_components: Número de dimensões do SVD.
        seed: Semente do SVD.

    Returns:
        Matriz (n_textos, n_components), sem normalização.

    Note:
        - O TruncatedSVD usa o algoritmo "randomized" por padrão. Sem random_state, o resultado
          muda a cada execução.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer().fit_transform(texts)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    return svd.fit_transform(tfidf)


def load_sentence_model(
    name_or_path: str | Path,
    pooling: str | None = None,
    max_seq_length: int = ENCODE_MAX_SEQ_LENGTH,
) -> SentenceTransformer:
    """Carrega um modelo de frases do sentence-transformers.

    - pooling=None mantém o pooling salvo no modelo: CLS em R3 e média em R4.
    - pooling="mean" ou "cls" monta Transformer + Pooling a partir do modelo base. Assim se
      obtêm R2 (média) e R2-CLS a partir do BERTimbau.

    Args:
        name_or_path: Identificador no Hugging Face ou diretório local.
        pooling: Estratégia de pooling: None, "mean" ou "cls".
        max_seq_length: Comprimento máximo em tokens na codificação.

    Returns:
        Modelo pronto para encode_texts.

    Raises:
        ValueError: Se pooling não for None, "mean" nem "cls".

    Note:
        - Com pooling=None, um modelo sem configuração do sentence-transformers (como o
          BERTimbau) recebe pooling pela média de forma implícita. Para R2, passar "mean".
        - Ajustar model.max_seq_length também quando pooling=None.
    """
    # Importação tardia: torch e sentence-transformers são pesados.
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

    if pooling is not None and pooling not in POOLING_MODES:
        raise ValueError(f"pooling deve ser None, 'mean' ou 'cls'; recebido: {pooling!r}.")

    if pooling is None:
        model = SentenceTransformer(str(name_or_path))
        model.max_seq_length = max_seq_length
        return model

    transformer = Transformer(str(name_or_path), max_seq_length=max_seq_length)
    pooling_module = Pooling(transformer.get_embedding_dimension(), pooling_mode=pooling)
    return SentenceTransformer(modules=[transformer, pooling_module])


def encode_texts(
    model: SentenceTransformer,
    texts: Sequence[str],
    prefix: str | None = None,
    batch_size: int = ENCODE_BATCH_SIZE,
) -> np.ndarray:
    """Codifica textos com um modelo de frases.

    O prefixo é repassado como model.encode(..., prompt=prefix).

    Args:
        model: Modelo devolvido por load_sentence_model.
        texts: Textos a codificar (ENUNCIADO de cada documento).
        prefix: Prefixo de cada texto. None não acrescenta prefixo.
        batch_size: Número de textos por lote.

    Returns:
        Matriz (n_textos, dimensão do modelo), sem normalização.

    Note:
        - R4 exige prefix=E5_PREFIX. Sem o prefixo, o E5 perde qualidade.
        - Manter normalize_embeddings=False. A normalização fica em l2_normalize, igual para
          todas as representações.
    """
    embeddings = model.encode(
        list(texts),
        prompt=prefix,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return np.asarray(embeddings)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Divide cada linha pela sua norma L2.

    Linhas nulas permanecem nulas, sem divisão por zero.

    Args:
        x: Matriz com uma linha por documento.

    Returns:
        Matriz do mesmo formato, com linhas de norma 1.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def center_columns(x: np.ndarray) -> np.ndarray:
    """Subtrai de cada coluna a sua média.

    Args:
        x: Matriz com uma linha por documento.

    Returns:
        Matriz do mesmo formato, com média zero em cada coluna.

    Note:
        Remove a direção comum a todos os vetores. Em representações concentradas num cone
        estreito, essa direção infla o cosseno entre quaisquer dois documentos.
    """
    return x - x.mean(axis=0, keepdims=True)


def fuse_representations(
    blocks: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    center: bool = False,
) -> np.ndarray:
    """Concatena representações normalizadas, cada uma com o seu peso.

    Cada bloco passa por l2_normalize e é multiplicado pela raiz do seu peso. Com pesos que
    somam 1, as linhas do resultado têm norma 1.

    Args:
        blocks: Matrizes com as mesmas linhas, uma por representação.
        weights: Peso de cada bloco, não negativo. None usa pesos iguais.
        center: Se True, aplica center_columns a cada bloco antes da normalização.

    Returns:
        Matriz (n_linhas, soma das dimensões dos blocos).

    Raises:
        ValueError: Se não houver blocos, se o número de linhas divergir, se o número de pesos
            divergir do número de blocos, se algum peso for negativo ou se a soma não for 1.

    Note:
        - O quadrado da distância euclidiana entre duas linhas é a soma ponderada dos quadrados
          das distâncias em cada bloco. Com linhas de norma 1, equivale a 2 vezes a média
          ponderada de (1 - cosseno) em cada bloco.
        - A normalização por bloco impede que o bloco de maior dimensão domine a distância.
        - Sem centralização, um bloco com vetores concentrados numa direção comum varia menos
          e pesa menos no k-means. A centralização dá a cada bloco a mesma variância total.
    """
    if not blocks:
        raise ValueError("blocks está vazio. Informe ao menos uma representação.")
    n_rows = {block.shape[0] for block in blocks}
    if len(n_rows) != 1:
        raise ValueError(f"Os blocos têm números de linhas diferentes: {sorted(n_rows)}.")
    if weights is None:
        weights = [1 / len(blocks)] * len(blocks)
    if len(weights) != len(blocks):
        raise ValueError(f"Foram dados {len(weights)} pesos para {len(blocks)} blocos.")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"Os pesos não podem ser negativos: {list(weights)}.")
    if not np.isclose(sum(weights), 1):
        raise ValueError(f"Os pesos devem somar 1; somam {sum(weights)}.")
    if center:
        blocks = [center_columns(block) for block in blocks]
    pairs = zip(blocks, weights, strict=True)
    return np.hstack([np.sqrt(weight) * l2_normalize(block) for block, weight in pairs])
