"""Agrupamento das representações.

- k-means com inicialização k-means++ e 10 reinícios (algoritmo principal).
- Varredura de k pela silhueta, sem rótulos.
- Projeção UMAP em 2 dimensões e HDBSCAN como extra opcional.
- Tabelas das atribuições, das varreduras e do k de maior silhueta, prontas para CSV.
- Retomada da varredura a partir da tabela gravada.
- Fusão por posição (RRF) em um grafo de vizinhos e agrupamento espectral (bônus exploratório).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import qr, svd
from scipy.sparse.linalg import eigsh
from sklearn.cluster import HDBSCAN, KMeans

from juristcu import evaluation
from juristcu.config import (
    GRAPH_NEIGHBORS,
    HDBSCAN_MIN_CLUSTER_SIZE,
    K_RANGE,
    KMEANS_N_INIT,
    RRF_DEPTH,
    RRF_K,
    SEED,
    UMAP_MIN_DIST,
    UMAP_N_COMPONENTS,
    UMAP_N_NEIGHBORS,
)

# Linhas por bloco no cálculo das similaridades, para limitar a memória.
_NEIGHBOR_BATCH = 2_000


def run_kmeans(
    x: np.ndarray,
    k: int,
    seed: int = SEED,
    n_init: int = KMEANS_N_INIT,
) -> np.ndarray:
    """Agrupa as linhas de uma representação com k-means.

    Usa sklearn.cluster.KMeans(n_clusters=k, init="k-means++", n_init=n_init,
    random_state=seed).

    Args:
        x: Representação normalizada, uma linha por documento.
        k: Número de grupos.
        seed: Semente da inicialização.
        n_init: Número de reinícios.

    Returns:
        Grupo de cada linha, com valores inteiros de 0 a k - 1.

    Note:
        - Passar n_init explicitamente. O padrão "auto" do scikit-learn faz um único reinício
          com k-means++.
    """
    model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)
    return model.fit_predict(x)


def silhouette_sweep(
    x: np.ndarray,
    k_values: Iterable[int] = K_RANGE,
    seed: int = SEED,
    sample_size: int | None = None,
) -> pd.DataFrame:
    """Calcula a silhueta do k-means para cada valor de k.

    Cada k usa run_kmeans e evaluation.internal_score, com a mesma semente.

    Args:
        x: Representação normalizada, uma linha por documento.
        k_values: Valores de k avaliados, na ordem da tabela.
        seed: Semente do k-means e da subamostra da silhueta.
        sample_size: Número de documentos sorteados para a silhueta. None usa todos.

    Returns:
        Tabela com as colunas k (int) e silhouette (float), uma linha por valor de k.

    Note:
        - Varredura de k pela silhueta, sem rótulos.
        - sample_size=None usa todos os documentos. A subamostra serve aos testes.
        - O k sugerido é o de maior silhueta. Ver best_k_table.
    """
    rows = []
    for k in k_values:
        labels = run_kmeans(x, k, seed=seed)
        score = evaluation.internal_score(x, labels, seed=seed, sample_size=sample_size)
        rows.append({"k": int(k), "silhouette": score})
    table = pd.DataFrame(rows, columns=["k", "silhouette"])
    return table.astype({"k": "int64", "silhouette": "float64"})


def project_umap(
    x: np.ndarray,
    seed: int = SEED,
    n_components: int = UMAP_N_COMPONENTS,
    n_neighbors: int = UMAP_N_NEIGHBORS,
    min_dist: float = UMAP_MIN_DIST,
) -> np.ndarray:
    """Projeta uma representação em poucas dimensões com UMAP.

    Usa umap.UMAP com a distância euclidiana, random_state=seed e n_jobs=1.

    Args:
        x: Representação normalizada, uma linha por documento.
        seed: Semente do UMAP (random_state).
        n_components: Número de dimensões da projeção.
        n_neighbors: Número de vizinhos do grafo do UMAP.
        min_dist: Distância mínima entre os pontos da projeção.

    Returns:
        Matriz float32 (n_documentos, n_components).

    Note:
        - n_jobs=1 é explícito. random_state já força uma única thread, e o valor explícito
          evita o aviso do umap-learn.
        - A semente não garante resultado idêntico quando o grafo de vizinhos tem várias
          componentes conexas. A inicialização espectral fica mal condicionada e amplifica
          diferenças de ponto flutuante. Por isso as projeções usadas no estudo ficam gravadas.
        - A projeção serve à visualização e ao HDBSCAN. NMI, ARI e silhueta usam a
          representação original.
    """
    # Importação tardia: o umap compila funções com numba e tem carregamento pesado.
    import umap

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
    )
    return np.asarray(reducer.fit_transform(x), dtype=np.float32)


def run_hdbscan(
    x_2d: np.ndarray,
    min_cluster_size: int = HDBSCAN_MIN_CLUSTER_SIZE,
) -> np.ndarray:
    """Agrupa a projeção UMAP com HDBSCAN (extra opcional).

    Usa sklearn.cluster.HDBSCAN(min_cluster_size=min_cluster_size, copy=True), que estima o
    número de grupos.

    Args:
        x_2d: Projeção devolvida por project_umap.
        min_cluster_size: Número mínimo de documentos em um grupo.

    Returns:
        Grupo de cada linha. O valor -1 indica ruído.

    Note:
        - Os pontos de ruído (-1) exigem tratamento explícito antes do cálculo da NMI.
        - copy=True garante que x_2d não é alterada. O valor explícito evita o FutureWarning
          do scikit-learn 1.9, cujo padrão passa de False para True no 1.10.
    """
    model = HDBSCAN(min_cluster_size=min_cluster_size, copy=True)
    return model.fit_predict(x_2d)


def nearest_neighbors(x: np.ndarray, depth: int = RRF_DEPTH) -> np.ndarray:
    """Ranqueia os vizinhos mais próximos de cada linha pelo cosseno.

    Args:
        x: Representação normalizada, uma linha por documento.
        depth: Número de vizinhos por linha.

    Returns:
        Matriz (n_linhas, depth) de índices, do vizinho mais próximo ao mais distante.
        A própria linha não entra na lista.

    Raises:
        ValueError: Se depth não estiver entre 1 e n_linhas - 1.

    Note:
        - Com linhas de norma 1, o produto interno é o cosseno.
        - As similaridades são calculadas em blocos de linhas, para limitar a memória.
    """
    n = x.shape[0]
    if not 1 <= depth < n:
        raise ValueError(f"depth deve estar entre 1 e {n - 1}; recebido {depth}.")
    neighbors = np.empty((n, depth), dtype=np.int64)
    for start in range(0, n, _NEIGHBOR_BATCH):
        stop = min(start + _NEIGHBOR_BATCH, n)
        sims = x[start:stop] @ x.T
        sims[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        top = np.argpartition(-sims, depth - 1, axis=1)[:, :depth]
        order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1, kind="stable")
        neighbors[start:stop] = np.take_along_axis(top, order, axis=1)
    return neighbors


def rrf_graph(
    rankings: Sequence[np.ndarray],
    n_edges: int = GRAPH_NEIGHBORS,
    rrf_k: int = RRF_K,
) -> sparse.csr_matrix:
    """Monta um grafo de vizinhos com a fusão por posição (RRF).

    Cada vizinho na posição r (a partir de 1) de uma lista recebe a nota 1 / (rrf_k + r).
    As notas de um mesmo par somam-se entre as listas.

    Args:
        rankings: Matrizes (n_linhas, profundidade) de nearest_neighbors, uma por representação.
        n_edges: Número de arestas de maior nota mantidas por linha.
        rrf_k: Constante do RRF.

    Returns:
        Matriz esparsa (n_linhas, n_linhas), simétrica, com a média das notas nos dois sentidos.

    Raises:
        ValueError: Se não houver listas, se as listas tiverem números de linhas diferentes ou se
            n_edges não for positivo.

    Note:
        - O RRF usa só as posições. Dispensa calibrar a escala das similaridades de cada
          representação.
        - Com uma só lista, o grafo serve de base para medir o efeito da fusão.
    """
    if not rankings:
        raise ValueError("rankings está vazio. Informe ao menos uma lista de vizinhos.")
    n_rows = {ranking.shape[0] for ranking in rankings}
    if len(n_rows) != 1:
        raise ValueError(f"As listas têm números de linhas diferentes: {sorted(n_rows)}.")
    if n_edges < 1:
        raise ValueError(f"n_edges deve ser positivo; recebido {n_edges}.")
    n = n_rows.pop()
    rows, cols, scores = [], [], []
    for ranking in rankings:
        depth = ranking.shape[1]
        rows.append(np.repeat(np.arange(n), depth))
        cols.append(ranking.ravel())
        scores.append(np.tile(1 / (rrf_k + np.arange(1, depth + 1)), n))
    fused = sparse.csr_matrix(
        (np.concatenate(scores), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    fused.sum_duplicates()
    fused.sort_indices()
    kept_rows, kept_cols, kept_scores = [], [], []
    for i in range(n):
        start, stop = fused.indptr[i], fused.indptr[i + 1]
        # Ordem estável sobre índices crescentes: em empate, prevalece o menor índice.
        order = np.argsort(-fused.data[start:stop], kind="stable")[:n_edges]
        kept_rows.append(np.full(len(order), i))
        kept_cols.append(fused.indices[start:stop][order])
        kept_scores.append(fused.data[start:stop][order])
    kept = sparse.csr_matrix(
        (np.concatenate(kept_scores), (np.concatenate(kept_rows), np.concatenate(kept_cols))),
        shape=(n, n),
    )
    return ((kept + kept.T) / 2).tocsr()


def run_spectral(graph: sparse.spmatrix, k: int, seed: int = SEED) -> np.ndarray:
    """Agrupa os nós de um grafo com agrupamento espectral.

    Segue o SpectralClustering do scikit-learn com assign_labels="cluster_qr": os k autovetores
    de maior autovalor da afinidade normalizada D^(-1/2) A D^(-1/2), divididos pela raiz do
    grau, e a atribuição dos grupos por cluster_qr.

    Args:
        graph: Matriz de afinidade simétrica e não negativa, sem nós isolados.
        k: Número de grupos.
        seed: Semente do vetor inicial do cálculo dos autovetores.

    Returns:
        Grupo de cada nó, com valores inteiros de 0 a k - 1.

    Raises:
        ValueError: Se algum nó não tiver arestas.

    Note:
        - Os maiores autovetores da afinidade normalizada são os menores do laplaciano
          normalizado. O cálculo direto, com eigsh(which="LA"), evita a inversão com
          deslocamento do scikit-learn, lenta em grafos grandes.
        - cluster_qr atribui os grupos sem k-means. Não depende de reinícios aleatórios.
    """
    degree = np.asarray(graph.sum(axis=1)).ravel()
    if (degree <= 0).any():
        raise ValueError("O grafo tem nós sem arestas.")
    scale = sparse.diags(1 / np.sqrt(degree))
    normalized = scale @ graph @ scale
    v0 = np.random.default_rng(seed).uniform(-1, 1, graph.shape[0])
    _, vectors = eigsh(normalized, k=k, which="LA", v0=v0)
    return _cluster_qr(vectors / np.sqrt(degree)[:, None])


def _cluster_qr(vectors: np.ndarray) -> np.ndarray:
    """Atribui cada linha a um grupo pela fatoração QR com pivoteamento.

    Reproduz sklearn.cluster._spectral.cluster_qr.
    """
    k = vectors.shape[1]
    _, _, pivots = qr(vectors.T, pivoting=True)
    left, _, right = svd(vectors[pivots[:k], :].T)
    return np.abs(vectors @ (left @ right.conj())).argmax(axis=1)


def assignments_table(preds: Mapping[str, np.ndarray], documents: np.ndarray) -> pd.DataFrame:
    """Monta a tabela das atribuições de grupo de cada documento.

    Args:
        preds: Grupo de cada documento, indexado pelo nome da representação.
        documents: Índice de cada documento, na ordem das linhas de load_documents.

    Returns:
        Tabela com a coluna document e uma coluna int64 por representação, na ordem de
        preds.

    Raises:
        ValueError: Se algum agrupamento tiver tamanho diferente de documents ou rótulos que
            não sejam inteiros.

    Note:
        - A tabela serve para gravar as atribuições em CSV para a avaliação.
    """
    index = np.asarray(documents, dtype=np.int64)
    columns = {"document": index}
    for name, labels in preds.items():
        values = np.asarray(labels)
        if len(values) != len(index):
            raise ValueError(
                f"O agrupamento {name} tem {len(values)} linhas; esperado {len(index)}."
            )
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"O agrupamento {name} não tem rótulos inteiros: {values.dtype}.")
        columns[name] = values.astype(np.int64)
    return pd.DataFrame(columns)


def best_k_table(sweeps: Mapping[str, pd.DataFrame], n_areas: int) -> pd.DataFrame:
    """Resume a varredura de k de cada representação.

    Args:
        sweeps: Resultado de silhouette_sweep, indexado pelo nome da representação.
        n_areas: Número de áreas, usado apenas para comparação.

    Returns:
        Tabela com uma linha por representação, na ordem de sweeps, e as colunas:
        - "representation": nome da representação.
        - "best_k": k de maior silhueta. Em empate, o menor k.
        - "best_silhouette": silhueta no best_k.
        - "silhouette_at_n_areas": silhueta em k = n_areas, ou NaN fora da varredura.
        - "n_areas": número de áreas.

    Raises:
        ValueError: Se alguma varredura estiver vazia.

    Note:
        - Não usa rótulos. O número de áreas não interfere na escolha de best_k.
    """
    rows = []
    for name, sweep in sweeps.items():
        if sweep.empty:
            raise ValueError(f"A varredura de {name} está vazia.")
        best_silhouette = sweep["silhouette"].max()
        best_k = sweep.loc[sweep["silhouette"] == best_silhouette, "k"].min()
        at_n_areas = sweep.loc[sweep["k"] == n_areas, "silhouette"]
        rows.append(
            {
                "representation": name,
                "best_k": int(best_k),
                "best_silhouette": float(best_silhouette),
                "silhouette_at_n_areas": float(at_n_areas.iloc[0]) if len(at_n_areas) else np.nan,
                "n_areas": int(n_areas),
            }
        )
    columns = ["representation", "best_k", "best_silhouette", "silhouette_at_n_areas", "n_areas"]
    return pd.DataFrame(rows, columns=columns)


def sweep_table(sweeps: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Reúne as varreduras de k em uma única tabela, em formato longo.

    Args:
        sweeps: Resultado de silhouette_sweep, indexado pelo nome da representação.

    Returns:
        Tabela com as colunas representation, k e silhouette, ordenada pela ordem de sweeps
        e, em cada representação, por k.

    Note:
        - A tabela serve para gravar a silhueta por k em CSV e para retomar a varredura.
    """
    columns = ["representation", "k", "silhouette"]
    frames = [
        sweep.sort_values("k", kind="stable").assign(representation=name)[columns]
        for name, sweep in sweeps.items()
    ]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def completed_sweeps(
    table: pd.DataFrame,
    names: Iterable[str],
    k_values: Iterable[int] = K_RANGE,
) -> dict[str, pd.DataFrame]:
    """Recupera as varreduras completas de uma tabela gravada por sweep_table.

    Args:
        table: Tabela com as colunas representation, k e silhouette.
        names: Representações procuradas, na ordem do resultado.
        k_values: Valores de k que uma varredura completa contém.

    Returns:
        Varredura de cada representação completa, no formato de silhouette_sweep e ordenada
        por k. Representações ausentes ou incompletas ficam de fora.

    Note:
        - Permite retomar a varredura sem refazer as representações já concluídas.
    """
    expected = {int(k) for k in k_values}
    sweeps = {}
    for name in names:
        rows = table.loc[table["representation"] == name, ["k", "silhouette"]]
        if set(rows["k"].astype(int)) == expected and len(rows) == len(expected):
            sweep = rows.sort_values("k", kind="stable").reset_index(drop=True)
            sweeps[name] = sweep.astype({"k": "int64", "silhouette": "float64"})
    return sweeps
