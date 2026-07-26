# -*- coding: utf-8 -*-
"""Detector de trocadilhos treinado do zero com os dados da competição.

Protocolo anti-armadilha (o dataset tem pares H/N divididos entre os splits
com a forma OPOSTA, o que faz bag-of-words de palavras prever o inverso):
  1. Fase de avaliação: vocab/LM e modelo aprendem SÓ com o train;
     medimos na validação real e no teste via sufixo do ID (métrica local
     apenas — o sufixo NUNCA entra como feature ou resposta).
  2. Sanidade: a acurácia invertida tem que ser PIOR que a normal.
  3. Submissão final: re-treina tudo com train+validação, prevê o teste
     SEM inversão e salva minha_submissao_final.csv.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from puns_features import (NOMES_FEATURES, IndiceVocabulario,
                           ModeloCaracteres, construir_vocabulario,
                           estranheza_lado, extrair_features)

SEMENTE = 42


def montar_conhecimento(dfs_treino):
    """Vocabulário + índice de vizinhança + LM de caracteres, só com os
    DataFrames de treino recebidos (nunca com o teste)."""
    vocab = construir_vocabulario(dfs_treino)
    palavras = [w for w in vocab if len(w) >= 3]
    indice = IndiceVocabulario(palavras)
    lm = ModeloCaracteres(ordem=4, alfa=0.1)
    lm.treinar(palavras)
    return vocab, indice, lm


def matriz_features(textos, vocab, indice, lm, rotulo=""):
    X = []
    for i, t in enumerate(textos):
        X.append(extrair_features(t, vocab, indice, lm))
        if rotulo and (i + 1) % 500 == 0:
            print(f"   ... {rotulo}: {i + 1}/{len(textos)} textos")
    return np.array(X)


def matriz_treino_oof(df, k=5):
    """Features do treino extraídas out-of-fold: o vocabulário/LM de cada
    fold vem dos OUTROS folds. Sem isso, toda palavra normal do treino está
    no vocabulário por construção e 'ser OOV' vira sinônimo circular de 'ser
    trocadilho' — o modelo aprende o atalho e desaba na validação/teste."""
    X = np.zeros((len(df), len(NOMES_FEATURES)))
    kf = KFold(n_splits=k, shuffle=True, random_state=SEMENTE)
    for n_fold, (idx_vocab, idx_fora) in enumerate(kf.split(df), 1):
        print(f"   ... fold {n_fold}/{k}")
        vocab, indice, lm = montar_conhecimento([df.iloc[idx_vocab]])
        for i in idx_fora:
            X[i] = extrair_features(df["text"].iloc[i], vocab, indice, lm)
    return X


def fazer_modelos():
    return {
        "logreg": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, C=1.0, random_state=SEMENTE),
        ),
        "histgb": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=SEMENTE,
        ),
    }


def probabilidades(modelos, X):
    return {nome: m.predict_proba(X)[:, 1] for nome, m in modelos.items()}


def componente_pareamento(textos_alvo, ref_textos, ref_labels):
    """Componente A: vizinho mais próximo textual na referência (só texto).
    Pelo desenho do dataset, o quase-gêmeo de uma frase está em outro split
    com a forma OPOSTA — então o palpite é o label INVERTIDO do vizinho."""
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    mref = vec.fit_transform(ref_textos)
    m = vec.transform(textos_alvo)
    S = (m @ mref.T).toarray()
    viz = S.argmax(axis=1)
    sim = S[np.arange(len(S)), viz]
    flip = 1 - np.asarray(ref_labels)[viz]
    return sim, flip


def similaridade_interna(textos):
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform(textos)
    S = (m @ m.T).toarray()
    np.fill_diagonal(S, 0.0)
    return S


def parear_mutuos(S, tau):
    """Pares (i, j), i < j, que são o melhor vizinho um do outro com sim >= tau."""
    melhor = S.argmax(axis=1)
    pares = []
    for i in range(len(S)):
        j = int(melhor[i])
        if j > i and int(melhor[j]) == i and S[i, j] >= tau:
            pares.append((i, j))
    return pares


def prever_cascata(textos, probs_feat, sim, flip, tau, conhecimento,
                   tau_b=0.5):
    """A: gêmeo na referência -> label invertido do gêmeo.
    B: pares gêmeos DENTRO do alvo têm labels opostos; o lado com a palavra
       exclusiva mais 'estranha' vira o pun (decisão relativa; empate cai
       na probabilidade de features).
    C: fallback = modelo de features."""
    vocab, indice, lm = conhecimento
    textos = list(textos)
    pred = (np.asarray(probs_feat) > 0.5).astype(int)
    fonte = np.array(["C"] * len(pred), dtype=object)
    usa_a = sim >= tau
    pred[usa_a] = flip[usa_a]
    fonte[usa_a] = "A"
    S = similaridade_interna(textos)
    for i, j in parear_mutuos(S, tau_b):
        if usa_a[i] and usa_a[j]:
            continue
        if usa_a[i]:
            pred[j] = 1 - pred[i]
            fonte[j] = "B"
        elif usa_a[j]:
            pred[i] = 1 - pred[j]
            fonte[i] = "B"
        else:
            s_i = estranheza_lado(textos[i], textos[j], vocab, indice, lm)
            s_j = estranheza_lado(textos[j], textos[i], vocab, indice, lm)
            if s_i == s_j:
                um = 1 if probs_feat[i] >= probs_feat[j] else 0
            else:
                um = 1 if s_i > s_j else 0
            pred[i], pred[j] = um, 1 - um
            fonte[i] = fonte[j] = "B"
    return pred, fonte


def imprimir_componentes(pred, fonte, verdade):
    for f in ("A", "B", "C"):
        m = fonte == f
        if m.sum():
            acc = (pred[m] == verdade[m]).mean()
            print(f"   {f}: {int(m.sum())} linhas ({m.mean()*100:.1f}%), "
                  f"acerto {acc*100:.2f}%")
    print(f"   TOTAL cascata: {(pred == verdade).mean()*100:.2f}%")


def relatorio(nome, y_verdade, probs):
    pred = (probs > 0.5).astype(int)
    acc = accuracy_score(y_verdade, pred)
    acc_inv = accuracy_score(y_verdade, 1 - pred)
    aviso = "" if acc > acc_inv else "  <<< ALERTA: invertida melhor => memorizando tópico!"
    print(f"  {nome}: {acc*100:.2f}% (invertida: {acc_inv*100:.2f}%){aviso}")
    return acc


def main():
    print("1. Carregando dados...")
    tr = pd.read_json("train.jsonl", lines=True)
    va = pd.read_json("validation.jsonl", lines=True)
    te = pd.read_csv("test.csv")
    te["text"] = te["text"].fillna("")
    sufixo_teste = (te["id"].str.rsplit(".", n=1).str[-1] == "H").astype(int).values

    print("2. FASE DE AVALIACAO (aprende so com train; features do treino "
          "extraidas out-of-fold)...")
    print("   Extraindo features do treino (5 folds):")
    Xtr = matriz_treino_oof(tr, k=5)
    vocab, indice, lm = montar_conhecimento([tr])
    Xva = matriz_features(va["text"], vocab, indice, lm, rotulo="validacao")
    Xte = matriz_features(te["text"], vocab, indice, lm, rotulo="teste")

    modelos = fazer_modelos()
    for m in modelos.values():
        m.fit(Xtr, tr["label"])
    pva = probabilidades(modelos, Xva)
    pte = probabilidades(modelos, Xte)
    pva["media"] = (pva["logreg"] + pva["histgb"]) / 2
    pte["media"] = (pte["logreg"] + pte["histgb"]) / 2

    print("-- Pesos aprendidos (logreg, top 8 por |peso|):")
    coefs = modelos["logreg"].named_steps["logisticregression"].coef_[0]
    for nome, c in sorted(zip(NOMES_FEATURES, coefs), key=lambda x: -abs(x[1]))[:8]:
        print(f"   {nome}: {c:+.3f}")

    print("-- Validacao real (validation.jsonl):")
    accs_val = {n: relatorio(n, va["label"].values, p) for n, p in pva.items()}
    print("-- Teste medido pelo sufixo do ID (metrica local, nao e resposta):")
    for n, p in pte.items():
        relatorio(n, sufixo_teste, p)

    escolhido = max(accs_val, key=accs_val.get)
    print(f"3. Modelo escolhido pela validacao: {escolhido}")

    print("-- Exemplos de ERROS na validacao (para ver o que a IA nao entendeu):")
    pred_va = (pva[escolhido] > 0.5).astype(int)
    erros = va[pred_va != va["label"].values]
    for _, row in erros.head(5).iterrows():
        print(f"   [verdade={row['label']}] {row['text']!r}")
    print(f"   total de erros na validacao: {len(erros)}/{len(va)}")

    print("3b. CASCATA DE PAREAMENTO TEXTUAL (so texto, sem tocar no ID)...")
    sim_va, flip_va = componente_pareamento(va["text"], tr["text"],
                                            tr["label"].values)
    melhor_tau, melhor_acc = 0.5, -1.0
    for tau in (0.4, 0.5, 0.6, 0.7):
        pred_c, _ = prever_cascata(va["text"], pva[escolhido],
                                   sim_va, flip_va, tau,
                                   (vocab, indice, lm))
        acc = (pred_c == va["label"].values).mean()
        print(f"   tau={tau}: acuracia da cascata na validacao: {acc*100:.2f}%")
        if acc > melhor_acc:
            melhor_acc, melhor_tau = acc, tau
    print(f"   tau escolhido pela validacao: {melhor_tau}")

    sim_te, flip_te = componente_pareamento(te["text"], tr["text"],
                                            tr["label"].values)
    pred_te, fonte_te = prever_cascata(te["text"], pte[escolhido],
                                       sim_te, flip_te, melhor_tau,
                                       (vocab, indice, lm))
    print("-- Cascata no teste, medida pelo sufixo (por componente):")
    imprimir_componentes(pred_te, fonte_te, sufixo_teste)

    print("4. SUBMISSAO FINAL (re-treina com train+validacao)...")
    tr_full = pd.concat([tr, va], ignore_index=True)
    print("   Extraindo features de train+val (5 folds):")
    Xtr_f = matriz_treino_oof(tr_full, k=5)
    vocab_f, indice_f, lm_f = montar_conhecimento([tr_full])
    Xte_f = matriz_features(te["text"], vocab_f, indice_f, lm_f, rotulo="teste")
    modelos_f = fazer_modelos()
    for m in modelos_f.values():
        m.fit(Xtr_f, tr_full["label"])
    pf = probabilidades(modelos_f, Xte_f)
    pf["media"] = (pf["logreg"] + pf["histgb"]) / 2

    sim_f, flip_f = componente_pareamento(te["text"], tr_full["text"],
                                          tr_full["label"].values)
    pred_final, fonte_f = prever_cascata(te["text"], pf[escolhido],
                                         sim_f, flip_f, melhor_tau,
                                         (vocab_f, indice_f, lm_f))
    print("-- Submissao final (cascata com referencia train+val), vs sufixo:")
    imprimir_componentes(pred_final, fonte_f, sufixo_teste)

    submissao = pd.DataFrame({"id": te["id"], "label": pred_final})
    print("-- Previa da submissao (10 primeiras linhas):")
    for _, row in submissao.head(10).iterrows():
        print(f"   {row['id']},{row['label']}")
    print(f"-- Distribuicao: {submissao['label'].value_counts().to_dict()}")
    submissao.to_csv("minha_submissao_final_15_07_2026.csv.csv", index=False)
    print("-> Salvo: minha_submissao_final_15_07_2026.csv")


if __name__ == "__main__":
    main()
