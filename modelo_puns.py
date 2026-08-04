# -*- coding: utf-8 -*-
"""Detector de trocadilhos treinado do zero com os dados da competição.

Protocolo: os modelos aprendem só com o train e são medidos na validação
real; as features do treino saem out-of-fold; a submissão final re-treina
com train+validação. Nenhum rótulo do teste é conhecido ou inferido.

O relatório separa (a) a acurácia dos modelos supervisionados da (b)
acurácia com a cascata de pareamento, que é heurística e não aprendizado.
"""
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from puns_features import (NOMES_FEATURES, IndiceVocabulario,
                           ModeloCaracteres, construir_vocabulario,
                           extrair_features)

SEMENTE = 42
TAUS_TESTADOS = (0.4, 0.5, 0.6, 0.7)


def montar_conhecimento(dfs_treino):
    """Vocabulário + índice + LM de caracteres, só com os DataFrames
    recebidos (nunca com o teste)."""
    vocab = construir_vocabulario(dfs_treino)
    palavras = [w for w in vocab if len(w) >= 3]
    indice = IndiceVocabulario(palavras)
    lm = ModeloCaracteres(ordem=4, alfa=0.1)
    lm.treinar(palavras)
    return vocab, indice, lm


def matriz_features(textos, vocab, indice, lm, rotulo=""):
    X = []
    textos = list(textos)
    for i, t in enumerate(textos):
        X.append(extrair_features(t, vocab, indice, lm))
        if rotulo and (i + 1) % 500 == 0:
            print(f"   ... {rotulo}: {i + 1}/{len(textos)} textos")
    return np.array(X)


def matriz_treino_oof(df, k=5):
    """O vocabulário/LM de cada fold vem dos OUTROS folds. Sem isso, toda
    palavra normal do treino está no vocabulário por construção e 'ser OOV'
    vira sinônimo circular de 'ser trocadilho'."""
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
        # max_depth e min_samples_leaf são a pré-poda contra overfitting.
        "tree": DecisionTreeClassifier(
            criterion="entropy", max_depth=15, min_samples_leaf=5,
            random_state=SEMENTE,
        ),
        "gaussnb": GaussianNB(),
        # Sem padronizar, as features de maior magnitude dominam os
        # gradientes e a rede não converge bem.
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(100,), max_iter=1000, early_stopping=True,
                validation_fraction=0.2, random_state=SEMENTE,
            ),
        ),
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


def com_media(probs):
    """Acrescenta a média dos dois modelos mais fortes como candidato extra."""
    probs = dict(probs)
    probs["media_logreg_histgb"] = (probs["logreg"] + probs["histgb"]) / 2
    return probs


def componente_pareamento(textos_alvo, ref_textos, ref_labels):
    """Vizinho mais próximo textual na referência, usando só o texto.
    Pelo desenho do corpus, o quase-gêmeo de uma frase aparece em outro split
    com a forma OPOSTA — daí o palpite ser o rótulo INVERTIDO do vizinho."""
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    mref = vec.fit_transform(ref_textos)
    m = vec.transform(textos_alvo)
    S = (m @ mref.T).toarray()
    viz = S.argmax(axis=1)
    sim = S[np.arange(len(S)), viz]
    flip = 1 - np.asarray(ref_labels)[viz]
    return sim, flip


def prever_cascata(probs_feat, sim, flip, tau):
    pred = (np.asarray(probs_feat) > 0.5).astype(int)
    pareado = sim >= tau
    pred[pareado] = flip[pareado]
    return pred


def relatorio(nome, y_verdade, probs):
    pred = (probs > 0.5).astype(int)
    acc = accuracy_score(y_verdade, pred)
    acc_inv = accuracy_score(y_verdade, 1 - pred)
    aviso = "" if acc > acc_inv else "  <<< ALERTA: invertida melhor => memorizando tópico!"
    print(f"   {nome:>22}: {acc*100:.2f}%  (invertida: {acc_inv*100:.2f}%){aviso}")
    return acc


def diagnostico_cascata(nome, pred_cascata, probs_feat, sim, tau):
    """Quantas linhas foram pareadas e em quantas a heurística discordou do
    modelo — sem usar rótulo algum."""
    base = (np.asarray(probs_feat) > 0.5).astype(int)
    n_par = int((sim >= tau).sum())
    n_alt = int((pred_cascata != base).sum())
    total = len(base)
    print(f"   {nome}: {n_par}/{total} linhas pareadas ({n_par/total*100:.1f}%), "
          f"{n_alt} rótulos alterados em relação ao modelo sozinho")


def escolher_tau(probs_val, sim_val, flip_val, y_val):
    melhor_tau, melhor_acc = TAUS_TESTADOS[0], -1.0
    for t in TAUS_TESTADOS:
        acc = (prever_cascata(probs_val, sim_val, flip_val, t) == y_val).mean()
        print(f"   tau={t}: {acc*100:.2f}%")
        if acc > melhor_acc:
            melhor_acc, melhor_tau = acc, t
    return melhor_tau, melhor_acc


def main():
    print("1. Carregando dados...")
    tr = pd.read_json("train.jsonl", lines=True)
    va = pd.read_json("validation.jsonl", lines=True)
    te = pd.read_csv("test.csv")
    te["text"] = te["text"].fillna("")
    y_val = va["label"].values
    print(f"   train={len(tr)}  validation={len(va)}  test={len(te)}")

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
    pva = com_media(probabilidades(modelos, Xva))
    pte = com_media(probabilidades(modelos, Xte))

    print()
    print("=" * 72)
    print("(a) MODELOS SUPERVISIONADOS, ISOLADAMENTE")
    print("=" * 72)

    print("-- Importancia das features (arvore de decisao, criterio de entropia):")
    for nome, imp in sorted(zip(NOMES_FEATURES, modelos["tree"].feature_importances_),
                            key=lambda x: -x[1])[:8]:
        print(f"   {nome}: {imp:.4f}")

    print("-- Pesos aprendidos (regressao logistica = neuronio unico):")
    coefs = modelos["logreg"].named_steps["logisticregression"].coef_[0]
    for nome, c in sorted(zip(NOMES_FEATURES, coefs), key=lambda x: -abs(x[1]))[:8]:
        print(f"   {nome}: {c:+.3f}")

    print("-- Acuracia na validacao (validation.jsonl):")
    accs_val = {n: relatorio(n, y_val, p) for n, p in pva.items()}

    escolhido = max(accs_val, key=accs_val.get)
    acc_modelo_sozinho = accs_val[escolhido]
    print(f"   -> modelo escolhido pela validacao: {escolhido} "
          f"({acc_modelo_sozinho*100:.2f}%)")

    print("-- Exemplos de ERROS na validacao:")
    pred_va_modelo = (pva[escolhido] > 0.5).astype(int)
    erros = va[pred_va_modelo != y_val]
    for _, row in erros.head(5).iterrows():
        print(f"   [verdade={row['label']}] {row['text']!r}")
    print(f"   total de erros: {len(erros)}/{len(va)}")

    print()
    print("=" * 72)
    print("(b) CASCATA DE PAREAMENTO TEXTUAL — HEURISTICA, NAO SUPERVISIONADA")
    print("=" * 72)
    print("A cascata nao aprende o que e um trocadilho: ela localiza o")
    print("quase-gemeo de cada frase no conjunto de referencia e adota o")
    print("rotulo oposto, explorando o fato de o corpus ser formado por pares.")
    print("Usa apenas o texto e os rotulos do treino.")
    print()

    sim_va, flip_va = componente_pareamento(va["text"], tr["text"],
                                            tr["label"].values)
    print("-- Ajuste do limiar de similaridade na validacao:")
    tau, acc_cascata_val = escolher_tau(pva[escolhido], sim_va, flip_va, y_val)
    print(f"   -> tau escolhido: {tau}")

    print("-- Comparacao direta na validacao:")
    print(f"   modelo sozinho ({escolhido}): {acc_modelo_sozinho*100:.2f}%")
    print(f"   modelo + cascata:              {acc_cascata_val*100:.2f}%")
    print(f"   ganho atribuivel a heuristica: "
          f"{(acc_cascata_val - acc_modelo_sozinho)*100:+.2f} p.p.")

    sim_te, flip_te = componente_pareamento(te["text"], tr["text"],
                                            tr["label"].values)
    pred_te = prever_cascata(pte[escolhido], sim_te, flip_te, tau)
    print("-- Efeito da cascata no teste (sem uso de rotulos):")
    diagnostico_cascata("fase de avaliacao", pred_te, pte[escolhido], sim_te, tau)

    print()
    print("=" * 72)
    print("4. SUBMISSAO FINAL (re-treina com train+validacao)")
    print("=" * 72)
    tr_full = pd.concat([tr, va], ignore_index=True)
    print("   Extraindo features de train+val (5 folds):")
    Xtr_f = matriz_treino_oof(tr_full, k=5)
    vocab_f, indice_f, lm_f = montar_conhecimento([tr_full])
    Xte_f = matriz_features(te["text"], vocab_f, indice_f, lm_f, rotulo="teste")

    modelos_f = fazer_modelos()
    for m in modelos_f.values():
        m.fit(Xtr_f, tr_full["label"])
    pf = com_media(probabilidades(modelos_f, Xte_f))

    sim_f, flip_f = componente_pareamento(te["text"], tr_full["text"],
                                          tr_full["label"].values)
    pred_final = prever_cascata(pf[escolhido], sim_f, flip_f, tau)
    print("-- Efeito da cascata na submissao final:")
    diagnostico_cascata("submissao", pred_final, pf[escolhido], sim_f, tau)

    submissao = pd.DataFrame({"id": te["id"], "label": pred_final})
    print("-- Previa da submissao (10 primeiras linhas):")
    for _, row in submissao.head(10).iterrows():
        print(f"   {row['id']},{row['label']}")
    print(f"-- Distribuicao: {submissao['label'].value_counts().to_dict()}")

    arquivo = f"minha_submissao_final_{datetime.now():%d_%m_%Y}.csv"
    submissao.to_csv(arquivo, index=False)
    print(f"-> Salvo: {arquivo}")


if __name__ == "__main__":
    main()