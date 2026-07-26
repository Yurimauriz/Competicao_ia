# -*- coding: utf-8 -*-
"""Testes de assert puro. Rodar: py test_puns_features.py"""
from puns_features import (
    tokenizar, normalizar, segmentar,
    tem_maiuscula_interna, eh_caixa_alta,
)


def testar_texto():
    assert tokenizar("Onde os piratas armazenam? CD-Rum.") == \
        ["Onde", "os", "piratas", "armazenam", "CD-Rum"]
    assert normalizar("CD-Rum") == "cd-rum"
    perg, resp = segmentar("Qual carro tem TV a cabo? PasSat.")
    assert perg == "Qual carro tem TV a cabo?"
    assert resp.strip() == "PasSat."
    # sem '?': pergunta vazia, resposta = texto inteiro
    perg2, resp2 = segmentar("Um homem matou uma ovelha.")
    assert perg2 == "" and resp2 == "Um homem matou uma ovelha."
    # divide no ULTIMO '?'
    perg3, resp3 = segmentar("Sabe? Sabe mesmo? Sei.")
    assert perg3 == "Sabe? Sabe mesmo?" and resp3.strip() == "Sei."
    assert tem_maiuscula_interna("PaSarrinho")
    assert tem_maiuscula_interna("quéNove")
    assert tem_maiuscula_interna("CD-Rum")
    assert not tem_maiuscula_interna("TV")          # sigla toda maiúscula
    assert not tem_maiuscula_interna("Passarinho")  # capitalização normal
    assert eh_caixa_alta("PAPAI")
    assert not eh_caixa_alta("TV")   # curta demais (sigla comum)
    assert not eh_caixa_alta("Papai")
    print("testar_texto OK")


def testar_distancia():
    from puns_features import distancia_edicao, IndiceVocabulario
    assert distancia_edicao("escondido", "escondido") == 0
    assert distancia_edicao("escondildo", "escondido") == 1   # inserção
    assert distancia_edicao("dormedário", "dromedário") == 2  # troca or<->ro
    assert distancia_edicao("gato", "computador") == 3        # estourou o teto
    vocab = ["escondido", "dromedário", "passarinho", "carta", "manga"]
    ind = IndiceVocabulario(vocab)
    assert ind.dist_minima("escondido") == 0
    assert ind.dist_minima("escondildo") == 1
    assert ind.dist_minima("dormedário") == 2
    assert ind.dist_minima("pasarrinho") == 2   # passarinho: -s, +r
    assert ind.dist_minima("xyzxyzxyz") == 3    # inventada
    print("testar_distancia OK")


def testar_lm():
    from puns_features import ModeloCaracteres
    lm = ModeloCaracteres(ordem=3, alfa=0.1)
    lm.treinar(["casa", "casaco", "casamento", "cascata", "castelo"])
    comum = lm.logprob_media("casa")
    estranha = lm.logprob_media("kzwqt")
    assert comum > estranha, (comum, estranha)
    assert comum <= 0 and estranha <= 0
    print("testar_lm OK")


def testar_vocab_e_features():
    import pandas as pd
    from puns_features import (construir_vocabulario, extrair_features,
                               IndiceVocabulario, ModeloCaracteres,
                               NOMES_FEATURES)
    df = pd.DataFrame({
        "tokens": [["O", "gato", "subiu", "no", "Dormedário", "."],
                   ["O", "gato", "subiu", "no", "dromedário", "."]],
        "labels": [[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0]],
    })
    vocab = construir_vocabulario([df])
    assert "dormedário" not in vocab      # token-trocadilho fica fora
    assert vocab["dromedário"] == 1
    assert vocab["gato"] == 2
    indice = IndiceVocabulario([w for w in vocab if len(w) >= 3])
    lm = ModeloCaracteres(ordem=3)
    lm.treinar([w for w in vocab if len(w) >= 3])
    x_pun = extrair_features("Qual animal dorme? O Dormedário.", vocab, indice, lm)
    x_normal = extrair_features("Qual animal dorme? O dromedário.", vocab, indice, lm)
    assert len(x_pun) == len(NOMES_FEATURES) == len(x_normal)
    feats_pun = dict(zip(NOMES_FEATURES, x_pun))
    feats_norm = dict(zip(NOMES_FEATURES, x_normal))
    assert feats_pun["resp_n_oov"] >= 1
    assert feats_norm["resp_n_oov"] == 0
    assert feats_pun["resp_blend"] == 1      # OOV a 1-2 edições de palavra real
    assert feats_norm["resp_blend"] == 0
    assert feats_pun["resp_caps_interna"] == 0
    y = extrair_features("Que ave deboca? PaSarrinho.", vocab, indice, lm)
    assert dict(zip(NOMES_FEATURES, y))["resp_caps_interna"] == 1
    # frase sem '?' não pode quebrar
    z = extrair_features("Um homem matou uma ovelha.", vocab, indice, lm)
    assert len(z) == len(NOMES_FEATURES)
    print("testar_vocab_e_features OK")


def testar_estranheza():
    import pandas as pd
    from puns_features import (construir_vocabulario, estranheza_lado,
                               IndiceVocabulario, ModeloCaracteres)
    df = pd.DataFrame({
        "tokens": [["O", "gato", "subiu", "no", "dromedário", "cansado", "."]],
        "labels": [[0, 0, 0, 0, 0, 0, 0]],
    })
    vocab = construir_vocabulario([df])
    indice = IndiceVocabulario([w for w in vocab if len(w) >= 3])
    lm = ModeloCaracteres(ordem=3)
    lm.treinar([w for w in vocab if len(w) >= 3])
    lado_pun = "O Dormedário subiu cansado."
    lado_normal = "O dromedário subiu cansado."
    s_pun = estranheza_lado(lado_pun, lado_normal, vocab, indice, lm)
    s_normal = estranheza_lado(lado_normal, lado_pun, vocab, indice, lm)
    assert s_pun > s_normal, (s_pun, s_normal)
    # sem palavras exclusivas -> 0
    assert estranheza_lado("O gato subiu.", "O gato subiu.", vocab, indice, lm) == 0.0
    print("testar_estranheza OK")


def testar_cascata():
    import numpy as np
    from modelo_puns import componente_pareamento, parear_mutuos
    ref = ["Qual é o animal mais antigo? A zebra, porque é em preto e branco.",
           "O que o pato disse para a pata? Vem quá!",
           "Por que o livro foi ao médico? Porque estava com dor na lombada."]
    ref_labels = [1, 1, 0]
    # alvo 0 = quase-gêmeo do ref 0 (uma palavra trocada) -> flip do label 1 -> 0
    alvo = ["Qual é o animal mais antigo? A zebra, porque é em preto e cinza.",
            "Texto completamente diferente sem nenhuma relação alguma."]
    sim, flip = componente_pareamento(alvo, ref, ref_labels)
    assert sim[0] > 0.5 and flip[0] == 0
    assert sim[1] < 0.3
    # pares mútuos: 0<->1 são o melhor um do outro com sim alta; 2 fica de fora
    S = np.array([[0.0, 0.9, 0.1],
                  [0.9, 0.0, 0.2],
                  [0.1, 0.2, 0.0]])
    assert parear_mutuos(S, 0.5) == [(0, 1)]
    assert parear_mutuos(S, 0.95) == []
    print("testar_cascata OK")


if __name__ == "__main__":
    testar_texto()
    testar_distancia()
    testar_lm()
    testar_vocab_e_features()
    testar_estranheza()
    testar_cascata()
    print("TODOS OS TESTES PASSARAM")
