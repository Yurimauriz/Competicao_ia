# -*- coding: utf-8 -*-
"""Funções puras do detector de trocadilhos. Tudo aprendido do corpus da
competição — nenhum recurso externo."""
import math
import re
from collections import Counter, defaultdict

RE_PALAVRA = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][0-9A-Za-zÀ-ÖØ-öø-ÿ]+)*")


def tokenizar(texto):
    """Extrai palavras (mantém hífen/apóstrofo internos), descarta pontuação."""
    return RE_PALAVRA.findall(texto)


def normalizar(palavra):
    return palavra.lower()


def segmentar(texto):
    """Divide no ÚLTIMO '?': (pergunta, resposta). Sem '?': ('', texto)."""
    pos = texto.rfind("?")
    if pos == -1:
        return "", texto
    return texto[: pos + 1], texto[pos + 1 :]


def tem_maiuscula_interna(palavra):
    """Maiúscula fora da 1a posição em palavra que não é sigla (PaSarrinho)."""
    if palavra.isupper():
        return False
    return any(c.isupper() for c in palavra[1:])


def eh_caixa_alta(palavra):
    return len(palavra) >= 3 and palavra.isalpha() and palavra.isupper()


def distancia_edicao(a, b, maximo=2):
    """Levenshtein com teto: retorna maximo+1 assim que não há como ficar <= maximo."""
    if abs(len(a) - len(b)) > maximo:
        return maximo + 1
    anterior = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        atual = [i]
        melhor = i
        for j, cb in enumerate(b, 1):
            custo = 0 if ca == cb else 1
            v = min(anterior[j] + 1, atual[j - 1] + 1, anterior[j - 1] + custo)
            atual.append(v)
            melhor = min(melhor, v)
        if melhor > maximo:
            return maximo + 1
        anterior = atual
    return min(anterior[-1], maximo + 1)


def _delecoes1(palavra):
    """A própria palavra + todas as variantes com 1 caractere deletado."""
    return {palavra} | {palavra[:i] + palavra[i + 1 :] for i in range(len(palavra))}


class IndiceVocabulario:
    """Vizinhança rápida (estilo SymSpell, profundidade 1 nos dois lados).

    Cobre distâncias 0-2 na prática (inclui transposições); pares raros de
    dupla substituição em posições distantes podem escapar — o LM de
    caracteres cobre esses casos.
    """

    def __init__(self, vocab):
        self.vocab = set(vocab)
        self._indice = defaultdict(set)
        for w in self.vocab:
            for v in _delecoes1(w):
                self._indice[v].add(w)

    def dist_minima(self, palavra):
        if palavra in self.vocab:
            return 0
        candidatas = set()
        for v in _delecoes1(palavra):
            candidatas |= self._indice.get(v, set())
        melhor = 3
        for c in candidatas:
            d = distancia_edicao(palavra, c, maximo=2)
            if d < melhor:
                melhor = d
                if melhor == 1:
                    break
        return melhor


class ModeloCaracteres:
    """LM de n-gramas de caracteres com suavização add-alfa, treinado nas
    palavras normais do corpus. Palavras-trocadilho (blends) têm sequências
    de caracteres improváveis -> logprob média mais negativa."""

    def __init__(self, ordem=4, alfa=0.1):
        self.ordem = ordem
        self.alfa = alfa
        self._ngramas = Counter()
        self._contextos = Counter()
        self._charset = set()

    def treinar(self, palavras):
        for w in palavras:
            s = "^" * (self.ordem - 1) + w + "$"
            self._charset.update(s)
            for i in range(self.ordem - 1, len(s)):
                ctx = s[i - self.ordem + 1 : i]
                self._ngramas[ctx + s[i]] += 1
                self._contextos[ctx] += 1

    def logprob_media(self, palavra):
        s = "^" * (self.ordem - 1) + palavra + "$"
        v = max(len(self._charset), 1)
        total = 0.0
        n = 0
        for i in range(self.ordem - 1, len(s)):
            ctx = s[i - self.ordem + 1 : i]
            num = self._ngramas.get(ctx + s[i], 0) + self.alfa
            den = self._contextos.get(ctx, 0) + self.alfa * v
            total += math.log2(num / den)
            n += 1
        return total / max(n, 1)


def construir_vocabulario(dfs):
    """Conta palavras normais: todo token com marcação labels[i] == 0.
    (Nas frases label=0 todos os tokens são normais; nas label=1 os tokens
    do trocadilho têm labels[i] == 1 e ficam de fora.)"""
    contagens = Counter()
    for df in dfs:
        for toks, labs in zip(df["tokens"], df["labels"]):
            for tok, lab in zip(toks, labs):
                if lab == 1:
                    continue
                for p in tokenizar(tok):
                    p = normalizar(p)
                    if p and not p.isdigit():
                        contagens[p] += 1
    return contagens


NOMES_FEATURES = [
    "resp_n_oov", "resp_frac_oov", "resp_blend", "resp_inventada",
    "resp_lp_min", "resp_lp_media", "resp_caps_interna", "resp_caixa_alta",
    "resp_freq_min_log", "resp_n_palavras",
    "ult_oov", "ult_blend", "ult_lp",
    "tudo_n_oov", "tudo_blend", "tudo_lp_min", "tudo_caps_interna",
    "tudo_n_caixa_alta", "tudo_n_palavras",
    "tem_pergunta", "resp_dist_min",
]


def estranheza_lado(texto, texto_outro, vocab, indice, lm):
    """Para um par de textos gêmeos: score de 'estranheza' das palavras que
    SÓ existem em `texto`. No par H/N o lado com o trocadilho tende a ter a
    palavra exclusiva mais estranha (OOV, perto de palavra real, caps, LM)."""
    def palavras_conteudo(t):
        out = {}
        for w in tokenizar(t):
            p = normalizar(w)
            if len(p) >= 3 and not p.isdigit():
                out.setdefault(p, w)
        return out

    meus = palavras_conteudo(texto)
    dele = palavras_conteudo(texto_outro)
    exclusivas = {p: w for p, w in meus.items() if p not in dele}
    if not exclusivas:
        return 0.0
    melhor = -99.0
    for p, w in exclusivas.items():
        oov = vocab.get(p, 0) == 0
        d = indice.dist_minima(p) if oov else 0
        s = (3.0 if oov else 0.0) \
            + (1.0 if oov and d in (1, 2) else 0.0) \
            + (1.5 if tem_maiuscula_interna(w) or eh_caixa_alta(w) else 0.0) \
            - lm.logprob_media(p) / 4.0
        melhor = max(melhor, s)
    return melhor


def _stats_palavras(tokens, vocab, indice, lm):
    stats = []
    for t in tokens:
        p = normalizar(t)
        if len(p) < 3 or p.isdigit():
            continue
        freq = vocab.get(p, 0)
        dist = 0 if freq > 0 else indice.dist_minima(p)
        stats.append({
            "oov": 1.0 if freq == 0 else 0.0,
            "dist": float(dist),
            "blend": 1.0 if freq == 0 and dist in (1, 2) else 0.0,
            "inventada": 1.0 if freq == 0 and dist >= 3 else 0.0,
            "lp": lm.logprob_media(p),
            "caps": 1.0 if tem_maiuscula_interna(t) else 0.0,
            "alta": 1.0 if eh_caixa_alta(t) else 0.0,
            "freq_log": math.log1p(freq),
        })
    return stats


def extrair_features(texto, vocab, indice, lm):
    pergunta, resposta = segmentar(texto)
    toks_tudo = tokenizar(texto)
    toks_resp = tokenizar(resposta) or toks_tudo
    s_resp = _stats_palavras(toks_resp, vocab, indice, lm)
    s_tudo = _stats_palavras(toks_tudo, vocab, indice, lm)

    def agrega(s):
        if not s:
            return {"n_oov": 0.0, "frac_oov": 0.0, "blend": 0.0,
                    "inventada": 0.0, "lp_min": 0.0, "lp_media": 0.0,
                    "caps": 0.0, "alta": 0.0, "freq_min_log": 0.0,
                    "n": 0.0, "dist_min": 3.0}
        return {
            "n_oov": sum(w["oov"] for w in s),
            "frac_oov": sum(w["oov"] for w in s) / len(s),
            "blend": max(w["blend"] for w in s),
            "inventada": max(w["inventada"] for w in s),
            "lp_min": min(w["lp"] for w in s),
            "lp_media": sum(w["lp"] for w in s) / len(s),
            "caps": max(w["caps"] for w in s),
            "alta": max(w["alta"] for w in s),
            "freq_min_log": min(w["freq_log"] for w in s),
            "n": float(len(s)),
            "dist_min": min((w["dist"] for w in s if w["oov"]), default=0.0),
        }

    r = agrega(s_resp)
    t = agrega(s_tudo)
    ult = s_resp[-1] if s_resp else None
    return [
        r["n_oov"], r["frac_oov"], r["blend"], r["inventada"],
        r["lp_min"], r["lp_media"], r["caps"], r["alta"],
        r["freq_min_log"], r["n"],
        (ult["oov"] if ult else 0.0), (ult["blend"] if ult else 0.0),
        (ult["lp"] if ult else 0.0),
        t["n_oov"], t["blend"], t["lp_min"], t["caps"],
        sum(w["alta"] for w in s_tudo), t["n"],
        1.0 if pergunta else 0.0, r["dist_min"],
    ]
