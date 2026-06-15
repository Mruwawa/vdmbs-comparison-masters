"""LLM judge prompt templates."""

from __future__ import annotations


RETRIEVAL_JUDGE_PROMPT = """\
Jesteś ekspertem oceniającym trafność fragmentów dokumentów
w systemie wyszukiwania semantycznego.

Oceń, czy podany fragment dokumentu jest przydatny do udzielenia
odpowiedzi na pytanie użytkownika.

Pytanie użytkownika:
{question}

Fragment dokumentu:
{chunk}

Zastosuj skalę:
0 - fragment jest całkowicie nieistotny lub wprowadza w błąd,
1 - fragment dotyczy ogólnego tematu, ale nie odnosi się do pytania,
2 - fragment jest luźno powiązany z pytaniem, zawiera nieliczne użyteczne informacje,
3 - fragment jest częściowo związany z pytaniem i zawiera pomocne informacje,
4 - fragment jest trafny i zawiera większość potrzebnych informacji,
5 - fragment jest w pełni trafny i bezpośrednio odpowiada na pytanie.

Zwróć odpowiedź wyłącznie w formacie JSON:
{{
  "score": 0,
  "justification": "krótkie uzasadnienie oceny"
}}
"""


RAG_JUDGE_PROMPT = """\
Jesteś ekspertem oceniającym odpowiedzi generowane przez system RAG.

Oceń odpowiedź modelu na podstawie pytania użytkownika oraz kontekstu,
który został dostarczony do modelu. Nie oceniaj odpowiedzi na podstawie
wiedzy zewnętrznej. Jeżeli odpowiedź zawiera informacje, których nie da
się potwierdzić w kontekście, obniż ocenę kryterium "oparcie_na_kontekscie".

Pytanie użytkownika:
{question}

Kontekst przekazany do modelu:
{context}

Odpowiedź modelu:
{answer}

Oceń każde kryterium w skali 1-5:
1 - bardzo słabo,
2 - słabo,
3 - przeciętnie,
4 - dobrze,
5 - bardzo dobrze.

Kryteria:
- poprawnosc: zgodność odpowiedzi z kontekstem,
- kompletnosc: uwzględnienie najważniejszych informacji,
- oparcie_na_kontekscie: brak nieuzasadnionych twierdzeń spoza kontekstu,
- uzytecznosc: jasność i praktyczna przydatność odpowiedzi.

Zwróć odpowiedź wyłącznie w formacie JSON:
{{
  "poprawnosc": 1,
  "kompletnosc": 1,
  "oparcie_na_kontekscie": 1,
  "uzytecznosc": 1,
  "uzasadnienie": "krótkie uzasadnienie oceny"
}}
"""


def format_retrieval_prompt(question: str, chunk: str) -> str:
    """Return the retrieval judge prompt with placeholders filled in."""
    return RETRIEVAL_JUDGE_PROMPT.format(question=question, chunk=chunk)


def format_rag_prompt(question: str, context: str, answer: str) -> str:
    """Return the RAG judge prompt with placeholders filled in."""
    return RAG_JUDGE_PROMPT.format(question=question, context=context, answer=answer)
