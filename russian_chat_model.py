#!/usr/bin/env python3
"""Простая русскоязычная чат-модель без внешних зависимостей.

Модель сочетает:
1) Наивный байесовский классификатор намерений.
2) Марковскую цепь (биграммы) для генерации fallback-ответов.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class IntentSample:
    text: str
    intent: str


class SimpleRussianChatModel:
    """Небольшая обучаемая модель для русского чат-бота."""

    def __init__(self, seed: int = 42) -> None:
        self.random = random.Random(seed)
        self.intent_priors: Dict[str, float] = {}
        self.intent_word_counts: Dict[str, Counter] = defaultdict(Counter)
        self.intent_total_words: Dict[str, int] = defaultdict(int)
        self.vocab: set[str] = set()
        self.intent_responses: Dict[str, List[str]] = defaultdict(list)
        self.markov_chain: Dict[str, List[str]] = defaultdict(list)

    def fit(
        self,
        samples: Sequence[IntentSample],
        responses: Dict[str, Sequence[str]],
        markov_corpus: Iterable[str],
    ) -> None:
        if not samples:
            raise ValueError("Нужны тренировочные примеры.")

        intent_counts = Counter(sample.intent for sample in samples)
        total_samples = len(samples)

        for intent, count in intent_counts.items():
            self.intent_priors[intent] = math.log(count / total_samples)

        for sample in samples:
            words = tokenize(sample.text)
            self.intent_word_counts[sample.intent].update(words)
            self.intent_total_words[sample.intent] += len(words)
            self.vocab.update(words)

        for intent, items in responses.items():
            self.intent_responses[intent] = list(items)

        self._build_markov(markov_corpus)

    def _build_markov(self, corpus: Iterable[str]) -> None:
        for text in corpus:
            words = ["<s>"] + tokenize(text) + ["</s>"]
            for first, second in zip(words, words[1:]):
                self.markov_chain[first].append(second)

    def _intent_scores(self, text: str) -> Dict[str, float]:
        words = tokenize(text)
        vocab_size = max(len(self.vocab), 1)
        scores: Dict[str, float] = {}

        for intent, prior_log in self.intent_priors.items():
            score = prior_log
            total_words = self.intent_total_words[intent]
            word_counts = self.intent_word_counts[intent]

            for word in words:
                count = word_counts[word]
                prob = (count + 1) / (total_words + vocab_size)  # Laplace smoothing
                score += math.log(prob)

            scores[intent] = score

        return scores

    def predict_intent(self, text: str) -> Tuple[str, float]:
        scores = self._intent_scores(text)
        if not scores:
            return "fallback", 0.0

        best_intent = max(scores, key=scores.get)
        sorted_scores = sorted(scores.values(), reverse=True)
        confidence = 1.0
        if len(sorted_scores) > 1:
            margin = sorted_scores[0] - sorted_scores[1]
            confidence = max(0.0, min(1.0, margin / 5.0))
        return best_intent, confidence

    def _generate_markov_text(self, max_words: int = 12) -> str:
        word = "<s>"
        out: List[str] = []
        for _ in range(max_words):
            next_words = self.markov_chain.get(word) or ["</s>"]
            next_word = self.random.choice(next_words)
            if next_word == "</s>":
                break
            out.append(next_word)
            word = next_word

        if not out:
            return "Расскажи немного подробнее, пожалуйста."

        sentence = " ".join(out)
        return sentence[:1].upper() + sentence[1:] + "."

    def reply(self, user_text: str) -> str:
        intent, confidence = self.predict_intent(user_text)

        if intent in self.intent_responses and confidence >= 0.15:
            return self.random.choice(self.intent_responses[intent])

        return self._generate_markov_text()


DEFAULT_SAMPLES = [
    IntentSample("привет", "greeting"),
    IntentSample("здравствуй", "greeting"),
    IntentSample("добрый день", "greeting"),
    IntentSample("как дела", "wellbeing"),
    IntentSample("что нового", "wellbeing"),
    IntentSample("как настроение", "wellbeing"),
    IntentSample("кто ты", "identity"),
    IntentSample("что ты умеешь", "identity"),
    IntentSample("чем занимаешься", "identity"),
    IntentSample("пока", "goodbye"),
    IntentSample("до встречи", "goodbye"),
    IntentSample("увидимся", "goodbye"),
]

DEFAULT_RESPONSES = {
    "greeting": [
        "Привет! Рад общению на русском.",
        "Здравствуйте! О чем хотите поговорить?",
    ],
    "wellbeing": [
        "Спасибо, у меня всё хорошо. А у тебя как?",
        "Настроение рабочее и дружелюбное.",
    ],
    "identity": [
        "Я простая локальная ИИ-модель для диалога на русском.",
        "Я учебный чат-бот: отвечаю по шаблонам и чуть-чуть генерирую текст.",
    ],
    "goodbye": [
        "Пока! Обращайся, если захочешь ещё пообщаться.",
        "До встречи! Хорошего дня.",
    ],
}

DEFAULT_CORPUS = [
    "Я люблю говорить по-русски и учиться новым словам",
    "Расскажи мне о своих интересах и любимых темах",
    "Иногда я могу ошибаться но стараюсь быть полезным",
    "Мы можем обсуждать технологии книги музыку и фильмы",
    "Если вопрос сложный я постараюсь ответить простыми словами",
]


def build_default_model(seed: int = 42) -> SimpleRussianChatModel:
    model = SimpleRussianChatModel(seed=seed)
    model.fit(DEFAULT_SAMPLES, DEFAULT_RESPONSES, DEFAULT_CORPUS)
    return model


def chat_cli() -> None:
    print("Простой русскоязычный чат-бот. Напишите 'выход' для завершения.")
    model = build_default_model()
    while True:
        user_text = input("Вы: ").strip()
        if user_text.lower() in {"выход", "exit", "quit"}:
            print("Бот: До встречи!")
            break
        print("Бот:", model.reply(user_text))


if __name__ == "__main__":
    chat_cli()
