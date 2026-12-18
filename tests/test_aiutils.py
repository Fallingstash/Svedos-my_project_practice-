import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openai import OpenAIError

from utils import aiutils
from utils.aiutils import AIRequestError
from utils.config import MODEL
from utils.intent_memory import update_intent_memory


class ProviderError(OpenAIError):
    def __init__(self, status_code):
        super().__init__("provider error")
        self.status_code = status_code
        self.body = {
            "error": {
                "code": "model_unavailable",
                "message": "model unavailable",
            }
        }


def response_with_content(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


class SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


class AIRequestTests(unittest.TestCase):
    def setUp(self):
        model_limit_patcher = patch.object(
            aiutils,
            "_model_context_window",
            return_value=8192,
        )
        model_limit_patcher.start()
        self.addCleanup(model_limit_patcher.stop)

    def test_chat_messages_preserve_full_history_order(self):
        history = [
            {"role": "user", "content": "oldest " + "x" * 8000},
            {"role": "assistant", "content": "middle"},
            {"role": "system", "content": "internal notice"},
            {"role": "user", "content": "latest"},
        ]

        messages = aiutils.get_chat_messages("system", "question", history)

        self.assertEqual(messages[1]["content"], history[0]["content"])
        self.assertEqual(
            [message["content"] for message in messages[1:-1]],
            [
                message["content"]
                for message in history
                if message["role"] in {"user", "assistant"}
            ],
        )
        self.assertEqual(messages[-1]["content"], "question")
        self.assertEqual(
            [message["role"] for message in messages].count("system"),
            1,
        )

    def test_welcome_message_is_not_sent_to_ai_context(self):
        history = [
            {
                "role": "assistant",
                "content": "Привет! Я OwnFlow.",
                "_svedos_welcome": True,
            },
            {"role": "assistant", "content": "Предыдущий ответ"},
        ]

        messages = aiutils.get_chat_messages("system", "question", history)

        self.assertEqual(
            [message["content"] for message in messages],
            ["system", "Предыдущий ответ", "question"],
        )

    def test_strict_prompt_includes_structured_dsp_metrics_once(self):
        state = SessionState(attachedmetrics=[])
        diagnostics = {}
        with patch.object(aiutils.st, "session_state", state):
            system_prompt, user_prompt = aiutils.get_strict_prompt(
                question="Как улучшить трек?",
                genre_name="Рэп",
                structured_metrics={
                    "analysis_algorithm_version": "v3",
                    "sources": {
                        "master": {
                            "file_name": "master.wav",
                            "file_id": "abc123",
                            "metrics": {
                                "loudness": -12.0,
                                "frequency_bands_db": {
                                    "low_20_250_hz": -25.5,
                                    "mid_250_2000_hz": -30.0,
                                    "high_2000_16000_hz": -35.2,
                                },
                                "segment_analyses": [
                                    {"name": "verse", "loudness": -13.0}
                                ],
                            },
                        }
                    },
                },
                context_diagnostics=diagnostics,
            )
        prompt = system_prompt + user_prompt

        self.assertIn('"analysis_algorithm_version":"v3"', prompt)
        self.assertIn('"frequency_bands_db"', prompt)
        self.assertIn('"segment_analyses"', prompt)
        self.assertEqual(prompt.count('"frequency_bands_db"'), 1)
        self.assertEqual(prompt.count('"loudness":'), 2)
        self.assertEqual(diagnostics["latest_question"], "Как улучшить трек?")
        self.assertIn('"frequency_bands_db"', diagnostics["dsp_context"])

    def test_prompt_requests_interpretation_instead_of_metric_dump(self):
        state = SessionState(attachedmetrics=[])
        with patch.object(aiutils.st, "session_state", state):
            system_prompt, _ = aiutils.get_strict_prompt(
                question="Почему вокал теряется?",
                genre_name="Рэп",
                structured_metrics={"sources": {"master": {"metrics": {}}}},
            )

        self.assertIn("не перепечатывай", system_prompt)
        self.assertIn("отделяй измеренный факт от гипотезы", system_prompt)
        self.assertIn("один главный следующий эксперимент", system_prompt)
        self.assertIn("уже испробованный или отвергнутый совет", system_prompt)

    def test_prompt_guides_exploration_when_user_cannot_name_a_problem(self):
        state = SessionState(attachedmetrics=[])
        with patch.object(aiutils.st, "session_state", state):
            system_prompt, user_prompt = aiutils.get_strict_prompt(
                question="Не могу сформулировать, что не так",
                genre_name="Рэп",
                structured_metrics={"sources": {}},
                has_prior_assistant=True,
            )

        self.assertIn("помоги ему исследовать звук", system_prompt)
        self.assertIn("историю диалога", system_prompt)
        self.assertIn("назначенные ролям аудиофайлы", system_prompt)
        self.assertIn("затем задай один", system_prompt)
        self.assertIn("не делай вид", system_prompt)
        self.assertIn("Отделяй то, что сообщил пользователь", system_prompt)
        self.assertIn("не требуй сформулировать причину", system_prompt)
        self.assertIn("Задай один короткий вопрос", system_prompt)
        self.assertIn("и не задавай", system_prompt)
        self.assertIn("не задавай вопрос", system_prompt)
        self.assertIn("«что именно не так?»", system_prompt)
        self.assertIn("не повторяй тот же вопрос", system_prompt)
        self.assertIn("Не задавай абстрактный вопрос", system_prompt)
        self.assertIn("Вместо этого предложи одно конкретное", system_prompt)
        self.assertIn("не назначай технические", system_prompt)
        self.assertIn("не перечисляй инструменты даже как примеры", system_prompt)
        self.assertIn("не здоровайся заново", system_prompt)
        self.assertIn("Не могу сформулировать, что не так", user_prompt)

    def test_abandoned_request_remains_saved_but_is_excluded_from_ai_context(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        history = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {
                "role": "user",
                "content": "Impossible oversized request",
                "_svedos_ai_request": {
                    "id": "request-abandoned",
                    "status": "abandoned",
                },
            },
        ]
        with patch.object(aiutils.st, "session_state", state):
            messages, _ = aiutils._messages_with_context_summary(
                SimpleNamespace(),
                "system prompt",
                "New question",
                history,
                8192,
            )

        self.assertIn("Impossible oversized request", history[2]["content"])
        self.assertNotIn(
            "Impossible oversized request",
            [message["content"] for message in messages],
        )
        self.assertEqual(messages[-1]["content"], "New question")
        self.assertTrue(
            all("_svedos_abandoned" not in message for message in messages)
        )
        direct_messages = aiutils.get_chat_messages(
            "system prompt",
            "New question",
            history,
        )
        self.assertNotIn(
            "Impossible oversized request",
            [message["content"] for message in direct_messages],
        )

    def test_followup_messages_keep_prior_turns_and_only_use_one_current_question(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        history = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first recommendation"},
            {"role": "system", "content": "internal notice"},
            {"role": "user", "content": "follow-up"},
        ]
        with patch.object(aiutils.st, "session_state", state):
            messages, _ = aiutils._messages_with_context_summary(
                SimpleNamespace(),
                "system prompt",
                "follow-up",
                aiutils.history_before_pending_question(
                    history,
                    "follow-up",
                ),
                8192,
            )

        self.assertEqual(
            [message["content"] for message in messages],
            [
                "system prompt",
                "first question",
                "first recommendation",
                "follow-up",
            ],
        )
        self.assertEqual(
            len(
                [
                    message
                    for message in messages
                    if message["role"] == "user"
                    and message["content"] == "follow-up"
                ]
            ),
            1,
        )

    def test_primary_model_is_tried_before_fallback(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: response_with_content(
                        kwargs["model"]
                    )
                )
            )
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ):
            answer = aiutils.request_ai_response("system", "question")

        self.assertEqual(answer, MODEL)

    def test_model_error_falls_back_and_exhaustion_is_an_error(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == MODEL:
                raise ProviderError(404)
            return response_with_content("fallback answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ):
            answer = aiutils.request_ai_response("system", "question")

        self.assertEqual(answer, "fallback answer")
        self.assertEqual(calls, [MODEL, "fallback-model"])

    def test_context_budget_tracks_the_model_actually_used_after_fallback(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            if kwargs["model"] == MODEL:
                raise ProviderError(404)
            return response_with_content("fallback answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        limits = {MODEL: 4096, "fallback-model": 8192}
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils,
            "get_client",
            return_value=client,
        ), patch.object(
            aiutils,
            "_model_context_window",
            side_effect=lambda model: limits.get(model),
        ), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ):
            answer = aiutils.request_ai_response("system", "question")

        self.assertEqual(answer, "fallback answer")
        self.assertEqual([call["model"] for call in calls], [MODEL, "fallback-model"])
        self.assertEqual(
            state.last_ai_metadata["context_budget"]["model_context_limit"],
            8192,
        )

    def test_empty_responses_do_not_look_like_successful_answers(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: response_with_content("")
                )
            )
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            [],
        ):
            with self.assertRaisesRegex(AIRequestError, "пустой ответ"):
                aiutils.request_ai_response("system", "question")

    def test_malformed_provider_choice_uses_fallback_instead_of_crashing(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == MODEL:
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop")]
                )
            return response_with_content("valid fallback answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ), patch.object(
            aiutils,
            "_model_context_window",
            return_value=8192,
        ):
            answer = aiutils.request_ai_response(
                "system",
                "question",
                [
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier answer"},
                ],
                context_diagnostics={
                    "dsp_context": '{"sources":{"master":{"metrics":{"loudness":-12}}}}',
                    "latest_question": "question",
                },
            )

        self.assertEqual(answer, "valid fallback answer")
        self.assertEqual(calls, [MODEL, "fallback-model"])

    def test_attached_metrics_are_included_only_from_request_snapshot(self):
        state = SessionState(attachedmetrics=["Стерео-ширина"])
        attachment = {
            "analysis_algorithm_version": "v2",
            "selected_metrics": ["Громкость (LUFS)"],
            "metric_units": {"loudness": "LUFS-I"},
            "sources": {
                "master": {
                    "file_name": "mix.wav",
                    "file_id": "sha256-id",
                    "metrics": {"loudness": -12.0},
                }
            },
        }
        with patch.object(aiutils.st, "session_state", state):
            _, prompt = aiutils.get_strict_prompt(
                question="Что улучшить?",
                genre_name="Рэп",
                structured_metrics={
                    "sources": {
                        "master": {
                            "metrics": {"loudness": -12.0},
                        }
                    }
                },
                attached_metrics_snapshot=attachment,
            )

        self.assertIn('"selected_metrics":["Громкость (LUFS)"]', prompt)
        self.assertNotIn("Стерео-ширина", prompt)

    def test_prompt_blocks_unsupported_band_reference_and_master_channel_claims(self):
        system_prompt, user_prompt = aiutils.get_strict_prompt(
            question="Что изменить?",
            genre_name="Рэп",
            structured_metrics={
                "metric_units": {
                    "frequency_bands_db": "dB by frequency band",
                    "crest_factor": "dB",
                },
                "sources": {
                    "master": {
                        "metrics": {
                            "crest_factor": 8.0,
                            "top_peaks": [[220.0, -4.0]],
                        }
                    }
                },
            },
        )
        prompt = system_prompt + user_prompt

        self.assertIn(
            "измерение существует, только если ключ",
            prompt,
        )
        self.assertIn("не утверждай, что полоса слабее/сильнее", prompt)
        self.assertIn("а не энергия целой полосы", prompt)
        self.assertIn("Crest Factor описывает", prompt)
        self.assertIn("Если доступен только мастер", prompt)
        self.assertIn("Не передано измеренное сравнение", prompt)

    def test_reply_language_follows_latest_message_without_false_language_match(self):
        self.assertEqual(
            aiutils._requested_response_language("How can I improve the bass?"),
            "English",
        )
        self.assertEqual(
            aiutils._requested_response_language("что слышно на треке?"),
            "Russian",
        )
        self.assertEqual(
            aiutils._requested_response_language(
                "Answer in Spanish: what can I improve?"
            ),
            "Spanish",
        )
        self.assertEqual(
            aiutils._response_language_instruction("Answer in Spanish"),
            "Respond in Spanish.",
        )
        self.assertEqual(
            aiutils._requested_response_language("¿Qué debería cambiar?"),
            None,
        )

    def test_all_metrics_report_uses_available_values_and_reports_zero_segments(self):
        metrics = {
            "analysis_algorithm_version": "2",
            "analysis_mode": "master",
            "metric_units": {
                "max_peak_db": "dBFS, sample peak",
                "true_peak_db": "dBTP, 4x oversampling estimate",
            },
            "sources": {
                "master": {
                    "file_name": "mix.wav",
                    "file_id": "abcd1234",
                    "metrics": {
                        "max_peak_db": -0.02,
                        "true_peak_db": 0.41,
                        "segment_analyses": [],
                    },
                }
            },
        }

        report = aiutils.format_all_metrics_response(metrics, "покажи все метрики")

        self.assertIn("| Пиковый уровень отсчётов | -0.02 dBFS, sample peak |", report)
        self.assertIn("| Оценка True Peak | 0.41 dBTP, 4x oversampling estimate |", report)
        self.assertIn("| Проанализировано сегментов | 0 |", report)
        self.assertNotIn("loudness", report)
        self.assertTrue(
            aiutils.should_format_metrics_locally("покажи все метрики")
        )
        self.assertTrue(
            aiutils.should_format_metrics_locally(
                "show all the measurements"
            )
        )

    def test_metric_report_intent_recognizes_natural_phrasing_and_typos(self):
        requests = (
            "Покажи все метрики",
            "Какие показатели получил анализатор?",
            "Выведи всё, что измерил по файлу",
            "Покажи результаты DSP",
            "Что конкретно ты получил по моему треку?",
            "Покажи все метрки, ничего не упусти",
        )

        for question in requests:
            with self.subTest(question=question):
                self.assertTrue(
                    aiutils.should_format_metrics_locally(question)
                )

    def test_metrics_report_keeps_multiple_audio_sources_separate(self):
        report = aiutils.format_all_metrics_response(
            {
                "analysis_algorithm_version": "2",
                "metric_units": {"loudness": "LUFS-I"},
                "sources": {
                    "beat": {
                        "file_name": "beat.wav",
                        "file_id": "beat-id",
                        "metrics": {
                            "loudness": -8.0,
                            "segment_analyses": [],
                        },
                    },
                    "vocal": {
                        "file_name": "vocal.wav",
                        "file_id": "vocal-id",
                        "metrics": {
                            "loudness": -13.0,
                            "segment_analyses": [],
                        },
                    },
                },
            },
            "покажи все показатели",
        )

        self.assertIn("**Бит:** beat.wav", report)
        self.assertIn("**Вокал:** vocal.wav", report)
        self.assertIn("| -8.00 LUFS-I |", report)
        self.assertIn("| -13.00 LUFS-I |", report)

    def test_consolidation_prompt_uses_language_of_latest_message(self):
        english_prompt, _ = aiutils.get_consolidation_prompt(
            "Hip-hop",
            "Please write the summary in English.",
        )
        russian_prompt, _ = aiutils.get_consolidation_prompt(
            "Хип-хоп",
            "На треке слышен гул?",
        )

        self.assertIn("Answer in English.", english_prompt)
        self.assertIn("Составь короткий отчет на языке последнего сообщения", english_prompt)
        self.assertIn("Отвечай по-русски.", russian_prompt)
        self.assertNotIn("Отвечай на Треке.", russian_prompt)

    def test_followup_prompt_continues_without_greeting_and_has_structured_source(self):
        state = SessionState(attachedmetrics=[])
        with patch.object(aiutils.st, "session_state", state):
            first_system_prompt, _ = aiutils.get_strict_prompt(
                question="Что можно улучшить?",
                genre_name="Рэп",
            )
            system_prompt, user_prompt = aiutils.get_strict_prompt(
                question="Предложи другой вариант",
                genre_name="Рэп",
                structured_metrics={
                    "sources": {
                        "master": {
                            "file_name": "mix.wav",
                            "metrics": {"loudness": -12.4},
                        }
                    }
                },
                has_prior_assistant=True,
            )

        self.assertIn("первый ответ диалога", first_system_prompt)
        self.assertIn("не здоровайся заново", system_prompt)
        self.assertIn("Не повторяй прежнюю рекомендацию", system_prompt)
        self.assertIn("другой вариант", user_prompt)
        self.assertIn("mix.wav", user_prompt)
        self.assertIn('"loudness":-12.4', user_prompt)

    def test_prompt_requires_direction_and_includes_experiment_feedback(self):
        memory = update_intent_memory({}, "Звук кажется резким")
        memory = update_intent_memory(
            memory,
            "",
            "В FL Studio уменьши верх на нужном канале и сравни A/B.",
        )
        memory = update_intent_memory(
            memory,
            "Я попробовал уменьшить верх, стало хуже",
        )

        system_prompt, user_prompt = aiutils.get_strict_prompt(
            question="Что попробовать теперь?",
            genre_name="Рэп",
            intent_memory=memory,
        )
        prompt = system_prompt + user_prompt

        self.assertIn("увеличить, уменьшить, оставить без изменения", prompt)
        self.assertIn("Mixer", prompt)
        self.assertIn("Fruity Parametric EQ 2", prompt)
        self.assertIn("не выдумывай вкладки, кнопки", prompt)
        self.assertIn("Artistic Exemption", prompt)
        self.assertIn("Числа задавай только при доказуемом основании", prompt)
        self.assertIn("диагностическое сравнение без обработки", prompt)
        self.assertIn('"feedback":"rejected"', user_prompt)
        self.assertIn("стало хуже", user_prompt)
        self.assertIn("не представляй невыполненный совет как выполненный", prompt)

    def test_truncated_response_uses_fallback_and_never_looks_complete(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == MODEL:
                return response_with_content("partial", finish_reason="length")
            return response_with_content("complete answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils, "get_client", return_value=client
        ), patch.object(
            aiutils, "MODEL_FALLBACKS", ["fallback-model"]
        ), patch.object(
            aiutils, "_model_context_window", return_value=8192
        ):
            answer = aiutils.request_ai_response("system", "question")

        self.assertEqual(answer, "complete answer")
        self.assertEqual(calls, [MODEL, "fallback-model"])

    def test_response_without_stop_finish_reason_uses_fallback(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == MODEL:
                return response_with_content("partial", finish_reason=None)
            return response_with_content("complete answer")

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils, "get_client", return_value=client
        ), patch.object(
            aiutils, "MODEL_FALLBACKS", ["fallback-model"]
        ), patch.object(
            aiutils, "_model_context_window", return_value=8192
        ):
            answer = aiutils.request_ai_response("system", "question")

        self.assertEqual(answer, "complete answer")
        self.assertEqual(calls, [MODEL, "fallback-model"])

    def test_all_truncated_responses_raise_instead_of_saving_partial_text(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: response_with_content(
                        "partial answer", finish_reason="length"
                    )
                )
            )
        )
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils, "get_client", return_value=client
        ), patch.object(
            aiutils, "MODEL_FALLBACKS", ["fallback-model"]
        ), patch.object(
            aiutils, "_model_context_window", return_value=8192
        ):
            with self.assertRaisesRegex(AIRequestError, "выходных токенов"):
                aiutils.request_ai_response("system", "question")

        self.assertEqual(
            state.last_ai_metadata["error_category"],
            "output_token_limit",
        )
        self.assertFalse(state.last_ai_metadata["response_complete"])

    def test_repetitive_output_is_rejected(self):
        self.assertTrue(
            aiutils._is_pathological_repetition(
                "worthworthworthworthworthworthworthworth"
            )
        )
        self.assertFalse(
            aiutils._is_pathological_repetition(
                "worth повторяется в обычном предложении"
            )
        )

    def test_auth_errors_do_not_try_fallback_models(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            raise ProviderError(401)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ):
            with self.assertRaises(AIRequestError):
                aiutils.request_ai_response("system", "question")

        self.assertEqual(calls, [MODEL])

    def test_invalid_request_does_not_try_fallback_models(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            raise ProviderError(400)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            ["fallback-model"],
        ):
            with self.assertRaises(AIRequestError):
                aiutils.request_ai_response("system", "question")

        self.assertEqual(calls, [MODEL])

    def test_context_compaction_keeps_original_history_and_persists_boundary(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        history = [
            {"role": "user", "content": f"decision-{index} " + "x" * 350}
            for index in range(24)
        ]
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: response_with_content(
                        "summary of preserved decisions"
                    )
                )
            )
        )

        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils,
            "_message_token_count",
            side_effect=lambda message: len(message["content"]),
        ):
            messages, summary = aiutils._messages_with_context_summary(
                client,
                "system",
                "current question",
                history,
                5000,
            )

        self.assertTrue(summary)
        self.assertEqual(len(history), 24)
        self.assertGreater(state.context_summary_message_count, 0)
        self.assertIn("summary of preserved decisions", messages[1]["content"])
        self.assertEqual(messages[-1]["content"], "current question")

    def test_context_error_recompacts_history_without_losing_current_file_context(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        history = [
            {"role": "user", "content": f"old experiment {index} " + "x " * 120}
            for index in range(24)
        ]
        current_question = "Current DSP file ID: current-audio-123; LUFS: -8.2"
        calls = []
        main_calls = []

        def create(**kwargs):
            calls.append(kwargs)
            first_content = kwargs["messages"][0]["content"]
            if first_content != "system":
                return response_with_content("faithful history summary")
            main_calls.append(kwargs)
            if len(main_calls) == 1:
                error = ProviderError(400)
                error.body["error"]["code"] = "context_length_exceeded"
                error.body["error"]["message"] = (
                    "maximum context length is 4096 tokens"
                )
                raise error
            return response_with_content("Recovered with shorter history.")

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils,
            "get_client",
            return_value=client,
        ), patch.object(
            aiutils,
            "_model_context_window",
            return_value=8192,
        ), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            [],
        ):
            answer = aiutils.request_ai_response(
                "system",
                current_question,
                history,
                request_id="request-context-recovery",
                session_id="session-context-recovery",
            )

        self.assertEqual(answer, "Recovered with shorter history.")
        self.assertEqual(len(main_calls), 2)
        self.assertEqual(len(history), 24)
        self.assertEqual(
            sum(
                message["content"] == current_question
                for message in calls[-1]["messages"]
            ),
            1,
        )
        self.assertIn("current-audio-123", calls[-1]["messages"][-1]["content"])
        self.assertEqual(
            state.last_ai_metadata["request_id"],
            "request-context-recovery",
        )
        self.assertEqual(state.last_ai_metadata["finish_reason"], "stop")

    def test_base_context_that_cannot_fit_fails_before_provider_call(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        create = unittest.mock.Mock()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils,
            "get_client",
            return_value=client,
        ), patch.object(
            aiutils,
            "_model_context_window",
            return_value=2048,
        ), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            [],
        ):
            with self.assertRaisesRegex(AIRequestError, "не помещаются"):
                aiutils.request_ai_response(
                    "system instructions",
                    "latest user question with current DSP file ID",
                )

        create.assert_not_called()
        self.assertEqual(
            state.last_ai_metadata["error_category"],
            "context_length_exceeded",
        )

    def test_response_metadata_uses_provider_model_and_reported_usage(self):
        state = SessionState(context_summary="", context_summary_message_count=0)
        response = response_with_content("answer")
        response.model = "provider/actual-model"
        response._request_id = "request-123"
        response.usage = SimpleNamespace(prompt_tokens=51, completion_tokens=12)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )

        with patch.object(aiutils.st, "session_state", state), patch.object(
            aiutils, "get_client", return_value=client
        ), patch.object(aiutils, "_model_context_window", return_value=8192):
            answer = aiutils.request_ai_response(
                "system",
                "question",
                [
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier answer"},
                ],
                context_diagnostics={
                    "dsp_context": (
                        '{"sources":{"master":{"metrics":{"loudness":-12}}}}'
                    ),
                    "latest_question": "question",
                },
            )

        self.assertEqual(answer, "answer")
        self.assertEqual(state.last_ai_metadata["model"], "provider/actual-model")
        self.assertEqual(state.last_ai_metadata["prompt_tokens"], 51)
        self.assertEqual(state.last_ai_metadata["completion_tokens"], 12)
        self.assertEqual(
            state.last_ai_metadata["provider_request_id"],
            "request-123",
        )
        self.assertEqual(state.last_ai_metadata["finish_reason"], "stop")
        self.assertTrue(state.last_ai_metadata["response_complete"])
        budget = state.last_ai_metadata["context_budget"]
        self.assertEqual(budget["model_context_limit"], 8192)
        self.assertGreater(budget["system_prompt_tokens"], 0)
        self.assertGreater(budget["dsp_context_tokens"], 0)
        self.assertGreater(budget["history_tokens"], 0)
        self.assertGreater(budget["latest_question_tokens"], 0)
        self.assertEqual(
            budget["estimated_total_tokens"],
            budget["estimated_input_tokens"]
            + budget["output_and_estimation_reserve"],
        )
        self.assertEqual(budget["output_token_limit"], aiutils.MAX_AI_TOKENS)
        self.assertEqual(budget["estimation_margin_tokens"], 512)
        self.assertEqual(budget["tokenizer"], "cl100k_base")

    def test_unknown_model_context_limit_is_not_replaced_with_a_guess(self):
        create = unittest.mock.Mock()
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch.object(aiutils, "get_client", return_value=client), patch.object(
            aiutils,
            "_model_context_window",
            return_value=None,
        ), patch.object(
            aiutils,
            "MODEL_FALLBACKS",
            [],
        ):
            with self.assertRaisesRegex(
                AIRequestError,
                "Не удалось подтвердить размер контекстного окна",
            ) as error:
                aiutils.request_ai_response("system", "question")

        self.assertEqual(error.exception.category, "context_limit_unavailable")
        create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
