from contextlib import nullcontext
import unittest
from unittest.mock import patch

from utils.audioutils import ANALYSIS_ALGORITHM_VERSION, analyze_audio_file
from views.audio_context import (
    _comparison_metric_rows,
    _profile_metric_rows,
    _profile_for_role,
    full_profile_report,
    profile_summary,
    render_turn_audio_analytics,
)
from views.graph import render_attachment_graph, render_comparison_graph


class AudioContextTests(unittest.TestCase):
    class FakeColumn:
        def caption(self, *args, **kwargs):
            return None

        def popover(self, *args, **kwargs):
            return nullcontext()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def test_master_and_reference_cards_use_their_own_profile_metrics(self):
        master = {
            "algorithm_version": "v9",
            "result": {
                "loudness": -8.0,
                "true_peak_db": -0.5,
            },
        }
        reference = {
            "algorithm_version": "v9",
            "result": {
                "loudness": -12.0,
                "true_peak_db": -1.5,
            },
        }

        self.assertEqual(
            profile_summary(master),
            [
                ("Интегральная громкость", "-8.00", "LUFS-I"),
                ("Оценка True Peak", "-0.50", "dBTP, 4x oversampling estimate"),
            ],
        )
        self.assertEqual(
            profile_summary(reference),
            [
                ("Интегральная громкость", "-12.00", "LUFS-I"),
                ("Оценка True Peak", "-1.50", "dBTP, 4x oversampling estimate"),
            ],
        )

    def test_full_report_shows_available_units_peaks_bands_and_segments(self):
        report = full_profile_report(
            {
                "algorithm_version": "v9",
                "result": {
                    "loudness": -8.25,
                    "top_peaks": [[100.0, -2.0]],
                    "frequency_bands_db": {
                        "low_20_250_hz": -24.0,
                        "mid_250_2000_hz": None,
                    },
                    "segment_analyses": [
                        {
                            "name": "Куплет",
                            "start": 2.0,
                            "end": 8.0,
                            "true_peak_db": -0.75,
                        }
                    ],
                },
            }
        )

        self.assertIn("Версия алгоритма:** v9", report)
        self.assertIn("Интегральная громкость:** -8.25 LUFS-I", report)
        self.assertIn("Низкие, 20–250 Гц:** -24.00", report)
        self.assertIn("100.00 Гц (-2.00 дБ)", report)
        self.assertIn("Куплет · 2.00–8.00 с", report)
        self.assertIn("Оценка True Peak:** -0.75 dBTP", report)
        self.assertNotIn("Средние, 250–2000 Гц", report)

    def test_missing_measurements_are_not_rendered_as_zero(self):
        report = full_profile_report(
            {
                "algorithm_version": "v9",
                "result": {
                    "loudness": None,
                    "true_peak_db": float("nan"),
                    "frequency_bands_db": {"low_20_250_hz": None},
                },
            }
        )

        self.assertIn("Нет доступных измерений.", report)
        self.assertNotIn("0.00", report)

    def test_profile_for_role_uses_independent_completed_profile(self):
        attachments = [
            {
                "file_id": "master-id",
                "role": "track",
                "sha256": "a" * 64,
            },
            {
                "file_id": "reference-id",
                "role": "reference",
                "sha256": "b" * 64,
            },
        ]
        profiles = {
            "master-id": {
                "file_id": "master-id",
                "status": "completed",
                "role": "track",
                "sha256": "a" * 64,
                "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
                "result": {"loudness": -8},
            },
            "reference-id": {
                "file_id": "reference-id",
                "status": "completed",
                "role": "reference",
                "sha256": "b" * 64,
                "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
                "result": {"loudness": -12},
            },
        }

        master_attachment, master_profile = _profile_for_role(
            attachments, profiles, "track"
        )
        reference_attachment, reference_profile = _profile_for_role(
            attachments, profiles, "reference"
        )

        self.assertEqual(master_attachment["file_id"], "master-id")
        self.assertEqual(master_profile["result"]["loudness"], -8)
        self.assertEqual(reference_attachment["file_id"], "reference-id")
        self.assertEqual(reference_profile["result"]["loudness"], -12)

    def test_comparison_rows_include_loudness_dynamics_stereo_and_bands(self):
        master = {
            "loudness": -8.0,
            "rms_dbfs": -14.0,
            "true_peak_db": -0.5,
            "crest_factor": 12.0,
            "stereo_width_pct": 74.0,
            "phase_correlation": 0.8,
            "frequency_bands_db": {"low_20_250_hz": -24.0},
        }
        reference = {
            "loudness": -11.0,
            "rms_dbfs": -16.0,
            "true_peak_db": -1.0,
            "crest_factor": 14.0,
            "stereo_width_pct": 68.0,
            "phase_correlation": 0.9,
            "frequency_bands_db": {"low_20_250_hz": -21.0},
        }

        rows = _comparison_metric_rows(master, reference)
        names = {row["Метрика (единица)"] for row in rows}

        self.assertIn("Integrated Loudness (LUFS)", names)
        self.assertIn("Crest Factor (dB)", names)
        self.assertIn("Stereo Width (%)", names)
        self.assertIn("Низкие, 20–250 Гц (dB)", names)

    def test_profile_table_places_units_in_metric_and_keeps_explanations(self):
        rows = _profile_metric_rows(
            {
                "loudness": -8.0,
                "true_peak_db": -0.5,
                "crest_factor": 10.0,
                "stereo_width_pct": 75.0,
                "frequency_bands_db": {"low_20_250_hz": -24.0},
            }
        )
        by_name = {row["Метрика (единица)"]: row for row in rows}

        self.assertEqual(
            by_name["Integrated Loudness (LUFS)"]["Значение"],
            "-8.00",
        )
        self.assertIn(
            "Интегральная громкость",
            by_name["Integrated Loudness (LUFS)"]["Объяснение"],
        )
        self.assertIn(
            "межсэмплового",
            by_name["True Peak (dBTP)"]["Объяснение"],
        )
        self.assertIn("Side", by_name["Stereo Width (%)"]["Объяснение"])
        self.assertIn("20–250 Гц", by_name["Низкие, 20–250 Гц (dB)"]["Объяснение"])

    def test_comparison_only_includes_metrics_present_in_both_profiles(self):
        rows = _comparison_metric_rows(
            {
                "loudness": -8.0,
                "true_peak_db": None,
                "frequency_bands_db": {"low_20_250_hz": -20.0},
            },
            {
                "loudness": -10.0,
                "true_peak_db": -1.0,
                "frequency_bands_db": {"mid_250_2000_hz": -18.0},
            },
        )

        self.assertEqual(
            [row["Метрика (единица)"] for row in rows],
            ["Integrated Loudness (LUFS)"],
        )

    def test_turn_analytics_uses_the_saved_snapshot_in_an_expander(self):
        master_profile = {
            "file_id": "master-id",
            "role": "track",
            "sha256": "a" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-20.0, -8.0],
                "loudness": -8.0,
            },
        }
        reference_profile = {
            "file_id": "reference-id",
            "role": "reference",
            "sha256": "b" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-22.0, -10.0],
                "loudness": -11.0,
            },
        }
        previous_master_snapshot = {
            "explicit_version": True,
            "previous_sha256": "c" * 64,
            "current_sha256": "a" * 64,
            "frequencies": [20.0, 100.0],
            "spectrum": [-30.0, -25.0],
        }
        state = {
            "readonly_mode": True,
            "active_attachment_ids": [],
            "attachment_registry": [
                {
                    "file_id": "master-id",
                    "name": "mix.wav",
                    "role": "reference",
                    "sha256": "a" * 64,
                },
                {
                    "file_id": "reference-id",
                    "name": "ref.wav",
                    "role": "track",
                    "sha256": "b" * 64,
                },
            ],
            "attachment_analysis_profiles": {
                "master-id": reference_profile,
                "reference-id": master_profile,
            },
            "analysis_data": {
                "previous_master_profile": {
                    **previous_master_snapshot,
                    "spectrum": [-1.0, -2.0],
                }
            },
        }
        snapshot = [
            {
                "file_id": "master-id",
                "name": "mix.wav",
                "role": "track",
                "sha256": "a" * 64,
                "analysis_profile": master_profile,
            },
            {
                "file_id": "reference-id",
                "name": "ref.wav",
                "role": "reference",
                "sha256": "b" * 64,
                "analysis_profile": reference_profile,
            },
        ]
        rendered_graphs = []
        column_calls = []
        tab_calls = []
        expander_calls = []
        fake_columns = lambda count: [self.FakeColumn() for _ in range(
            count if isinstance(count, int) else len(count)
        )]
        with patch("views.audio_context.st.session_state", state), patch(
            "views.audio_context.st.expander",
            side_effect=lambda label, expanded=False: (
                expander_calls.append((label, expanded))
                or nullcontext()
            ),
        ), patch(
            "views.audio_context.st.columns",
            side_effect=lambda spec: (
                column_calls.append(spec) or fake_columns(spec)
            ),
        ), patch(
            "views.audio_context.st.tabs",
            side_effect=lambda labels: (
                tab_calls.append(list(labels))
                or [self.FakeColumn() for _ in labels]
            ),
        ), patch(
            "views.audio_context.st.selectbox",
            side_effect=lambda _label, options, index=0, **_kwargs: options[index],
        ), patch("views.audio_context.st.markdown"), patch(
            "views.audio_context.st.dataframe"
        ) as dataframe, patch(
            "views.audio_context.st.caption"
        ), patch("views.audio_context.st.error"), patch(
            "views.audio_context.render_attachment_graph",
            side_effect=lambda *args, **kwargs: rendered_graphs.append(
                (args, kwargs)
            ),
        ), patch(
            "views.audio_context.render_comparison_graph",
            side_effect=lambda *args, **kwargs: rendered_graphs.append(
                (args, kwargs)
            ),
        ), patch(
            "utils.audioutils.analyze_audio_file"
        ) as analyze:
            render_turn_audio_analytics(
                ["master-id", "reference-id"],
                session_id="session-1",
                request_id="request-1",
                analysis_snapshot=snapshot,
                previous_master_snapshot=previous_master_snapshot,
            )

        self.assertEqual(
            expander_calls,
            [("Аналитика", False)],
        )
        self.assertEqual(len(rendered_graphs), 3)
        self.assertEqual(
            tab_calls,
            [["Мастер", "Референс", "Сравнение"]],
        )
        self.assertEqual(
            rendered_graphs[0][1]["previous_result"]["spectrum"],
            [-30.0, -25.0],
        )
        self.assertEqual(dataframe.call_count, 3)
        self.assertNotIn(2, column_calls)
        analyze.assert_not_called()

    def test_single_profile_does_not_create_empty_second_column(self):
        state = {
            "readonly_mode": True,
            "active_attachment_ids": ["master-id"],
            "attachment_registry": [
                {
                    "file_id": "master-id",
                    "name": "mix.wav",
                    "role": "track",
                    "sha256": "a" * 64,
                }
            ],
            "attachment_analysis_profiles": {
                "master-id": {
                    "file_id": "master-id",
                    "role": "track",
                    "sha256": "a" * 64,
                    "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
                    "status": "completed",
                    "result": {
                        "frequencies": [20.0, 100.0],
                        "spectrum": [-20.0, -8.0],
                        "loudness": -8.0,
                    },
                }
            },
            "analysis_data": {},
        }
        column_calls = []
        tab_calls = []
        expander_calls = []
        captions = []
        with patch("views.audio_context.st.session_state", state), patch(
            "views.audio_context.st.expander",
            side_effect=lambda label, expanded=False: (
                expander_calls.append((label, expanded))
                or nullcontext()
            ),
        ), patch(
            "views.audio_context.st.columns",
            side_effect=lambda spec: (
                column_calls.append(spec)
                or [self.FakeColumn() for _ in (
                    range(spec) if isinstance(spec, int) else spec
                )]
            ),
        ), patch(
            "views.audio_context.st.tabs",
            side_effect=lambda labels: (
                tab_calls.append(list(labels))
                or [self.FakeColumn() for _ in labels]
            ),
        ), patch(
            "views.audio_context.st.selectbox",
            return_value="track",
        ), patch("views.audio_context.st.markdown"), patch(
            "views.audio_context.st.caption",
            side_effect=captions.append,
        ), patch("views.audio_context.st.dataframe"), patch(
            "views.audio_context.render_attachment_graph"
        ) as render_graph:
            render_turn_audio_analytics(
                ["master-id"],
                session_id="session-1",
                request_id="request-single",
            )

        self.assertNotIn(2, column_calls)
        self.assertEqual(tab_calls, [["Мастер"]])
        self.assertEqual(expander_calls[0], ("Аналитика", False))
        self.assertTrue(
            any("текущие профили" in caption for caption in captions)
        )
        render_graph.assert_called_once()

    def test_reference_only_context_has_no_master_or_comparison_tabs(self):
        profile = {
            "file_id": "reference-id",
            "role": "reference",
            "sha256": "b" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-22.0, -10.0],
                "loudness": -11.0,
            },
        }
        state = {
            "readonly_mode": True,
            "active_attachment_ids": ["reference-id"],
            "attachment_registry": [
                {
                    "file_id": "reference-id",
                    "name": "ref.wav",
                    "role": "reference",
                    "sha256": "b" * 64,
                }
            ],
            "attachment_analysis_profiles": {"reference-id": profile},
            "analysis_data": {},
        }
        tab_calls = []
        with patch("views.audio_context.st.session_state", state), patch(
            "views.audio_context.st.expander",
            return_value=nullcontext(),
        ), patch(
            "views.audio_context.st.columns",
            side_effect=lambda spec: [
                self.FakeColumn()
                for _ in (range(spec) if isinstance(spec, int) else spec)
            ],
        ), patch(
            "views.audio_context.st.tabs",
            side_effect=lambda labels: (
                tab_calls.append(list(labels))
                or [self.FakeColumn() for _ in labels]
            ),
        ), patch("views.audio_context.st.markdown"), patch(
            "views.audio_context.st.caption"
        ), patch("views.audio_context.st.dataframe"), patch(
            "views.audio_context.render_attachment_graph"
        ) as render_graph:
            render_turn_audio_analytics(
                ["reference-id"],
                session_id="session-1",
                request_id="reference-only",
                analysis_snapshot=[
                    {
                        "file_id": "reference-id",
                        "name": "ref.wav",
                        "role": "reference",
                        "sha256": "b" * 64,
                        "analysis_profile": profile,
                    }
                ],
            )

        self.assertEqual(tab_calls, [["Референс"]])
        render_graph.assert_called_once()

    def test_role_tabs_follow_snapshot_when_one_profile_is_unavailable(self):
        master_profile = {
            "file_id": "master-id",
            "role": "track",
            "sha256": "a" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-20.0, -8.0],
                "loudness": -8.0,
            },
        }
        state = {
            "readonly_mode": True,
            "active_attachment_ids": ["master-id", "reference-id"],
            "attachment_registry": [],
            "attachment_analysis_profiles": {},
            "analysis_data": {},
        }
        tab_calls = []
        captions = []
        snapshot = [
            {
                "file_id": "master-id",
                "name": "mix.wav",
                "role": "track",
                "sha256": "a" * 64,
                "analysis_profile": master_profile,
            },
            {
                "file_id": "reference-id",
                "name": "ref.wav",
                "role": "reference",
                "sha256": "b" * 64,
                "analysis_profile": None,
            },
        ]
        with patch("views.audio_context.st.session_state", state), patch(
            "views.audio_context.st.expander",
            return_value=nullcontext(),
        ), patch(
            "views.audio_context.st.columns",
            side_effect=lambda spec: [
                self.FakeColumn()
                for _ in (range(spec) if isinstance(spec, int) else spec)
            ],
        ), patch(
            "views.audio_context.st.tabs",
            side_effect=lambda labels: (
                tab_calls.append(list(labels))
                or [self.FakeColumn() for _ in labels]
            ),
        ), patch(
            "views.audio_context.st.selectbox",
            return_value="track",
        ), patch("views.audio_context.st.markdown"), patch(
            "views.audio_context.st.caption",
            side_effect=captions.append,
        ), patch("views.audio_context.st.dataframe"), patch(
            "views.audio_context.render_attachment_graph"
        ) as render_graph, patch(
            "views.audio_context.render_comparison_graph"
        ) as render_comparison:
            render_turn_audio_analytics(
                ["master-id", "reference-id"],
                session_id="session-1",
                request_id="partial-profiles",
                analysis_snapshot=snapshot,
            )

        self.assertEqual(
            tab_calls,
            [["Мастер", "Референс", "Сравнение"]],
        )
        self.assertTrue(
            any("Профиль референса пока недоступен." in text for text in captions)
        )
        render_graph.assert_called_once()
        render_comparison.assert_not_called()

    def test_other_file_roles_are_not_rendered_as_master_or_reference(self):
        profile = {
            "file_id": "beat-id",
            "role": "beat",
            "sha256": "c" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-24.0, -8.0],
                "loudness": -9.0,
            },
        }
        state = {
            "readonly_mode": True,
            "active_attachment_ids": ["beat-id"],
            "attachment_registry": [],
            "attachment_analysis_profiles": {},
            "analysis_data": {},
        }
        tab_calls = []
        markdown = []
        with patch("views.audio_context.st.session_state", state), patch(
            "views.audio_context.st.expander",
            return_value=nullcontext(),
        ), patch(
            "views.audio_context.st.columns",
            side_effect=lambda spec: [
                self.FakeColumn()
                for _ in (range(spec) if isinstance(spec, int) else spec)
            ],
        ), patch(
            "views.audio_context.st.tabs",
            side_effect=lambda labels: (
                tab_calls.append(list(labels))
                or [self.FakeColumn() for _ in labels]
            ),
        ), patch(
            "views.audio_context.st.markdown",
            side_effect=markdown.append,
        ), patch(
            "views.audio_context.st.caption"
        ), patch(
            "views.audio_context.st.dataframe"
        ), patch(
            "views.audio_context.render_attachment_graph"
        ) as render_graph:
            render_turn_audio_analytics(
                ["beat-id"],
                session_id="session-1",
                request_id="beat-only",
                analysis_snapshot=[
                    {
                        "file_id": "beat-id",
                        "name": "beat.wav",
                        "role": "beat",
                        "sha256": "c" * 64,
                        "analysis_status": "Анализ завершён",
                        "analysis_profile": profile,
                    }
                ],
            )

        self.assertEqual(tab_calls, [])
        self.assertTrue(any("Инструментал / бит" in item for item in markdown))
        self.assertFalse(any("Мастер ·" in item for item in markdown))
        self.assertFalse(any("Референс ·" in item for item in markdown))
        render_graph.assert_called_once()

    def test_sequential_snapshots_render_one_stable_role_control_per_file(self):
        master_profile = {
            "file_id": "master-id",
            "role": "track",
            "sha256": "a" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-20.0, -8.0],
                "loudness": -8.0,
            },
        }
        reference_profile = {
            "file_id": "reference-id",
            "role": "reference",
            "sha256": "b" * 64,
            "algorithm_version": ANALYSIS_ALGORITHM_VERSION,
            "status": "completed",
            "result": {
                "frequencies": [20.0, 100.0],
                "spectrum": [-22.0, -10.0],
                "loudness": -11.0,
            },
        }
        master = {
            "file_id": "master-id",
            "name": "mix.wav",
            "role": "track",
            "sha256": "a" * 64,
            "analysis_status": "Анализ завершён",
            "analysis_profile": master_profile,
        }
        reference = {
            "file_id": "reference-id",
            "name": "ref.wav",
            "role": "reference",
            "sha256": "b" * 64,
            "analysis_status": "Анализ завершён",
            "analysis_profile": reference_profile,
        }
        state = {
            "readonly_mode": False,
            "active_attachment_ids": ["master-id", "reference-id"],
            "attachment_registry": [
                {**master, "object_key": "master-key"},
                {**reference, "object_key": "reference-key"},
            ],
            "attachment_analysis_profiles": {
                "master-id": master_profile,
                "reference-id": reference_profile,
            },
            "analysis_data": {},
        }

        def render_panels():
            selectbox_keys = []
            button_keys = []

            def fake_columns(spec):
                count = spec if isinstance(spec, int) else len(spec)
                return [self.FakeColumn() for _ in range(count)]

            with patch(
                "views.audio_context.st.session_state",
                state,
            ), patch(
                "views.audio_context.st.expander",
                return_value=nullcontext(),
            ), patch(
                "views.audio_context.st.columns",
                side_effect=fake_columns,
            ), patch(
                "views.audio_context.st.selectbox",
                side_effect=lambda _label, options, index=0, key=None, **_kwargs: (
                    selectbox_keys.append(key) or options[index]
                ),
            ), patch(
                "views.audio_context.st.button",
                side_effect=lambda _label, key=None, **_kwargs: (
                    button_keys.append(key) or False
                ),
            ), patch(
                "views.audio_context.st.markdown"
            ), patch(
                "views.audio_context.st.caption"
            ), patch(
                "views.audio_context.st.error"
            ), patch(
                "views.audio_context.st.dataframe"
            ), patch(
                "views.audio_context.render_attachment_graph"
            ), patch(
                "views.audio_context.render_comparison_graph"
            ):
                render_turn_audio_analytics(
                    ["master-id"],
                    session_id="session-1",
                    request_id="master-request",
                    analysis_snapshot=[master],
                    allow_file_management=False,
                )
                render_turn_audio_analytics(
                    ["master-id", "reference-id"],
                    session_id="session-1",
                    request_id="reference-request",
                    analysis_snapshot=[master, reference, master],
                )
            return selectbox_keys, button_keys

        first_run_keys = render_panels()
        second_run_keys = render_panels()

        self.assertEqual(
            first_run_keys[0],
            [
                "turn_file_role_session-1_reference-request_master-id",
                "turn_file_role_session-1_reference-request_reference-id",
            ],
        )
        self.assertEqual(
            first_run_keys[1],
            [
                "turn_file_context_session-1_reference-request_master-id",
                "turn_file_context_session-1_reference-request_reference-id",
            ],
        )
        self.assertEqual(second_run_keys, first_run_keys)

    def test_comparison_graph_uses_saved_master_and_reference_without_dsp(self):
        master = {"frequencies": [20, 100, 1000], "spectrum": [-20, -8, -12]}
        reference = {"frequencies": [20, 100, 1000], "spectrum": [-22, -10, -9]}

        with patch("views.graph.st.pyplot") as pyplot, patch(
            "utils.audioutils.analyze_audio_file",
            wraps=analyze_audio_file,
        ) as analyze:
            render_comparison_graph(
                master,
                "master.wav",
                reference,
                "reference.wav",
            )

        pyplot.assert_called_once()
        analyze.assert_not_called()

    def test_rendering_graph_uses_saved_profile_without_running_dsp(self):
        profile_result = {
            "frequencies": [20.0, 100.0, 1000.0],
            "spectrum": [-20.0, -8.0, -12.0],
            "top_peaks": [[100.0, -8.0]],
        }

        with patch("views.graph.st.pyplot") as pyplot, patch(
            "utils.audioutils.analyze_audio_file",
            wraps=analyze_audio_file,
        ) as analyze:
            render_attachment_graph(
                profile_result,
                "mix.wav",
                "Основной трек",
            )

        pyplot.assert_called_once()
        analyze.assert_not_called()


if __name__ == "__main__":
    unittest.main()
