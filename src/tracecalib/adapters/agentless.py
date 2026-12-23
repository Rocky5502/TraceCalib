from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tracecalib.instrumentation.redaction import sha256_text
from tracecalib.instrumentation.schema import Stage, TraceEvent

from .base import TraceAdapter
from .mini_swe_agent import _integer, _number, _optional


class AgentlessAdapter(TraceAdapter):
    """Normalize Agentless localization, repair, and validation records."""

    STAGES = {
        "localization": Stage.RETRIEVAL,
        "file_localization": Stage.RETRIEVAL,
        "related_elements": Stage.RETRIEVAL,
        "repair": Stage.GENERATION,
        "patch_generation": Stage.GENERATION,
        "rerank": Stage.PLANNING,
        "validation": Stage.EXECUTION,
        "test": Stage.EXECUTION,
        "reproduction": Stage.EXECUTION,
        "retry": Stage.REPAIR,
    }

    def normalize_pipeline(
        self,
        localization: Mapping[str, Any],
        repair: Mapping[str, Any],
    ) -> list[TraceEvent]:
        native: list[dict[str, Any]] = []

        def add(stage: str, trajectory: object, files: list[str]) -> None:
            if isinstance(trajectory, list):
                for item in trajectory:
                    add(stage, item, files)
                return
            if not isinstance(trajectory, Mapping) or not trajectory:
                return
            usage = trajectory.get("usage", {})
            usage = usage if isinstance(usage, Mapping) else {}
            prompt = str(trajectory.get("prompt", ""))
            response = trajectory.get("response", "")
            responses = response if isinstance(response, list) else [response]
            response_count = len(responses)
            for response_index, value in enumerate(responses):
                if value in (None, ""):
                    continue
                native.append(
                    {
                        "stage": stage,
                        "type": stage,
                        "files": files,
                        # Agentless stores a singleton raw model response in a list for
                        # line localization. Hash the contained response, not Python's
                        # serialized list representation, so it reconstructs to the
                        # corresponding request-log choice.
                        "input_tokens": (
                            usage.get("prompt_tokens") if response_index == 0 else 0
                        ),
                        "output_tokens": (
                            usage.get("completion_tokens") if response_index == 0 else 0
                        ),
                        "prompt_hash": sha256_text(prompt) if prompt else None,
                        "response_hash": sha256_text(str(value)),
                        "response_container": (
                            "list" if isinstance(response, list) else "scalar"
                        ),
                        "response_index": response_index,
                        "response_count": response_count,
                    }
                )

        files = [str(value) for value in localization.get("found_files", [])]
        add("file_localization", localization.get("file_traj"), files)
        add("related_elements", localization.get("related_loc_traj"), files)
        add("localization", localization.get("edit_loc_traj"), files)
        add("repair", repair.get("traj"), files)
        return self.normalize(native)

    def normalize_request_records(
        self, records: list[Mapping[str, Any]]
    ) -> list[TraceEvent]:
        """Recover localization responses when upstream parsing emits no trajectory.

        The local request log stores hashes and token accounting rather than response text.
        That is sufficient to preserve a schema-valid, reconstructable response event without
        inventing a successful localization or patch.
        """
        native: list[dict[str, Any]] = []
        for record in records:
            choices = record.get("choice_metrics") or []
            content_hash = (
                choices[0].get("content_sha256")
                if choices and isinstance(choices[0], Mapping)
                else None
            )
            if not content_hash or record.get("sample_uncertainty_requested") is True:
                continue
            native.append(
                {
                    "stage": "file_localization",
                    "type": "file_localization",
                    "files": [],
                    "input_tokens": record.get("input_tokens"),
                    "output_tokens": record.get("output_tokens"),
                    "prompt_hash": record.get("messages_sha256"),
                    # Trace response references identify the response content so the
                    # uncertainty join can match choice_metrics.content_sha256.  The
                    # request-level response hash covers the whole response envelope
                    # and therefore is intentionally not used as the content ref.
                    "response_hash": content_hash,
                    "response_container": "request_log_fallback",
                    "request_response_hash": record.get("response_sha256"),
                    "response_index": 0,
                    "response_count": 1,
                }
            )
        return self.normalize(native)

    def normalize_event(
        self, event: Mapping[str, Any], index: int, total: int
    ) -> TraceEvent:
        kind = str(event.get("stage") or event.get("type") or "unknown").lower()
        stage = self.STAGES.get(kind, Stage.OTHER)
        return TraceEvent(
            **self.common_fields(index, total),
            stage=stage,
            event_type=str(event.get("type") or kind),
            tool_name=_optional(event.get("tool")),
            action=_optional(event.get("action")),
            retrieval_refs=[str(value) for value in event.get("files", [])],
            diff_ref=_optional(event.get("diff_ref")),
            test_signature=_optional(event.get("test_signature")),
            tool_error=_optional(event.get("error")),
            input_tokens=_integer(event.get("input_tokens")),
            output_tokens=_integer(event.get("output_tokens")),
            latency_ms=_number(event.get("latency_ms")),
            prompt_hash=_optional(event.get("prompt_hash")),
            model_response_ref=(
                f"sha256:{event['response_hash']}" if event.get("response_hash") else None
            ),
            metadata={
                "native_index": index,
                "native_stage": kind,
                "response_container": event.get("response_container", "scalar"),
                "request_response_hash": event.get("request_response_hash"),
                "response_index": int(event.get("response_index", 0)),
                "response_count": int(event.get("response_count", 1)),
            },
        )
