import json
from collections.abc import Generator, Iterator, Mapping

from flask import Response, current_app, request, stream_with_context

STREAM_MIMETYPE = "application/x-ndjson"


def wants_assistant_stream() -> bool:
    return (
        request.accept_mimetypes.best_match(["application/json", STREAM_MIMETYPE])
        == STREAM_MIMETYPE
    )


def assistant_stream_response(
    events: Generator[Mapping[str, object], None, None],
    *,
    errors: tuple[type[Exception], ...],
    error_message: str,
) -> Response:
    def stream_json() -> Iterator[str]:
        try:
            for event in events:
                yield json.dumps(dict(event), ensure_ascii=False) + "\n"
        except errors as error:
            current_app.logger.warning(
                "Assistant stream interrupted: %s", type(error).__name__
            )
            yield (
                json.dumps({"type": "error", "text": error_message}, ensure_ascii=False)
                + "\n"
            )
        finally:
            events.close()

    return Response(stream_with_context(stream_json()), mimetype=STREAM_MIMETYPE)
